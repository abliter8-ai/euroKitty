"""Lossless Strata EXL3 transport for the Abliter8 2.18 bpw target and s125 head.
Requires Python 3.14 (stdlib Zstandard). Source shards remain read-only.
"""
import argparse
from collections import Counter
from compression import zstd
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

REV = "88f1aef6a2413148949d96031e52e8c32797a280"
BASE = "abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw"
ADAPTER = "cf424f86c1bb894b36d52171aa18c5447699f7bbbac1ce51c575965109512fda"
OVERLAY = "mtp-s125-bf16-overlay.safetensors"
OUT = "NemoChonk-Nano-95B-A7B-Abliter8-2.18bpw.strata"
OUT_ALIGNED = "NemoChonk-Nano-95B-A7B-Aligned-2.18bpw.strata"
PAGE = 4096
CHUNK = 4 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def shard(path):
    f = path.open("rb", buffering=0)
    size, = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(size))
    tensors = {}
    for key, t in header.items():
        if key == "__metadata__":
            continue
        a, b = t["data_offsets"]
        tensors[key] = (f, 8 + size + a, b-a, t["dtype"], t["shape"])
    return tensors


def canonical(k):
    k = k.removeprefix("base_model.model.").removeprefix("model.language_model.")
    roots = {"embed_tokens": "tok_embeddings", "lm_head": "output", "mtp.fc": "mtp_linear",
             "mtp.pre_fc_norm_embedding": "mtp_norm_e", "mtp.pre_fc_norm_hidden": "mtp_norm_h",
             "mtp.norm": "mtp_norm"}
    for old, new in roots.items():
        if k.startswith(old+"."):
            return new + k[len(old):]
    k = k.replace("mtp.layers.", "mtp_layers.")
    k = k.replace("writer.retention_logit", "writer.discount.retention_logit")
    if ".mixer." in k:
        before, tail = k.split(".mixer.")
        role, _, suffix = tail.partition(".")
        role = {"q_proj":"wq", "k_proj":"wk", "v_proj":"wv", "o_proj":"wo", "o_gate_proj":"wo_gate",
                "beta_proj":"w_beta", "decay_proj":"w_decay", "conv1d":"w_conv1d",
                "A_log":"decay.A_log", "dt_bias":"decay.dt_bias"}.get(role, role)
        return before+".attention."+role.replace("indexer_", "indexer.")+("."+suffix if suffix else "")
    if ".ffn." in k:
        before, tail = k.split(".ffn.")
        if tail.startswith(("w1.", "w2.")):
            tail = "ffn.ffn."+tail
        return before+"."+tail.replace("shared_w", "shared_experts.w")
    return k


def matrix(tensors, stem):
    trellis, suh, svh, marker = (tensors[stem+"."+x] for x in ("trellis","suh","svh","mul1"))
    k, n = suh[4][0], svh[4][0]
    k2 = trellis[4][2] // 8
    require(k%128 == n%128 == 0 and trellis[4] == [k//16,n//16,8*k2],stem)
    require(trellis[3]=="I16" and trellis[2]==n*k*k2//16 and 2<=k2<=16,stem)
    require(suh[3]==svh[3]=="F16" and suh[2]==2*k and svh[2]==2*n,stem)
    require(marker[3]=="I32" and os.pread(marker[0].fileno(),4,marker[1])==bytes.fromhex("2dd1dc83"),stem)
    return [trellis,suh,svh], k2, [n,k]


def copy_tensors(f, items, digest):
    for src, start, length, _, _ in items:
        while length:
            buf = os.pread(src.fileno(),min(CHUNK,length),start)
            require(buf and f.write(buf)==len(buf), "short I/O")
            digest.update(buf)
            start += len(buf)
            length -= len(buf)


def emit(output, tensors, head, expected_lora=0):
    temp = output.with_suffix(".partial")
    base = "mtp.layers." if head else "model.language_model.layers."
    layers = [i for i in range(1 if head else 40) if base+str(i)+".ffn.experts.0.w1.trellis" in tensors]
    require(len(layers)==(1 if head else 28), "MoE layer count")
    trunk, slabs, widths = [],bytearray(),Counter()
    records = set()
    sec = [(0,0)]*6
    digest = hashlib.sha256()
    with temp.open("w+b",buffering=CHUNK) as f:
        def align():
            f.write(bytes(-f.tell()%PAGE))
            return f.tell()
        f.seek(1<<20)
        start = f.tell()
        for key in sorted(tensors):
            if key.startswith("mtp.") != head or ".experts." in key:
                continue
            if key.endswith((".mul1",".suh",".svh")):
                continue
            if key.endswith(".trellis"):
                stem = key.removesuffix(".trellis")
                items, k2, shape = matrix(tensors,stem)
                name, fmt = canonical(stem+".weight"), f"EXL3_{k2}"
            else:
                items = [tensors[key]]
                name = canonical(key)
                fmt, shape = items[0][3:]
                require(fmt in ("BF16","F16","F32") and items[0][2]==math.prod(shape)*(4 if fmt=="F32" else 2),key)
            require(name not in records,name)
            records.add(name)
            off = f.tell()
            copy_tensors(f,items,digest)
            trunk.append(dict(name=name,format=fmt,shape=shape,offset=off-start,bytes=f.tell()-off))
        sec[1] = (start,f.tell()-start)
        pairs = sum(".lora_A." in k for k in records)
        require(pairs==(0 if head else expected_lora),"adapter count")
        for a in records:
            if ".lora_A." in a:
                require(a.replace(".lora_A.",".") in records and a.replace("_A.","_B.") in records,a)
        print(output.name,"trunk",sec[1][1],"tensors",len(trunk),"LoRA",pairs,flush=True)
        start = align()
        for li in layers:
            for e in range(512):
                prefix = f"{base}{li}.ffn.experts.{e}."
                a, c1, sh1 = matrix(tensors,prefix+"w1")
                b, c2, sh2 = matrix(tensors,prefix+"w2")
                require(sh1==[4096,768] and sh2==[768,4096] and c1==c2,prefix)
                off = f.tell()
                copy_tensors(f,a,digest)
                split = f.tell()-off
                copy_tensors(f,b,digest)
                slabs.extend(struct.pack("<HBBIQQII",e,c1,c2,0,off-start,(split<<32)|(f.tell()-off),li,0))
                widths[c1]+=1
            print("layer",li,"bytes",f.tell()-start,flush=True)
        require(widths==({4:512} if head else {4:12329,5:1434,6:573}),"expert widths")
        sec[4] = (start,f.tell()-start)
        sec[3] = (align(),len(slabs))
        f.write(slabs)
        manifest = dict(ip586_exl3=True, source=BASE, revision=REV, s125=head,
                        lora_sha256=(ADAPTER if (not head and expected_lora) else None), expert_k2_counts=widths,
                        all_megatron_layer_ids=list(range(1 if head else 40)),moe_layer_ids=layers,
                        num_experts_per_layer=512,trunk_tensors=trunk)
        encoded = zstd.compress(json.dumps(manifest,separators=(',',':')).encode())
        require(len(encoded)<(1<<20)-PAGE,"manifest overflow")
        sec[0]=(PAGE,len(encoded))
        hdr=bytearray(PAGE)
        hdr[:8]=b"STRATA\0\1"
        struct.pack_into("<HH",hdr,12,0,6)
        for i,(off,length) in enumerate(sec):
            struct.pack_into("<QQ",hdr,32+i*64,off,length)
        f.seek(0)
        f.write(hdr)
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
        check=hashlib.sha256()
        for off,length in (sec[1],sec[4]):
            f.seek(off)
            while length:
                data=f.read(min(length,CHUNK))
                require(data,"truncated section")
                check.update(data)
                length-=len(data)
        require(check.digest()==digest.digest(),"payload verification")
    temp.replace(output)
    print(json.dumps(dict(output=output.name,bytes=output.stat().st_size,trunk=len(trunk),
                          lora_pairs=pairs,k2=widths,payload_readback_sha256=check.hexdigest())),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--lora",type=Path,required=False,default=None,help="Optional PEFT rank-3 LoRA directory; omit for aligned pack")
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    idx=json.loads((a.model/"model.safetensors.index.json").read_text())["weight_map"]
    require(sum(v==OVERLAY for v in idx.values())==18,"missing s125 overlay")
    q=json.loads((a.model/"config.json").read_text())["quantization_config"]
    require(q["quant_method"]=="exl3" and q["bpw"]==2.1833 and q["codebook"]=="mul1","wrong model")
    files={name:shard(a.model/name) for name in set(idx.values())}
    text={k:files[v][k] for k,v in idx.items() if k.startswith(("model.language_model.","lm_head.","mtp."))}
    if a.lora is not None:
        adapter=a.lora/"adapter_model.safetensors"
        cfg=json.loads((a.lora/"adapter_config.json").read_text())
        require(cfg["base_model_name_or_path"]==BASE and cfg["r"]==cfg["lora_alpha"]==3,"wrong adapter")
        require(hashlib.sha256(adapter.read_bytes()).hexdigest()==ADAPTER,"adapter checksum")
        text.update(shard(adapter))
        expected_lora=72
        out_name=OUT
    else:
        expected_lora=0
        out_name=OUT_ALIGNED
    a.out.mkdir(parents=True,exist_ok=True)
    emit(a.out/"s125.strata",text,True,0)
    emit(a.out/out_name,text,False,expected_lora)


if __name__=="__main__":
    main()
