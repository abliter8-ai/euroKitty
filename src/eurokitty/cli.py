"""Command-line interface for eurokitty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from eurokitty import __version__
from eurokitty.banner import maybe_print_banner, select_banner
from eurokitty.catalog import load_catalog, verify_bundled_patches
from eurokitty.clients import (
    connect_omp,
    connect_openwebui_existing,
    install_openwebui,
    resolve_endpoint,
)
from eurokitty.detect import detect_hardware, recommend
from eurokitty.doctor import run_doctor
from eurokitty.engines import ENGINE_BUILDERS
from eurokitty.engines.base import materialise_install

DEFAULT_PREFIX = "~/.local/share/eurokitty"


def _default_prefix(prefix: str | None) -> Path:
    return Path(prefix or DEFAULT_PREFIX).expanduser()


def _prompt_choice(prompt: str, options: list[str], default: str) -> str:
    if not sys.stdin.isatty():
        return default
    print(f"\n{prompt}")
    for idx, opt in enumerate(options, 1):
        tag = " (recommended)" if opt == default else ""
        print(f"  [{idx}] {opt}{tag}")
    raw = input(f"Choose [1-{len(options)}] (default {default}): ").strip()
    if not raw:
        return default
    if raw.isdigit():
        pos = int(raw) - 1
        if 0 <= pos < len(options):
            return options[pos]
    if raw in options:
        return raw
    return default


def cmd_detect(args: argparse.Namespace) -> int:
    maybe_print_banner(enabled=not args.no_banner and not args.json)
    catalog = load_catalog()
    hw = detect_hardware(args.prefix)
    recs, p2 = recommend(hw, catalog)
    if args.json:
        print(
            json.dumps(
                {
                    "hardware": hw.to_dict(),
                    "recommendations": [r.to_dict() for r in recs],
                    "phase2_notices": [n.to_dict() for n in p2],
                },
                indent=2,
            )
        )
        return 0

    print(f"OS / Arch:      {hw.os_name} / {hw.arch}")
    print(f"Hardware Class: {hw.hardware_class}")
    print(f"System RAM:     {hw.ram_gib:.1f} GiB | Free Disk: {hw.free_disk_gib:.1f} GiB")
    for g in hw.nvidia_gpus:
        print(f"NVIDIA GPU:     {g.name} ({g.vram_gib:.1f} GiB, {g.sm_tag})")
    for g in hw.amd_gpus:
        kind = "APU" if g.is_apu else "dGPU"
        print(f"AMD GPU:        {g.name} ({g.arch}, {kind})")
    if hw.apple_silicon:
        print(f"Apple Silicon:  {hw.apple_silicon.chip} ({hw.apple_silicon.unified_ram_gib:.1f} GiB unified)")

    print("\nRecommended Phase 1 Paths:")
    for r in recs:
        draft_txt = f", drafter={r.drafter_default}" if r.drafter_default else ""
        print(f"  #{r.rank} {r.engine} ({r.quant}{draft_txt})")
        print(f"     {r.reason}")

    if p2:
        print("\nPhase 2 Roadmap (not yet active on this path):")
        for n in p2:
            print(f"  - {n.title}: {n.reason}")
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    maybe_print_banner(enabled=not args.no_banner and not args.json)
    catalog = load_catalog()
    verify_bundled_patches(catalog)
    if args.engine:
        eng = catalog["engines"].get(args.engine)
        if not eng:
            print(f"Unknown engine: {args.engine}", file=sys.stderr)
            return 2
        payload: Any = eng
    else:
        payload = catalog

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    if args.engine:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"euroKitty catalog v{catalog['schema_version']} (updated {catalog['updated_at']})")
    print("\nPhase 1 Engines:")
    for name, info in catalog["engines"].items():
        if info.get("phase") == 1:
            quants = ", ".join(info.get("supported_quants", []))
            print(f"  - {name:11s} [{info['license']}] quants: {quants}")
    print("\nPhase 2 Engines:")
    for name, info in catalog["engines"].items():
        if info.get("phase") != 1:
            print(f"  - {name:11s} [{info.get('status', 'phase2')}] {info.get('summary', '')}")
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    maybe_print_banner(enabled=not args.no_banner and not args.json)
    catalog = load_catalog()
    verify_bundled_patches(catalog)
    hw = detect_hardware(args.prefix)
    recs, _ = recommend(hw, catalog)
    top_rec = recs[0]

    engine_name = args.engine
    if not engine_name:
        if args.yes:
            engine_name = top_rec.engine
        else:
            engine_name = _prompt_choice(
                "Select Phase 1 inference engine:",
                [r.engine for r in recs] + [k for k in ENGINE_BUILDERS if all(r.engine != k for r in recs)],
                top_rec.engine,
            )

    if engine_name not in ENGINE_BUILDERS:
        known_p2 = [k for k, v in catalog["engines"].items() if v.get("phase") == 2]
        if engine_name in known_p2:
            print(f"Engine '{engine_name}' is scoped for Phase 2 and not yet enabled in Phase 1.", file=sys.stderr)
        else:
            print(f"Unknown engine '{engine_name}'. Available: {', '.join(ENGINE_BUILDERS)}", file=sys.stderr)
        return 2

    eng_meta = catalog["engines"][engine_name]
    quant = args.quant
    if not quant:
        default_q = top_rec.quant if engine_name == top_rec.engine else eng_meta["default_quant"]
        if args.yes:
            quant = default_q
        else:
            quant = _prompt_choice(
                f"Select quantization for {engine_name}:",
                list(eng_meta["supported_quants"]),
                default_q,
            )

    ablate = args.ablate
    if ablate is None:
        if args.yes:
            ablate = engine_name == "strata"
        elif sys.stdin.isatty() and eng_meta.get("supports_ablation"):
            ans = input("Enable abliteration adapter? [y/N]: ").strip().lower()
            ablate = ans in ("y", "yes")
        else:
            ablate = False

    prefix = _default_prefix(args.prefix)
    builder = ENGINE_BUILDERS[engine_name]
    plan = builder(
        hw=hw,
        catalog=catalog,
        prefix=prefix,
        quant=quant,
        vision=args.vision,
        drafter=args.drafter,
        ablate=bool(ablate),
        host=args.host,
        port=args.port,
    )

    result = materialise_install(plan, dry_run=args.dry_run, install_systemd=args.systemd)
    if args.json:
        print(json.dumps({"plan": plan.to_dict(), "execution": result}, indent=2))
        return 0

    mode = "DRY RUN" if args.dry_run else "INSTALLED"
    print(f"=== euroKitty {mode}: {plan.engine} ({plan.quant}) ===")
    print(f"Prefix:  {plan.prefix}")
    print(f"ModelID: {plan.serve.served_model_id}")
    print(f"Vision:  {'enabled' if plan.serve.vision_enabled else 'disabled'}")
    print("\nUpstream Licenses:")
    for note in plan.license_notes:
        print(f"  - {note}")
    if plan.warnings:
        print("\nNotes:")
        for w in plan.warnings:
            print(f"  ! {w}")
    print("\nDownloads:")
    for step in result["download_steps"]:
        print(f"  {step}")
    if result["engine_steps"]:
        print("\nEngine Setup:")
        for step in result["engine_steps"]:
            print(f"  {step}")
    if result["post_steps"]:
        print("\nPost-Download Setup:")
        for step in result["post_steps"]:
            print(f"  {step}")
    print(f"\nLauncher: {result['serve_script_path']}")
    if result["systemd_path"]:
        print(f"Systemd:  {result['systemd_path']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    prefix = _default_prefix(args.prefix)
    serve_sh = prefix / "bin" / "serve.sh"
    if not serve_sh.is_file():
        print(f"Missing launcher {serve_sh}. Run `eurokitty install --prefix {prefix}` first.", file=sys.stderr)
        return 2
    if args.dry_run:
        print(serve_sh.read_text(encoding="utf-8"))
        return 0
    proc = subprocess.run([str(serve_sh), *args.extra_args], check=False)
    return proc.returncode


def cmd_doctor(args: argparse.Namespace) -> int:
    maybe_print_banner(enabled=not args.no_banner and not args.json)
    report = run_doctor(
        str(_default_prefix(args.prefix)),
        verify_checksums=args.verify_checksums,
        live_url=args.live_url,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(f"euroKitty doctor [{status}] prefix={report['prefix']}")
        for chk in report["checks"]:
            mark = "OK" if chk["passed"] else "FAIL"
            print(f"  [{mark}] {chk['name']}: {chk['detail']}")
    return 0 if report["passed"] else 1


def cmd_connect(args: argparse.Namespace) -> int:
    maybe_print_banner(enabled=not args.no_banner and not args.json)
    prefix = _default_prefix(args.prefix)
    endpoint = resolve_endpoint(prefix, base_url=args.base_url, model_id=args.model_id)
    target = "openwebui" if args.target == "owui" else args.target

    if target == "omp":
        res = connect_omp(
            endpoint,
            omp_config=Path(args.omp_config),
            install=args.install,
            dry_run=args.dry_run,
        )
        if args.json:
            print(json.dumps(res, indent=2))
            return 0
        mode = "DRY RUN" if args.dry_run else "CONNECTED"
        print(f"=== euroKitty {mode}: omp ===")
        print(f"Endpoint: {endpoint.base_url} (model: {endpoint.model_id})")
        print(f"Config:   {res['omp_config']}")
        for act in res["actions"]:
            print(f"  - {act}")
        print("\nNext:")
        for nxt in res["next_commands"]:
            print(f"  {nxt}")
        return 0

    if args.owui_url and not args.install:
        res = connect_openwebui_existing(
            endpoint,
            owui_url=args.owui_url,
            owui_token=args.owui_token,
            docker_host=args.docker_host,
            dry_run=args.dry_run,
        )
    else:
        res = install_openwebui(
            endpoint,
            prefix=prefix,
            method=args.method,
            variant=args.variant,
            owui_port=args.owui_port,
            dry_run=args.dry_run,
        )

    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    mode = "DRY RUN" if args.dry_run else "READY"
    print(f"=== euroKitty {mode}: Open WebUI ({res['mode']}) ===")
    print(f"UI URL:   {res['owui_url']}")
    print(f"Backend:  {res['openai_api_base_url'] if 'openai_api_base_url' in res else res['configured_url']}")
    if "command" in res:
        print(f"Docker:   {res['command']}")
    if "launcher_path" in res:
        print(f"Launcher: {res['launcher_path']}")
    return 0


def cmd_banner(args: argparse.Namespace) -> int:
    banner = select_banner(style=args.style)
    sys.stdout.write(banner)
    if not banner.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eurokitty",
        description="Multi-platform installer and configurator for Mistral 5 NemoChonk-Nano 95B-A7B",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--no-banner", action="store_true", help="Suppress terminal banner output")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ban = sub.add_parser("banner", help="Print the euroKitty terminal banner")
    p_ban.add_argument("--style", choices=("auto", "ansi", "ascii", "poster"), default="auto")
    p_ban.set_defaults(func=cmd_banner)

    p_det = sub.add_parser("detect", help="Detect hardware and recommend Phase 1 engines")
    p_det.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_det.add_argument("--json", action="store_true")
    p_det.set_defaults(func=cmd_detect)

    p_cat = sub.add_parser("catalog", help="Show engines, weights, patches, and Phase 2 roadmap")
    p_cat.add_argument("--engine", default=None)
    p_cat.add_argument("--json", action="store_true")
    p_cat.set_defaults(func=cmd_catalog)

    p_ins = sub.add_parser("install", help="Install engine, verify weights, and generate launcher")
    p_ins.add_argument("--engine", default=None, choices=sorted(ENGINE_BUILDERS))
    p_ins.add_argument("--quant", default=None)
    vis = p_ins.add_mutually_exclusive_group()
    vis.add_argument("--vision", dest="vision", action="store_true", default=True)
    vis.add_argument("--no-vision", dest="vision", action="store_false")
    p_ins.add_argument("--drafter", default=None)
    abl = p_ins.add_mutually_exclusive_group()
    abl.add_argument("--ablate", dest="ablate", action="store_true", default=None)
    abl.add_argument("--no-ablate", dest="ablate", action="store_false")
    p_ins.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_ins.add_argument("--host", default="127.0.0.1")
    p_ins.add_argument("--port", type=int, default=8080)
    p_ins.add_argument("--systemd", action="store_true")
    p_ins.add_argument("--dry-run", action="store_true")
    p_ins.add_argument("--yes", action="store_true")
    p_ins.add_argument("--json", action="store_true")
    p_ins.set_defaults(func=cmd_install)

    p_srv = sub.add_parser("serve", help="Run the configured inference server")
    p_srv.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_srv.add_argument("--dry-run", action="store_true")
    p_srv.add_argument("extra_args", nargs=argparse.REMAINDER)
    p_srv.set_defaults(func=cmd_serve)

    p_doc = sub.add_parser("doctor", help="Check installation health and optionally probe a live server")
    p_doc.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_doc.add_argument("--verify-checksums", action="store_true")
    p_doc.add_argument("--live-url", default=None)
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=cmd_doctor)

    p_con = sub.add_parser("connect", help="Install or wire omp (omp.sh) or Open WebUI to euroKitty")
    p_con.add_argument("target", choices=("omp", "openwebui", "owui"))
    p_con.add_argument("--prefix", default=DEFAULT_PREFIX)
    p_con.add_argument("--base-url", default=None, help="OpenAI-compatible /v1 endpoint override")
    p_con.add_argument("--model-id", default=None, help="Served model ID override")
    p_con.add_argument("--install", action="store_true", help="Install client before configuring")
    p_con.add_argument("--omp-config", default="~/.omp/agent/models.yml")
    p_con.add_argument("--owui-url", default=None, help="Existing Open WebUI URL to wire via API")
    p_con.add_argument("--owui-token", default=None, help="Open WebUI admin API key (or set OWUI_API_KEY)")
    p_con.add_argument("--docker-host", action="store_true", help="Rewrite localhost/127.0.0.1 to host.docker.internal")
    p_con.add_argument("--method", choices=("docker", "uvx"), default="docker")
    p_con.add_argument("--variant", choices=("slim", "main"), default="slim")
    p_con.add_argument("--owui-port", type=int, default=3000)
    p_con.add_argument("--dry-run", action="store_true")
    p_con.add_argument("--json", action="store_true")
    p_con.set_defaults(func=cmd_connect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
