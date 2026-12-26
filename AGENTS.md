# euroKitty: instructions for coding agents

`euroKitty` is a Python package with one command, `eurokitty`. It detects a machine's GPU and memory, picks an inference engine and a quantisation of Mistral 5 NemoChonk-Nano 95B-A7B that fit, installs the engine, downloads and verifies the weights, and writes a launcher. Read [README.md](./README.md) and [project data](./docs/abliter8/repo.json) first.

This repository is **public** and is published to PyPI. `README.md` is also the PyPI project page.

## Layout

| Path | What it holds |
| --- | --- |
| `src/eurokitty/cli.py` | The `argparse` command line: `banner`, `detect`, `catalog`, `install`, `serve`, `doctor`, `connect`, `breadchonk`. |
| `src/eurokitty/breadchonk.py` | BreadChonk v3.0 rsLoRA inspector, SHA-256 downloader, and standalone checkpoint baker (`info`, `download`, `bake`). |
| `src/eurokitty/detect.py` | Hardware detection (`detect_hardware`) and ranking (`recommend`). |
| `src/eurokitty/catalog/catalog.json` | The catalogue: every engine, release tag, commit, Hugging Face revision and bundled patch digest. `catalog/__init__.py` loads and verifies it. |
| `src/eurokitty/engines/` | One module for each engine. Each builds an `InstallPlan`. `__init__.py` registers them in `ENGINE_BUILDERS`. `base.py` holds the plan types and writes `serve.sh`, the manifest and the `systemd` unit. |
| `src/eurokitty/patches/` | Engine patches and helper files that ship in the wheel. |
| `src/eurokitty/weights.py` | Downloads and checksum verification. |
| `src/eurokitty/doctor.py` | File checks and the live text and vision probe. |
| `src/eurokitty/clients.py` | `connect`: `omp` and Open WebUI wiring. |
| `src/eurokitty/banner.py`, `ui.py`, `assets/` | Terminal output. |
| `docs/abliter8/` | Public project record (`repo.json`) and generated abliter8 v2 README figures. |
| `tests/` | `pytest` suite. |
| `install.sh` | Bootstrap installer (`uv`, then `pipx`, then a plain virtual environment). |
| `scripts/connect-clients.sh` | Shell version of the client wiring. |
| `.github/workflows/ci.yml` | Tests, catalogue check, build, and the PyPI release. |

## Commands

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"

.venv/bin/python -m pytest -q
.venv/bin/python -c "from eurokitty.catalog import load_catalog, verify_bundled_patches; cat = load_catalog(); verify_bundled_patches(cat); print('Catalog OK:', len(cat['engines']), 'engines')"

.venv/bin/eurokitty catalog --json
.venv/bin/eurokitty breadchonk info --json
.venv/bin/eurokitty install --engine basalt --dry-run --json
```

CI runs the tests and the catalogue check on Python 3.10 and 3.12, then `python -m build` and `twine check --strict dist/*`. Run the tests, catalogue check, and `github-repo-readme` `audit.cjs` before committing.

## Rules

- **Pins live in the catalogue.** A release tag, commit, image digest, Hugging Face revision or checksum goes into `catalog.json`. Engine modules read it from there and must not carry a pin of their own.
- **Weights are pinned to a commit.** A Hugging Face `revision` is a full commit hash, never a branch name.
- **A patch change needs a new digest.** When you change a file listed under `bundled_patches`, update its `sha256` and `bytes` in `catalog.json` in the same commit. The catalogue check fails otherwise.
- **Python 3.10 is the floor.** Do not use syntax or standard-library features that are newer.
- **Two runtime dependencies.** `huggingface-hub` and `rich`. Optional extras (`xet`, `breadchonk`, `dev`) stay optional. Ask the owner before adding a core dependency.
- **Use `--dry-run`.** A real `eurokitty install` downloads tens of gigabytes and can build an engine. To check a change, use `--dry-run` and the tests. Do not run a real install or `eurokitty serve` unless the owner asks for it.
- **Do not change measured numbers.** The speeds, sizes and quality figures in `README.md` and `docs/abliter8/repo.json` are the maintainers' measurements. Keep them synchronised and never add a figure without a measurement to back it.
- **Public repository and house style.** Keep private host names, IP addresses, personal paths, keys and tokens out of all tracked files, examples and tests. Use `127.0.0.1` and environment variables such as `$OWUI_API_KEY`. Use real Markdown headings, descriptive `alt` text, and zero emoji. Keep `docs/abliter8/repo.json` and figures committed beside `README.md`.
- **Licences.** `LICENSE` covers this repository. `THIRD_PARTY_LICENSES.md` covers engines, patches and weights. When you add an engine, quant or patch, add its licence there. Do not edit the text of `LICENSE`.
- **Git.** Work on `main`. Stage paths by name, never `git add -A`. Run `gitleaks protect --staged` before each commit. No force-push.
- **Releases belong to the owner.** A `v*` tag publishes to PyPI. Do not create a tag. A version bump changes two files together: `pyproject.toml` and `src/eurokitty/__init__.py`.

## How to add or change an engine

1. Add or edit the engine's entry under `engines` in `catalog.json`, and its weight entries under `huggingface_repos`.
2. Add or edit `src/eurokitty/engines/<engine>.py`. It returns an `InstallPlan`; it does not download or run anything itself.
3. Register a new engine in `ENGINE_BUILDERS` in `src/eurokitty/engines/__init__.py`. The `--engine` choices come from that table.
4. Add the hardware rule to `recommend` in `detect.py` if the engine needs one.
5. Add tests in `tests/test_engines_and_cli.py` for the plan, and in `tests/test_catalog_and_patches.py` if the catalogue shape changed.
6. Update `README.md`, `docs/abliter8/repo.json`, and `THIRD_PARTY_LICENSES.md`.

An engine with `"status": "phase2"` is listed by `eurokitty catalog` and refused by `eurokitty install`.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Hand off

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

Give the user measured alternatives for speed, concurrency, capability and efficiency. Explain quality costs and let them decide before accepting a loss. Report exact commands, failed checks and the remaining uncertainty.

## Related work

`kittyCart` (knowledge cartridges for a `euroKitty` endpoint) is a separate project that is not released. This package has no cartridge command. Do not add one without an approved plan.
