# euroKitty: instructions for coding agents

`euroKitty` is a Python package with one command, `eurokitty`. It detects a machine's GPU and memory, picks an inference engine and a quantisation of Mistral 5 NemoChonk-Nano 95B-A7B that fit, installs the engine, downloads and verifies the weights, and writes a launcher. Read [README.md](README.md) first.

This repository is **public** and is published to PyPI. `README.md` is also the PyPI project page.

## Layout

| Path | What it holds |
|---|---|
| `src/eurokitty/cli.py` | The `argparse` command line: `banner`, `detect`, `catalog`, `install`, `serve`, `doctor`, `connect`. |
| `src/eurokitty/detect.py` | Hardware detection (`detect_hardware`) and ranking (`recommend`). |
| `src/eurokitty/catalog/catalog.json` | The catalogue: every engine, release tag, commit, Hugging Face revision and bundled patch digest. `catalog/__init__.py` loads and verifies it. |
| `src/eurokitty/engines/` | One module for each engine. Each builds an `InstallPlan`. `__init__.py` registers them in `ENGINE_BUILDERS`. `base.py` holds the plan types and writes `serve.sh`, the manifest and the `systemd` unit. |
| `src/eurokitty/patches/` | Engine patches and helper files that ship in the wheel. |
| `src/eurokitty/weights.py` | Downloads and checksum verification. |
| `src/eurokitty/doctor.py` | File checks and the live text and vision probe. |
| `src/eurokitty/clients.py` | `connect`: `omp` and Open WebUI wiring. |
| `src/eurokitty/banner.py`, `ui.py`, `assets/` | Terminal output. |
| `tests/` | `pytest` suite. |
| `install.sh` | Bootstrap installer (`uv`, then `pipx`, then a plain virtual environment). |
| `scripts/connect-clients.sh` | Shell version of the client wiring. |
| `.github/workflows/ci.yml` | Tests, catalogue check, build, and the PyPI release. |

## Commands

```sh
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"

.venv/bin/python -m pytest -q                 # 75 tests, under a second, no GPU needed
.venv/bin/python -c "from eurokitty.catalog import load_catalog, verify_bundled_patches; cat = load_catalog(); verify_bundled_patches(cat); print('Catalog OK:', len(cat['engines']), 'engines')"

.venv/bin/eurokitty catalog --json            # the catalogue as the CLI sees it
.venv/bin/eurokitty install --engine basalt --dry-run --json   # an install plan; downloads nothing
```

CI runs the tests and the catalogue check on Python 3.10 and 3.12, then `python -m build` and `twine check --strict dist/*`. Run the first two yourself before you commit.

## Rules

- **Pins live in the catalogue.** A release tag, commit, image digest, Hugging Face revision or checksum goes into `catalog.json`. Engine modules read it from there and must not carry a pin of their own.
- **Weights are pinned to a commit.** A Hugging Face `revision` is a full commit hash, never a branch name.
- **A patch change needs a new digest.** When you change a file listed under `bundled_patches`, update its `sha256` and `bytes` in `catalog.json` in the same commit. The catalogue check fails otherwise.
- **Python 3.10 is the floor.** Do not use syntax or standard-library features that are newer.
- **Two runtime dependencies.** `huggingface-hub` and `rich`. Ask the owner before you add a third.
- **Use `--dry-run`.** A real `eurokitty install` downloads tens of gigabytes and can build an engine. To check a change, use `--dry-run` and the tests. Do not run a real install or `eurokitty serve` unless the owner asks for it.
- **Do not change measured numbers.** The speeds, sizes and quality figures in the README are the maintainers' measurements. Do not edit or add one without a measurement to back it.
- **The README is the PyPI page.** Use absolute URLs for images and for links to files in this repository. No emoji. A banner image's `alt` text is the words the banner shows.
- **This is a public repository.** No private host names, IP addresses, personal paths, keys or tokens in any tracked file, example or test. Use `127.0.0.1` and environment variables such as `$OWUI_API_KEY`.
- **Licences.** `LICENSE` covers this repository. `THIRD_PARTY_LICENSES.md` covers engines, patches and weights. When you add an engine or a patch, add its licence there. Do not edit the text of `LICENSE`.
- **Git.** Work on `main`. Stage paths by name, never `git add -A`. Run `gitleaks protect --staged` before each commit. No force-push.
- **Releases belong to the owner.** A `v*` tag publishes to PyPI. Do not create a tag. A version bump changes two files together: `pyproject.toml` and `src/eurokitty/__init__.py`.

## How to add or change an engine

1. Add or edit the engine's entry under `engines` in `catalog.json`, and its weight entries under `huggingface_repos`.
2. Add or edit `src/eurokitty/engines/<engine>.py`. It returns an `InstallPlan`; it does not download or run anything itself.
3. Register a new engine in `ENGINE_BUILDERS` in `src/eurokitty/engines/__init__.py`. The `--engine` choices come from that table.
4. Add the hardware rule to `recommend` in `detect.py` if the engine needs one.
5. Add tests in `tests/test_engines_and_cli.py` for the plan, and in `tests/test_catalog_and_patches.py` if the catalogue shape changed.
6. Update the engine table in `README.md` and the entry in `THIRD_PARTY_LICENSES.md`.

An engine with `"status": "phase2"` is listed by `eurokitty catalog` and refused by `eurokitty install`.

## Related work

`kittyCart` (knowledge cartridges for a `euroKitty` endpoint) is a separate project that is not released. This package has no cartridge command. Do not add one without an approved plan.
