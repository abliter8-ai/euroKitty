#!/usr/bin/env sh
set -eu

REPO_URL="${EUROKITTY_REPO_URL:-git+https://github.com/abliter8-ai/euroKitty.git}"
PREFIX="${EUROKITTY_PREFIX:-$HOME/.local/share/eurokitty}"
VENV_DIR="$PREFIX/venv"
BIN_DIR="${HOME}/.local/bin"

say() {
  printf '%s\n' "$*"
}

say "Installing eurokitty from ${REPO_URL}..."

if command -v uv >/dev/null 2>&1; then
  if uv tool install --force --with hf-xet --from "${REPO_URL}" eurokitty; then
    say "Installed with uv tool install. Run: eurokitty detect"
    exit 0
  fi
fi

if command -v pipx >/dev/null 2>&1; then
  if pipx install --force "${REPO_URL}"; then
    say "Installed with pipx. Run: eurokitty detect"
    exit 0
  fi
fi

if ! command -v python3 >/dev/null 2>&1; then
  say "Error: python3 (>=3.10) is required." >&2
  exit 1
fi

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >=3.10 required, found {sys.version.split()[0]}")
PY

mkdir -p "$PREFIX" "$BIN_DIR"
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install "${REPO_URL}" hf-xet || "$VENV_DIR/bin/python" -m pip install "${REPO_URL}"
ln -sf "$VENV_DIR/bin/eurokitty" "$BIN_DIR/eurokitty"

say "Installed eurokitty into $VENV_DIR and linked $BIN_DIR/eurokitty."
case ":${PATH:-}:" in
  *":${BIN_DIR}:"*) ;;
  *) say "Add $BIN_DIR to PATH before running: eurokitty detect" ;;
esac
