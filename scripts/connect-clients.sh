#!/usr/bin/env sh
set -eu

if [ "$#" -lt 1 ]; then
  cat <<'EOF'
Usage: scripts/connect-clients.sh <omp|openwebui> [options...]

Examples:
  # Install omp (https://omp.sh/docs/quickstart) and wire ~/.omp/agent/models.yml
  scripts/connect-clients.sh omp --install

  # Wire an existing omp install to a running euroKitty server
  scripts/connect-clients.sh omp --base-url http://127.0.0.1:8080/v1

  # Install fresh Open WebUI (:slim Docker container) wired to euroKitty
  scripts/connect-clients.sh openwebui --install --method docker

  # Generate a local uvx Open WebUI launcher wired to euroKitty
  scripts/connect-clients.sh openwebui --install --method uvx

  # Register euroKitty inside an existing Open WebUI instance
  OWUI_API_KEY=... scripts/connect-clients.sh openwebui --owui-url http://127.0.0.1:3000
EOF
  exit 2
fi

if command -v eurokitty >/dev/null 2>&1; then
  exec eurokitty connect "$@"
fi

if command -v uv >/dev/null 2>&1; then
  exec uv tool run --prerelease=allow --from euroKitty eurokitty connect "$@"
fi

echo "Error: neither 'eurokitty' nor 'uv' is installed. Run ./install.sh first." >&2
exit 1
