#!/usr/bin/env bash
# Run from zsh or bash with: bash scripts/setup_wsl.sh
# Keep the Linux interpreter, environment, caches and temporary files in this repo.
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$project_root"
if [[ "$(uname -s)" != "Linux" ]]; then
    printf '%s\n' 'This script requires Linux/WSL. Use the PowerShell instructions on Windows.' >&2
    exit 1
fi

mkdir -p .cache/tmp .cache/tools
export TMPDIR="$project_root/.cache/tmp"
export UV_CACHE_DIR="$project_root/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$project_root/.cache/python-wsl"
export UV_PYTHON_CACHE_DIR="$project_root/.cache/python-downloads"
export UV_PYTHON_BIN_DIR="$project_root/.cache/tools"
export UV_PYTHON_INSTALL_BIN=0
export UV_NO_CONFIG=1
export PIP_CACHE_DIR="$project_root/.cache/pip-wsl"
export PIP_DISABLE_PIP_VERSION_CHECK=1

uv_bin="$project_root/.cache/tools/uv"
if [[ ! -x "$uv_bin" ]]; then
    installer="$project_root/.cache/tmp/uv-install.sh"
    installer_url='https://astral.sh/uv/0.9.18/install.sh'
    if command -v curl >/dev/null 2>&1; then
        curl --fail --location --retry 3 "$installer_url" --output "$installer"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$installer" "$installer_url"
    else
        printf '%s\n' 'curl or wget is required to download uv.' >&2
        exit 1
    fi
    UV_UNMANAGED_INSTALL="$project_root/.cache/tools" sh "$installer"
fi

linux_python="$project_root/.venv-wsl/bin/python"
if [[ -e .venv-wsl || -L .venv-wsl ]]; then
    if [[ ! -x "$linux_python" ]] || ! "$linux_python" -c 'import sys; assert sys.platform == "linux" and sys.version_info[:2] == (3, 10)' ; then
        printf '%s\n' '.venv-wsl exists but is not a usable Linux Python 3.10 environment. Move it aside and rerun this script.' >&2
        exit 1
    fi
else
    "$uv_bin" venv --python 3.10.19 --seed .venv-wsl
fi

"$linux_python" -m pip install setuptools==80.9.0 wheel==0.45.1
"$linux_python" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
"$linux_python" -m pip install -r requirements.txt
"$linux_python" -m pip install --no-deps --no-build-isolation -e .
"$linux_python" -m pip check
"$linux_python" -m sdss_classifier --help
printf '\n%s\n' 'WSL setup complete. Run the experiment with:' '  .venv-wsl/bin/python -m sdss_classifier run'
