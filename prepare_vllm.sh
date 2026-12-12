#!/usr/bin/env bash
set -euo pipefail
umask 077

project=$(realpath "${1:?project directory required}")
code=$(cd "$(dirname "$0")" && pwd)
build_python="${LEGACY_BUILD_PYTHON:-python3}"
env="$project/env-vllm"
input="$project/inputs"
wheel='https://github.com/vllm-project/vllm/releases/download/v0.27.1/vllm-0.27.1%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=bf0d52faa2a51e7a01c6856a7a8a2d1307fd0ff711415d34168a67ffac0fa47b'
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR="$project/cache/pip"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV PIP_CONSTRAINT PIP_BUILD_CONSTRAINT
mkdir -p "$input" "$PIP_CACHE_DIR"
exec 9>"$project/.legacy-vllm.lock"
flock -n 9

freeze="$input/vllm-freeze.txt"
if [[ -f "$freeze" ]]; then
    cmp "$code/vllm-freeze.txt" "$freeze"
else
    cp "$code/vllm-freeze.txt" "$freeze"
fi
if [[ ! -d "$env" ]]; then
    "$build_python" -c 'import platform, sys; assert sys.version_info[:2] == (3, 12) and platform.machine() == "x86_64"'
    stage=$(mktemp -d "$project/.legacy-vllm.XXXXXXXX")
    "$build_python" -m venv --without-pip "$stage"
    staged_python="$stage/bin/python"
    pip=("$build_python" -m pip --python "$staged_python")
    grep -vE '^(vllm==|.*\+cu129$)' "$freeze" > "$stage/standard-pins.txt"
    grep -E '\+cu129$' "$freeze" | grep -v '^vllm==' > "$stage/cuda-pins.txt"
    "${pip[@]}" install --no-deps --only-binary=:all: \
        --index-url https://pypi.org/simple -r "$stage/standard-pins.txt"
    "${pip[@]}" install --no-deps --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cu129 -r "$stage/cuda-pins.txt"
    "${pip[@]}" install --no-deps "$wheel"
    "${pip[@]}" check
    "$staged_python" -B "$code/legacy_environment.py" relocate --stage "$stage" --destination "$env"
    mv -T -- "$stage" "$env"
fi

"$env/bin/python" -B "$code/verify_vllm_copy.py" "$project"
