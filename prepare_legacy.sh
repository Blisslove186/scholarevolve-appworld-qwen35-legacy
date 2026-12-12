#!/usr/bin/env bash
set -euo pipefail
umask 077

project=$(realpath "${1:?project path required}")
code=$(cd "$(dirname "$0")" && pwd)
input="$project/inputs"
environment="$project/env-appworld"
data="$project/appworld-data"
receipt="$project/legacy-environment.json"
build_python="${LEGACY_BUILD_PYTHON:-python3}"
historical_wheels="$input/historic-013-wheels.tar"
historical_data="$input/historic-data-0.1.0.bundle"
bundle_sha=fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250

export APPWORLD_CACHE="$project/cache/appworld"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV PIP_CONSTRAINT PIP_BUILD_CONSTRAINT
mkdir -p "$APPWORLD_CACHE" "$input"
exec 9>"$project/.legacy-environment.lock"
flock -n 9

"$build_python" -c 'import platform, sys; assert sys.version_info[:2] == (3, 12) and platform.machine() == "x86_64"'
sha_check() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}
if [[ ! -f "$historical_data" ]]; then
    if ! [[ -f "$historical_data.part" ]] || ! sha_check "$bundle_sha" "$historical_data.part"; then
        curl -fsSL --connect-timeout 20 --retry 3 --continue-at - --output "$historical_data.part" \
            https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle
    fi
    sha_check "$bundle_sha" "$historical_data.part"
    mv -T -- "$historical_data.part" "$historical_data"
fi
sha_check "$bundle_sha" "$historical_data"
sha_check 90e0eb78075d36f52b42d86a6e81548b2446f61bd41a319217de569d0d788151 "$code/legacy-appworld-freeze.txt"

if [[ ! -d "$environment" ]]; then
    env_stage=$(mktemp -d "$project/.legacy-python.XXXXXXXX")
    wheels=$(mktemp -d "$project/.legacy-wheels.XXXXXXXX")
    "$build_python" -m venv "$env_stage"
    app_python="$env_stage/bin/python"
    if [[ -f "$historical_wheels" ]]; then
        sha_check 76f9dc26c7c226e884c8473a845b9b7e6e472a073bdfb70f5258ba74b0c04ad1 "$historical_wheels"
        tar -xf "$historical_wheels" -C "$wheels"
    else
        "$app_python" -m pip download --only-binary=:all: --no-deps --require-hashes \
            --dest "$wheels" -r "$code/legacy-appworld-wheels.txt"
    fi
    "$app_python" -m pip install --no-index --no-deps --require-hashes \
        --find-links "$wheels" -r "$code/legacy-appworld-wheels.txt"
    "$app_python" -m pip check
    APPWORLD_ROOT="$env_stage/appworld-install-root" "$app_python" -m appworld.cli install
    if [[ -d "$input/legacy-extra-wheels" ]]; then
        extra_wheels="$input/legacy-extra-wheels"
    else
        extra_wheels="$wheels"
        "$app_python" -m pip download --only-binary=:all: --no-deps --require-hashes \
            --dest "$extra_wheels" -r "$code/legacy-extra-requirements.txt"
    fi
    "$app_python" -m pip install --no-index --no-deps --require-hashes \
        --find-links "$extra_wheels" -r "$code/legacy-extra-requirements.txt"
    "$app_python" -m pip check
    "$app_python" "$code/legacy_environment.py" packages --code "$code"
    "$app_python" "$code/legacy_environment.py" relocate --stage "$env_stage" --destination "$environment"
    mv -T -- "$env_stage" "$environment"
    find "$wheels" -maxdepth 1 -type f -name '*.whl' -delete
    rmdir -- "$wheels"
fi

if [[ ! -d "$data" ]]; then
    data_stage=$(mktemp -d "$project/.legacy-data.XXXXXXXX")
    APPWORLD_ROOT="$data_stage" "$environment/bin/python" "$code/legacy_environment.py" unpack \
        --bundle "$historical_data" --destination "$data_stage"
    mv -T -- "$data_stage" "$data"
fi

export APPWORLD_ROOT="$data"
"$environment/bin/python" -m pip check
"$environment/bin/python" "$code/legacy_environment.py" verify \
    --code "$code" --data-root "$data" --receipt "$receipt"
