#!/usr/bin/env bash
set -euo pipefail
umask 077

project=$(realpath -m "${1:?project directory required}")
model=$(realpath -m "${2:?model directory required}")
image=${3:?installed Docker image tag or ID required}
mode=${4:?choose --prepare, --check, --wait or --launch}
shift 4
code=$(cd "$(dirname "$0")" && pwd)
image_id=$(docker image inspect --format '{{.Id}}' "$image")

case "$mode" in
    --prepare)
        [[ $# == 0 ]] || { printf 'Preparation accepts no GPU options.\n' >&2; exit 64; }
        mkdir -p "$project/cache"
        python3 -B "$code/prepare_public_source.py" --project-root "$project"
        # Preparation downloads dependencies and data. Actual evaluation uses Docker network none.
        command=(docker run --rm --pull never --network "${PREPARE_DOCKER_NETWORK:-bridge}"
                 --user "$(id -u):$(id -g)" --cpus 2 --memory 8g
                 -e NVIDIA_VISIBLE_DEVICES=void -e "HOME=$project/cache"
                 -e HTTP_PROXY -e HTTPS_PROXY -e NO_PROXY -e http_proxy -e https_proxy -e no_proxy
                 --mount "type=bind,source=$project,target=$project" --entrypoint /bin/bash)
        if [[ "$code" != "$project" && "$code" != "$project/"* ]]; then
            command+=(--mount "type=bind,source=$code,target=$code,readonly")
        fi
        "${command[@]}" "$image_id" "$code/prepare_legacy.sh" "$project"
        "${command[@]}" "$image_id" "$code/prepare_vllm.sh" "$project"
        python3 -B "$code/prepare_model.py" --model-dir "$model"
        ;;
    --check|--wait|--launch)
        selected=()
        [[ "$mode" == --launch ]] || selected+=("$mode")
        exec python3 -B "$code/launch_three.py" --project-root "$project" --model-dir "$model" \
            --image "$image_id" "${selected[@]}" "$@"
        ;;
    *)
        printf 'Choose --prepare, --check, --wait or --launch.\n' >&2
        exit 64
        ;;
esac
