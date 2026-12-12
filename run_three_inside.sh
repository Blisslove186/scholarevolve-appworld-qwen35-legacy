#!/usr/bin/env bash
set -euo pipefail
umask 077

project=${1:?missing project directory}
model=${2:?missing model directory}
mode=${3:?missing run mode}
code=$(cd "$(dirname "$0")" && pwd)
run="$project/runs/legacy180"
app="$project/env-appworld/bin/python"
llm="$project/env-vllm/bin/python"
port=37495
model_name=Qwen/Qwen3.5-27B
export APPWORLD_ROOT="$run/world"
export HOME="$run/cache/home" XDG_CACHE_HOME="$run/cache/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$run/logs"
cd "$project/src"

driver_args=(--source "$project/src" --data-root "$project/appworld-data" --run-root "$run" --port "$port")
samples=("$app" -B "$code/legacy_run.py" "${driver_args[@]}")
full=("$app" -B "$code/legacy_full_run.py" "${driver_args[@]}")

if [[ "$mode" == --check ]]; then
  "$llm" -B -c 'from importlib.metadata import version; assert version("vllm") == "0.27.1+cu129"'
  "$app" -B -m scholarevolve evaluate --help >/dev/null
  "${samples[@]}" --check
  "${full[@]}" --check
  "${samples[@]}" --preflight
  exit
fi

token=${4:?missing launch identity}
shift 4
if [[ "$mode" != --full || ! "$token" =~ ^[0-9a-f]{32}$ || "$#" -ne 3 ]]; then
  printf 'The campaign requires a validated identity and exactly three GPU UUIDs.\n' >&2
  exit 64
fi

attempt="$(date -u +%Y%m%dT%H%M%S)-$token"
exec >>"$run/logs/driver-$attempt.log" 2>&1
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(IFS=,; printf '%s' "$*")

"${samples[@]}" --check
"${full[@]}" --check
"$llm" -B - "$model" <<'PY'
from importlib.metadata import version
import json
from pathlib import Path
import sys

import torch
from vllm.model_executor.models.interfaces import supports_pp
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

config = json.loads((Path(sys.argv[1]) / "config.json").read_text(encoding="utf-8"))
if version("vllm") != "0.27.1+cu129" or torch.cuda.device_count() != 3:
    raise RuntimeError("Expected the pinned vLLM build and three visible GPUs.")
if config["architectures"] != ["Qwen3_5ForConditionalGeneration"]:
    raise RuntimeError("Unexpected Qwen3.5-27B checkpoint architecture.")
if not supports_pp(Qwen3_5ForConditionalGeneration):
    raise RuntimeError("This vLLM build does not advertise pipeline parallel support for Qwen3.5.")
if config["text_config"]["max_position_embeddings"] < 262144:
    raise RuntimeError("The checkpoint does not advertise the reference context limit.")
for index in range(3):
    with torch.cuda.device(index):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"Visible GPU {index} does not support BF16.")
PY

vf="$run/logs/vllm-$attempt.log"
"$llm" -m vllm.entrypoints.cli.main serve "$model" \
  --served-model-name "$model_name" --host 127.0.0.1 --port "$port" \
  --dtype bfloat16 --tensor-parallel-size 1 --pipeline-parallel-size 3 \
  --distributed-executor-backend mp --max-model-len 262144 \
  --reasoning-parser qwen3 --language-model-only >"$vf" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
trap 'exit 143' TERM INT

"$app" -B - "$pid" "$port" "$vf" "$model_name" <<'PY'
import json
import os
import sys
import time
from urllib.request import urlopen

pid, port, log, model_name = sys.argv[1:]
deadline = time.monotonic() + 1800
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError as error:
        raise RuntimeError(f"vLLM exited during startup. See {log}") from error
    try:
        with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as response:
            models = json.load(response)["data"]
    except OSError:
        time.sleep(4)
        continue
    if any(model["id"] == model_name and model.get("max_model_len") == 262144 for model in models):
        sys.exit(0)
    raise RuntimeError(f"Expected {model_name} with a 262144-token context. See {log}")
raise RuntimeError(f"vLLM did not start in 30 minutes. See {log}")
PY

if [[ ! -s "$run/gpu-smoke.json" ]]; then
  "${samples[@]}" --smoke
fi
"${samples[@]}"
"${full[@]}"
