"""Verify this Docker image can import the exact reference vLLM environment."""

from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import re
import sys

import torch
import vllm


def packages(freeze):
    def key(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    wanted = {key(name): ver
              for name, ver in (line.split("==") for line in freeze.read_text().splitlines())}
    observed = {key(dist.metadata["Name"]): dist.version for dist in metadata.distributions()}
    if observed != wanted:
        changed = sorted(k for k in observed.keys() | wanted.keys() if observed.get(k) != wanted.get(k))
        raise RuntimeError(f"Copied package versions differ from the reference: {changed}")
    return observed


def main():
    root = Path(sys.argv[1])
    freeze = root / "inputs/vllm-freeze.txt"
    versions = packages(freeze)
    if (versions["vllm"], vllm.__version__.split("+")[0], torch.version.cuda) != (
        "0.27.1+cu129", "0.27.1", "12.9"
    ):
        raise RuntimeError("Unexpected vLLM or CUDA build")
    path = root / "inputs/vllm-ready.json"
    result = {"vllm": versions["vllm"], "torch": torch.__version__, "cuda_build": torch.version.cuda,
              "packages": len(versions), "freeze_sha256": sha256(freeze.read_bytes()).hexdigest()}
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(path)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
