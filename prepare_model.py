"""Download or verify the exact public Qwen3.5-27B BF16 snapshot used in the run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote
from uuid import uuid4


REPOSITORY = "Qwen/Qwen3.5-27B"
REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
MANIFEST = Path(__file__).resolve().parent / "legacy-inputs/model-manifest.json"


def matches(path, record):
    if not path.is_file() or path.is_symlink() or path.stat().st_size != record["size"]:
        return False
    if "sha256" in record:
        expected, digest = record["sha256"], hashlib.sha256()
    else:
        expected, digest = record["git_blob_sha1"], hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {record['size']}\x00".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def prepare(model_dir, verify_only):
    document = MANIFEST.read_bytes()
    manifest = json.loads(document)
    files = manifest["files"]
    if (manifest["repository"] != REPOSITORY or manifest["revision"] != REVISION
            or len(files) != 24 or len({record["path"] for record in files}) != 24
            or sum(record["path"].endswith(".safetensors") for record in files) != 11):
        raise ValueError("The pinned Qwen3.5-27B manifest is incomplete.")
    if not verify_only:
        model_dir.mkdir(parents=True, exist_ok=True)
    for record in files:
        path = model_dir / record["path"]
        if not path.resolve().is_relative_to(model_dir) or path.is_symlink():
            raise ValueError(f"Expected a materialized file in the model directory: {path}")
        if matches(path, record):
            continue
        if verify_only or path.exists():
            raise ValueError(f"File missing or does not match the pinned snapshot: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(path.name + ".part")
        if pending.is_symlink():
            raise ValueError(f"Unexpected link at {pending}")
        if not matches(pending, record):
            url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{quote(record['path'])}"
            subprocess.run(["curl", "-fL", "--connect-timeout", "20", "--retry", "3",
                            "--continue-at", "-", "--output", str(pending), url], check=True)
        if not matches(pending, record):
            raise ValueError(f"Downloaded file failed verification: {pending}")
        pending.replace(path)
    receipt = {
        "repository": REPOSITORY, "revision": REVISION, "files_verified": len(files),
        "shards_verified": 11, "bytes_verified": sum(record["size"] for record in files),
        "manifest_sha256": hashlib.sha256(document).hexdigest(),
    }
    destination = model_dir / "verified.json"
    pending = model_dir / f".verified-{uuid4().hex}.tmp"
    pending.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    pending.replace(destination)
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing checkpoint without network access")
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.model_dir.resolve(), args.verify_only)


if __name__ == "__main__":
    main()
