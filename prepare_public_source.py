"""Recreate the pinned ScholarEvolve source and baseline overlay for the legacy run."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


UPSTREAM = "https://github.com/UCSB-NLP-Chang/ScholarEvolve.git"
UPSTREAM_REVISION = "3ff3c73ac4849f0693a11e64a27e4048f5743bb7"
OVERLAY = "https://github.com/Blisslove186/scholarevolve-appworld-qwen36.git"
OVERLAY_REVISION = "1aa868ab051df5acea78d53113de6b55c7fcb889"
OVERLAY_FILES = (
    "appworld_qwen36.py", "devcheck.py", "expansion_collect.py", "expansion_plan.py",
    "model_manifest.py", "protocol.py", "configs/appworld_initial_spec.json",
    "configs/appworld_initial_qwen36.json",
)
RUNNER = "scholarevolve/envs/appworld/runner.py"
TIMEOUT_POLICY = "repair/rerun_appworld.py"


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), "-c", "core.autocrlf=false", *args])


def checkout(directory, source, revision):
    directory.mkdir()
    git(directory, "init", "--quiet")
    git(directory, "fetch", "--quiet", "--depth", "1", source, revision)
    git(directory, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    if git(directory, "rev-parse", "HEAD").decode().strip() != revision:
        raise RuntimeError("The fetched source does not match the requested commit.")


def file_hashes(source):
    return {name: sha256((source / name).read_bytes()).hexdigest()
            for name in (*OVERLAY_FILES, RUNNER, TIMEOUT_POLICY)}


def prepare(project, upstream, overlay):
    project.mkdir(parents=True, exist_ok=True)
    source = project / "src"
    receipt_name = ".source-receipt.json"
    pins = {"scholarevolve": UPSTREAM_REVISION, "baseline_overlay": OVERLAY_REVISION}
    if source.exists():
        receipt = json.loads((source / receipt_name).read_text())
        if (receipt != {**pins, "files": file_hashes(source)}
                or git(source, "rev-parse", "HEAD").decode().strip() != UPSTREAM_REVISION):
            raise ValueError("Prepared source differs from its receipt.")
        return

    with TemporaryDirectory(prefix=".source-", dir=project) as staging:
        staged = Path(staging)
        base, custom = staged / "base", staged / "overlay"
        checkout(base, upstream, UPSTREAM_REVISION)
        checkout(custom, overlay, OVERLAY_REVISION)
        patch = custom / "patches/scholarevolve-appworld-runner.patch"
        git(base, "apply", "--check", str(patch))
        git(base, "apply", str(patch))
        for name in OVERLAY_FILES:
            destination = base / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(custom / name, destination)

        # Keep the exact published scoring function, without the unrelated deployment script.
        original = (custom / TIMEOUT_POLICY).read_text(encoding="utf-8")
        function = next(node for node in ast.parse(original).body
                        if isinstance(node, ast.FunctionDef) and node.name == "score_reported_timeouts")
        implementation = ast.get_source_segment(original, function)
        policy = base / TIMEOUT_POLICY
        policy.parent.mkdir()
        policy.write_bytes(("from copy import deepcopy\n\nimport appworld_qwen36 as baseline\n"
                            "import expansion_collect as collect\n\n\n" + implementation + "\n").encode())
        (base / receipt_name).write_text(json.dumps({**pins, "files": file_hashes(base)}, indent=2) + "\n")
        base.rename(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--upstream", default=UPSTREAM, help="Public repository or local mirror")
    parser.add_argument("--overlay", default=OVERLAY, help="Public repository or local mirror")
    args = parser.parse_args()
    prepare(args.project_root.resolve(), args.upstream, args.overlay)


if __name__ == "__main__":
    main()
