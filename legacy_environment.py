"""Verify the exact AppWorld 0.1.3.post1 dependencies and official 0.1.0 data."""

import argparse
from hashlib import sha256
from importlib import metadata
from io import BytesIO
import inspect
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile


def package_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(path):
    result = {}
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        if not row or row.startswith("#"):
            continue
        name, version = row.split()[0].split("==")
        result[package_name(name)] = version
    return result


def packages(code):
    baseline = pins(code / "legacy-appworld-freeze.txt")
    additional = pins(code / "legacy-extra-requirements.txt")
    if set(baseline) & set(additional):
        raise ValueError("Legacy runtime additions must not replace an archived dependency")
    expected = baseline | additional
    installed = {
        package_name(item.metadata["Name"]): item.version
        for item in metadata.distributions()
        if package_name(item.metadata["Name"]) not in {"pip", "setuptools"}
    }
    if installed != expected:
        differences = {
            name: [expected.get(name), installed.get(name)]
            for name in expected.keys() | installed.keys()
            if expected.get(name) != installed.get(name)
        }
        raise ValueError(f"AppWorld runtime pin mismatch: {differences}")
    return baseline, additional


def relocate(stage, destination):
    """Rebase console-script shebangs after building in a private staging directory."""
    old_prefix, new_prefix = bytes(stage), bytes(destination)
    for path in (stage / "bin").iterdir():
        if path.is_symlink() or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\x00" not in data and old_prefix in data:
            path.write_bytes(data.replace(old_prefix, new_prefix))


def unpack(bundle, destination):
    from appworld.common.constants import PASSWORD, SALT
    from appworld.common.utils import decrypt_bytes

    with ZipFile(BytesIO(decrypt_bytes(bundle.read_bytes(), PASSWORD, SALT))) as archive:
        members = archive.namelist()
        if not members or any(Path(name).is_absolute() or ".." in Path(name).parts for name in members):
            raise ValueError("Unexpected path in the historical AppWorld data bundle")
        archive.extractall(destination)
    check_data(destination)


def check_data(root):
    from appworld import load_task_ids, update_root

    update_root(str(root))
    if (root / "data/version.txt").read_text().strip() != "0.1.0":
        raise ValueError("Wrong AppWorld data version")
    expected = {"test_normal": 168, "test_challenge": 417}
    official_ids = {split: load_task_ids(split) for split in expected}
    for split, ids in official_ids.items():
        if len(ids) != expected[split] or len(set(ids)) != len(ids):
            raise ValueError(f"Unexpected official task IDs in {split}")
        if any(not (root / "data/tasks" / task_id).is_dir() for task_id in ids):
            raise ValueError(f"Missing official tasks in {split}")
    if set(official_ids["test_normal"]) & set(official_ids["test_challenge"]):
        raise ValueError("Official split memberships overlap")
    return expected


def verify(code, data_root, receipt):
    from appworld import AppWorld, evaluate_tasks
    from appworld.collections.models import ModelCollectionPair
    from openai import DefaultHttpxClient, OpenAI

    baseline, extra = packages(code)
    config = {"random_seed", "raise_on_unsafe_syntax", "null_patch_unsafe_execution",
              "raise_on_extra_parameters"}
    if not config.issubset(inspect.signature(AppWorld).parameters):
        raise ValueError("Legacy AppWorld constructor contract is incompatible")
    scoring = {"task_ids", "experiment_name", "suppress_errors", "include_details", "save_reports"}
    if not scoring.issubset(inspect.signature(evaluate_tasks).parameters):
        raise ValueError("Legacy AppWorld evaluator contract is incompatible")
    signature = inspect.getsource(ModelCollectionPair._changed_model_names)
    original = "if start_model_hashes[candidate_model_name] == end_model_hashes[candidate_model_name]:"
    if signature.count(original) != 1:
        raise ValueError("Native AppWorld 0.1.3.post1 scorer does not match the archived rule")
    with OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:1/v1",
                http_client=DefaultHttpxClient(), timeout=1200.0):
        pass
    result = {
        "python": sys.version.split()[0],
        "historical_freeze_sha256": sha256((code / "legacy-appworld-freeze.txt").read_bytes()).hexdigest(),
        "additional_requirements_sha256": sha256((code / "legacy-extra-requirements.txt").read_bytes()).hexdigest(),
        "baseline_packages": baseline,
        "additional_packages": extra,
        "data_version": "0.1.0",
        "data_bundle_sha256": "fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250",
        "official_split_counts": check_data(data_root),
        "native_scorer_method_sha256": sha256(signature.encode()).hexdigest(),
        "model_calls": 0,
    }
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if receipt.exists() and json.loads(receipt.read_text()) != result:
        raise ValueError(f"Existing legacy environment receipt differs: {receipt}")
    temp = receipt.with_suffix(".tmp")
    temp.write_text(content)
    temp.replace(receipt)
    print("AppWorld 0.1.3.post1 with data 0.1.0 and OpenAI 3.65.0 verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    package_parser = modes.add_parser("packages")
    package_parser.add_argument("--code", required=True, type=Path)
    relocate_parser = modes.add_parser("relocate")
    relocate_parser.add_argument("--stage", required=True, type=Path)
    relocate_parser.add_argument("--destination", required=True, type=Path)
    unpack_parser = modes.add_parser("unpack")
    unpack_parser.add_argument("--bundle", required=True, type=Path)
    unpack_parser.add_argument("--destination", required=True, type=Path)
    verify_parser = modes.add_parser("verify")
    verify_parser.add_argument("--code", required=True, type=Path)
    verify_parser.add_argument("--data-root", required=True, type=Path)
    verify_parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    values = vars(args)
    {"packages": packages, "relocate": relocate, "unpack": unpack, "verify": verify}[
        values.pop("mode")
    ](**values)


if __name__ == "__main__":
    main()
