"""Extend the accepted 10% and 30% legacy sample to the official 585 tests."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys

from legacy_run import (
    CODE_VERSION, DATA_VERSION, INPUTS, PIPELINE_PARALLEL, ROSTER_SHA256, TENSOR_PARALLEL, WORKERS, Campaign,
)


SPLITS = ("normal", "challenge")
OFFICIAL_COUNTS = {"normal": 168, "challenge": 417}
BATCH_SIZES = {"normal": (30, 30, 27, 27), "challenge": (33,) * 7 + (30, 30)}


def verify_sample_plan(campaign):
    path = campaign.run / "plan.json"
    plan = campaign.baseline.load_json(path)
    expected = {
        "driver_sha256": campaign.collect._fingerprint(Path(__file__).with_name("legacy_run.py"))["sha256"],
        "config_sha256": campaign.collect._fingerprint(INPUTS / "historical-config.json")["sha256"],
        "model": campaign.model,
        "model_revision": campaign.baseline.MODEL_REVISION,
        "harness": "ScholarEvolve Initial",
        "appworld_code": CODE_VERSION,
        "appworld_data": DATA_VERSION,
        "interpreter": str(campaign.python),
        "packages": campaign.packages,
        "data_root": str(campaign.data_root),
        "scorer": "AppWorld native",
        "roster_sha256": ROSTER_SHA256,
        "expected_settings": campaign.expected,
        "port": campaign.port,
        "tensor_parallel": TENSOR_PARALLEL,
        "pipeline_parallel": PIPELINE_PARALLEL,
        "task_workers": WORKERS,
        "batches": campaign.batches,
    }
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("The running sample plan differs from the legacy experiment contract")
    source_files = list((campaign.source / "scholarevolve").rglob("*.py"))
    source_files.extend(campaign.source / name for name in (
        "appworld_qwen36.py", "protocol.py", "expansion_collect.py", "expansion_plan.py",
        "repair/rerun_appworld.py", "devcheck.py",
    ))
    source_files.extend((campaign.prompt, campaign.baseline.SPEC))
    source_hashes = {
        str(file.relative_to(campaign.source)): campaign.collect._fingerprint(file)["sha256"]
        for file in source_files
    }
    if plan.get("source_files") != source_hashes:
        raise ValueError("A ScholarEvolve input differs from the frozen sample source")
    return campaign.collect._fingerprint(path)


def build_remaining_jobs(campaign):
    from protocol import _group_tasks

    jobs, official = {}, {}
    for split in SPLITS:
        official[split] = campaign.read_split("test_" + split)
        groups = _group_tasks(official[split], f"official {split}")
        if (len(official[split]) != OFFICIAL_COUNTS[split]
                or any(variants != [f"{scenario}_{n}" for n in range(1, 4)]
                       for scenario, variants in groups.items())):
            raise ValueError(f"The official {split} split does not consist of complete scenarios")

        sampled = {task for job in campaign.batches.values() if job["stage"] == split
                   for task in job["task_ids"]}
        unique_remaining = set(official[split]) - sampled
        remaining = [task for variants in groups.values() if not sampled.intersection(variants)
                     for task in variants]
        if set(remaining) != unique_remaining or len(remaining) != sum(BATCH_SIZES[split]):
            raise ValueError(f"The 30% sample cannot be subtracted as complete {split} scenarios")

        start = 0
        for number, size in enumerate(BATCH_SIZES[split], start=1):
            name = f"remaining-{number:02d}-{split}"
            jobs[name] = dict(name=name, stage=split, split=f"test_{split}_legacy_full_{number:02d}",
                              task_ids=remaining[start:start + size], workers=WORKERS, port=campaign.port)
            start += size
    if set(official["normal"]) & set(official["challenge"]):
        raise ValueError("The official Normal and Challenge splits share a task")
    return jobs, official


def read_accepted_sample(campaign):
    collect = campaign.collect
    parent = campaign.run
    required = [parent / "gpu-smoke.json"]
    required.extend(parent / name / "accepted.json" for name in campaign.batches)
    required.extend(parent / sample / name for sample in ("sample10", "sample30")
                    for name in ("results.json", "normal-trajectories.json", "challenge-trajectories.json"))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("The 10% and 30% stages must both be complete: " + ", ".join(missing))

    results = {}
    for name, job in campaign.batches.items():
        directory = parent / name
        receipt = campaign.baseline.load_json(directory / "accepted.json")
        attempt_name = receipt["attempt"]
        if not attempt_name.startswith(("attempt-", "timeout-scored-attempt-")) or Path(attempt_name).name != attempt_name:
            raise ValueError(f"Invalid accepted attempt in {directory}")
        attempt = directory / attempt_name
        if not (attempt / "evaluation.json").is_file() or not (attempt / "complete.json").is_file():
            raise ValueError(f"The sample attempt is no longer complete: {attempt}")
        _, trial, artifacts = campaign.collect_attempt(attempt, job, campaign.world)
        verified = {"attempt": attempt_name, "task_ids": job["task_ids"], "appworld_code": CODE_VERSION,
                    "appworld_data": DATA_VERSION, "artifacts": artifacts}
        if receipt != verified:
            raise ValueError(f"The accepted sample receipt or native artifacts changed in {directory}")
        results[name] = (trial, artifacts)

    # All sample files were required above. The existing report writer revalidates their content.
    campaign.report({name: value for name, value in results.items() if name.startswith("initial-")}, "sample10")
    campaign.report(results, "sample30")
    gate = {path.relative_to(parent).as_posix(): collect._fingerprint(path) for path in required}
    return results, gate


def run_full(campaign, full, jobs, official, results):
    campaign.baseline.verify_service(campaign.port)
    accepted = {"normal": 0, "challenge": 0}

    def record(state, active):
        campaign.baseline.write_json(full / "progress.json", {
            "state": state, "active_batch": active, "reused_tasks": {"normal": 54, "challenge": 126},
            "new_tasks": accepted, "totals": OFFICIAL_COUNTS,
            "completed_batches": [name for name in results if name in jobs],
        })

    for name, job in jobs.items():
        record("running", name)
        print(f"Evaluating {name} ({len(job['task_ids'])} remaining tasks)", flush=True)
        results[name] = campaign.execute(job, full, full / "world")
        accepted[job["stage"]] += len(job["task_ids"])
        record("running", None)

    for split in SPLITS:
        observed = [cell["task_id"] for name, (trial, _) in results.items() if name.endswith("-" + split)
                    for cell in trial["cells"]]
        if len(observed) != len(official[split]) or set(observed) != set(official[split]):
            raise ValueError(f"The final {split} results do not cover the exact official split")

    campaign.report(results, "full585")
    output = [full / name for name in ("plan.json", "sample-gate.json", "results.json",
                                       "normal-trajectories.json", "challenge-trajectories.json")]
    output.extend(full / name / "accepted.json" for name in jobs)
    campaign.collect._write_once(full / "complete.json", {
        "state": "complete", "reused_tasks": 180, "new_tasks": 405, "scored_tasks": 585,
        "files": [campaign.collect._fingerprint(path) for path in output],
    })
    record("complete", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--port", type=int, default=37495)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Freeze the official complement without inference")
    modes.add_argument("--check-ready", action="store_true", help="Also verify accepted 10% and 30% results")
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Provide a valid TCP port")
    for name in ("source", "data_root", "run_root"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    sys.path.insert(0, str(args.source))
    campaign = Campaign(args)
    sample_plan = verify_sample_plan(campaign)
    jobs, official = build_remaining_jobs(campaign)
    full = args.run_root / "full585"
    full.mkdir(exist_ok=True)

    with (full / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign.collect._write_once(full / "plan.json", {
            "source_sample_plan": sample_plan,
            "full_driver_sha256": campaign.collect._fingerprint(Path(__file__))["sha256"],
            "expected_settings": campaign.expected, "task_workers": WORKERS,
            "official_splits": official, "reused_batches": campaign.batches, "batches": jobs,
        })
        campaign.prepare_world(full / "world", jobs.values())
        if args.check:
            print(json.dumps({"reused": 180, "batches": {name: len(job["task_ids"]) for name, job in jobs.items()}}),
                  flush=True)
            return
        with (args.run_root / "execution.lock").open("rb") as sample_lock:
            fcntl.flock(sample_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            results, receipt = read_accepted_sample(campaign)
            campaign.collect._write_once(full / "sample-gate.json", receipt)
            if args.check_ready:
                print("Accepted 10% and 30% samples verified; remaining official tasks ready", flush=True)
                return
            run_full(campaign, full, jobs, official, results)


if __name__ == "__main__":
    main()
