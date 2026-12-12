"""Run Qwen3.5-27B on the frozen sample in the native AppWorld 0.1.3.post1 environment."""

from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import inspect
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


CODE_VERSION = "0.1.3.post1"
DATA_VERSION = "0.1.0"
MODEL = "Qwen/Qwen3.5-27B"
MODEL_REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
TENSOR_PARALLEL = 1
PIPELINE_PARALLEL = 3
ROSTER_SHA256 = "97418b8a21a1a6f7e6722e992a5ec1fcd00c672ecb9b4a2d598e551d8d4c65a0"
INPUTS = Path(__file__).resolve().parent / "legacy-inputs"
EXPECTED_BATCHES = (("initial-normal", 18), ("initial-challenge", 42),
                    ("delta-normal", 36), ("delta-challenge", 84))
WORKERS = 8


class Campaign:
    def __init__(self, args):
        # Keep the baseline imports rooted in the exact source tree passed at launch.
        import appworld
        from openai import DefaultHttpxClient, OpenAI
        import appworld_qwen36
        import expansion_collect
        import protocol
        from repair.rerun_appworld import score_reported_timeouts
        from scholarevolve.envs.appworld.host import DEFAULT_PROMPT

        self.baseline = appworld_qwen36
        # The shared service and collection checks read these values in this process.
        self.baseline.MODEL = MODEL
        self.baseline.MODEL_REVISION = MODEL_REVISION
        self.collect = expansion_collect
        self.timeout_score = score_reported_timeouts
        self.source = args.source
        self.data_root = args.data_root
        self.run = args.run_root
        self.world = self.run / "world"
        self.model = self.baseline.MODEL
        self.prompt = Path(DEFAULT_PROMPT)
        self.port = args.port
        self.python = Path(sys.executable)
        if (self.data_root / "data/version.txt").read_text().strip() != DATA_VERSION:
            raise ValueError("The original AppWorld data bundle must contain data version 0.1.0")
        packages = ("appworld", "SQLAlchemy", "sqlmodel", "pydantic", "openai", "httpx")
        self.packages = {package: version(package) for package in packages}
        if self.packages["appworld"] != CODE_VERSION or appworld.__version__ != CODE_VERSION:
            raise ValueError("The harness must use the AppWorld 0.1.3.post1 interpreter")
        if (not self.packages["pydantic"].startswith("1.")
                or not self.packages["SQLAlchemy"].startswith("1.4.")
                or self.packages["sqlmodel"] not in {"0.0.8", "0.0.9", "0.0.10"}):
            raise ValueError(f"Incompatible legacy AppWorld package versions: {self.packages}")
        roster = INPUTS / "historical-plan.json"
        if self.collect._fingerprint(roster)["sha256"] != ROSTER_SHA256:
            raise ValueError("Original fixed 180-task roster changed")
        plan = self.baseline.load_json(roster)
        self.config = self.baseline.load_json(INPUTS / "historical-config.json")
        self.expected = deepcopy(plan["expected_settings"])
        expected_appworld = self.expected["appworld_config"]
        if self.config["environment"]["appworld_config"] != expected_appworld:
            raise ValueError("The base AppWorld configuration differs from the archived run")
        if expected_appworld.pop("raise_on_unsafe_execution") is not True:
            raise ValueError("Unexpected archived execution policy")
        expected_appworld["null_patch_unsafe_execution"] = True
        if not expected_appworld.keys() <= inspect.signature(appworld.AppWorld).parameters.keys():
            raise ValueError("Installed AppWorld cannot take the legacy environment options")
        if (self.config["backbone"]["model"] != plan["model"] or self.expected["model"] != plan["model"]
                or self.collect._fingerprint(self.prompt)["sha256"] != self.expected["prompt_sha256"]
                or self.expected["num_workers"] != WORKERS):
            raise ValueError("Reference model, prompt or total workers differ from the frozen sample")
        self.config["backbone"]["model"] = self.model
        self.expected["model"] = self.model

        official_splits = {name: self.read_split("test_" + name) for name in ("normal", "challenge")}
        if {key: len(value) for key, value in official_splits.items()} != {"normal": 168, "challenge": 417}:
            raise ValueError("Unexpected official test split sizes in AppWorld 0.1.0")
        if tuple((batch["name"], len(batch["task_ids"])) for batch in plan["batches"]) != EXPECTED_BATCHES:
            raise ValueError("Unexpected fixed roster batch sizes or order")
        ids = [tid for batch in plan["batches"] for tid in batch["task_ids"]]
        if len(set(ids)) != len(ids) or len(ids) != 180:
            raise ValueError("Duplicate or missing frozen task IDs")
        self.batches = {}
        for batch in plan["batches"]:
            name, stage, task_ids = (batch[name] for name in ("name", "stage", "task_ids"))
            if not set(task_ids) <= set(official_splits[stage]):
                raise ValueError(f"Tasks of {name} are missing from the matching old official split")
            scenarios = protocol._group_tasks(task_ids, name)
            if any(set(group) != {f"{scenario}_{n}" for n in range(1, 4)}
                   for scenario, group in scenarios.items()):
                raise ValueError(f"Missing scenario variants from {name}")
            self.batches[name] = dict(name=name, stage=stage, split=batch["split"],
                                      task_ids=task_ids, workers=WORKERS, port=self.port)

    def read_split(self, name):
        path = self.data_root / "data/datasets" / f"{name}.txt"
        task_ids = [line.partition(":")[0].strip()
                    for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not task_ids or len(set(task_ids)) != len(task_ids):
            raise ValueError(f"Empty or duplicate task IDs in {path}")
        return task_ids

    def prepare_world(self, world, jobs):
        datasets = world / "data/datasets"
        datasets.mkdir(parents=True, exist_ok=True)
        old_data = self.data_root / "data"
        links = [(item, world / "data" / item.name) for item in old_data.iterdir()
                 if item.name != "datasets"]
        links += [(item, datasets / item.name) for item in (old_data / "datasets").glob("*.txt")]
        for source, destination in links:
            if not destination.is_symlink():
                destination.symlink_to(source, target_is_directory=source.is_dir())
            if destination.resolve() != source.resolve():
                raise ValueError(f"AppWorld world contains an unexpected source link: {destination}")
        for job in jobs:
            destination = datasets / (job["split"] + ".txt")
            content = "\n".join(job["task_ids"]) + "\n"
            if not destination.exists():
                with destination.open("x", encoding="utf-8") as stream:
                    stream.write(content)
            if destination.is_symlink() or destination.read_text(encoding="utf-8") != content:
                raise ValueError(f"AppWorld world contains an unexpected fixed split: {destination}")
        (world / "experiments/outputs").mkdir(parents=True, exist_ok=True)

    def freeze(self):
        source_files = list((self.source / "scholarevolve").rglob("*.py"))
        source_files += [
            self.source / name
            for name in ("appworld_qwen36.py", "protocol.py", "expansion_collect.py",
                         "expansion_plan.py", "repair/rerun_appworld.py", "devcheck.py")
        ]
        source_files += [self.prompt, self.baseline.SPEC]
        fingerprints = {str(path.relative_to(self.source)): self.collect._fingerprint(path)["sha256"]
                        for path in source_files}
        contract = {
            "source_files": fingerprints, "driver_sha256": self.collect._fingerprint(Path(__file__))["sha256"],
            "config_sha256": self.collect._fingerprint(INPUTS / "historical-config.json")["sha256"],
            "model": self.model, "model_revision": self.baseline.MODEL_REVISION,
            "harness": "ScholarEvolve Initial", "appworld_code": CODE_VERSION, "appworld_data": DATA_VERSION,
            "interpreter": str(self.python), "packages": self.packages, "data_root": str(self.data_root),
            "scorer": "AppWorld native", "roster_sha256": ROSTER_SHA256, "expected_settings": self.expected,
            "port": self.port, "tensor_parallel": TENSOR_PARALLEL,
            "pipeline_parallel": PIPELINE_PARALLEL, "task_workers": WORKERS,
            "batches": self.batches,
        }
        self.collect._write_once(self.run / "plan.json", contract)
        self.prepare_world(self.world, self.batches.values())

    def collect_attempt(self, attempt, job, world):
        if not (attempt / "evaluation.json").is_file():
            attempt = self.timeout_score(attempt, job)
        score = self.baseline.validate_scoring(attempt, job["task_ids"])
        self.collect._write_once(attempt / "complete.json", dict(stage=job["stage"], **score))
        trial, artifacts, actual = self.collect._load_source(attempt, job["stage"], job, world)
        expected = dict(self.expected, num_workers=job["workers"])
        runner_config = self.baseline.load_json(attempt / "trial1/runner_config.json")
        if actual != expected or runner_config["base_url"] != self.baseline.endpoint(job["port"]):
            raise ValueError(f"Runtime settings differ from the frozen contract for {job['name']}")
        for native in artifacts["appworld_native"]["tasks"].values():
            for file, want in (("code", CODE_VERSION), ("data", DATA_VERSION)):
                observed = (Path(native["path"]) / "version" / (file + ".txt")).read_text().strip()
                if observed != want:
                    raise ValueError(f"Unexpected native AppWorld {file} for {native['path']}: {observed}")
        if (attempt / "timeout-policy.json").is_file():
            timeout = self.baseline.load_json(attempt / "timeout-policy.json")
            original = timeout["original_runner_output"]
            if self.collect._fingerprint(Path(original["path"])) != original:
                raise ValueError(f"The original timeout evidence changed in {attempt}")
            artifacts["timeout_policy"] = timeout
        return attempt, trial, artifacts

    def execute(self, job, run, world, trace=False):
        directory = run / job["name"]
        directory.mkdir(exist_ok=True, parents=True)
        receipt_path = directory / "accepted.json"
        if receipt_path.is_file():
            receipt = self.baseline.load_json(receipt_path)
            attempt_name = receipt["attempt"]
            if not attempt_name.startswith(("attempt-", "timeout-scored-attempt-")) or Path(attempt_name).name != attempt_name:
                raise ValueError(f"Invalid prior attempt in {receipt_path}")
            attempt, trial, artifacts = self.collect_attempt(directory / attempt_name, job, world)
        else:
            finished = sorted(
                (path for path in directory.glob("attempt-*") if (path / "trial1/runner_output.json").is_file()),
                reverse=True,
            )
            for attempt in finished:
                try:
                    attempt, trial, artifacts = self.collect_attempt(attempt, job, world)
                except (OSError, ValueError) as error:
                    print(f"Preserving unaccepted attempt {attempt}: {error}", flush=True)
                else:
                    break
            else:
                attempt = self.run_attempt(directory, job, world, trace)
                attempt, trial, artifacts = self.collect_attempt(attempt, job, world)
        verified = {"attempt": attempt.name, "task_ids": job["task_ids"],
                    "appworld_code": CODE_VERSION, "appworld_data": DATA_VERSION,
                    "artifacts": artifacts}
        self.collect._write_once(receipt_path, verified)
        return trial, artifacts

    def run_attempt(self, directory, job, world, trace):
        attempt = directory / f"attempt-{uuid4().hex[:12]}"
        attempt.mkdir()
        config = deepcopy(self.config)
        config["environment"].update(root=str(world), python=str(self.python),
                                     experiment_prefix=f"legacy-{job['name']}-{attempt.name}",
                                     appworld_config=self.expected["appworld_config"],
                                     workers=job["workers"])
        config["backbone"]["base_url"] = self.baseline.endpoint(job["port"])
        config_path = attempt / "experiment_config.json"
        self.baseline.write_json(config_path, config)
        environment = dict(os.environ, BACKBONE_API_KEY="EMPTY", APPWORLD_ROOT=str(world))
        environment.pop("SCHOLAREVOLVE_DEV_TRACE_DIR", None)
        if trace:
            environment["SCHOLAREVOLVE_DEV_TRACE_DIR"] = str(attempt / "requests")
        with (attempt / "evaluate.log").open("ab") as log:
            command = [str(self.python), "-B", "-m", "scholarevolve", "evaluate",
                       "--config", str(config_path), "--spec", str(self.baseline.SPEC),
                       "--split", job["split"], "--trials", "1", "--out", str(attempt)]
            result = subprocess.run(command, cwd=self.source, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if not (attempt / "trial1/runner_output.json").is_file():
            raise RuntimeError(f"{job['name']} did not leave runner output (exit {result.returncode}); "
                               f"see {attempt / 'evaluate.log'}")
        return attempt

    def probe(self, port, run, job_name, task_ids, workers):
        import devcheck

        devcheck.MODEL = self.model
        job = dict(name=job_name, stage="dev", split="dev_" + job_name.replace("-", "_"),
                   task_ids=task_ids, workers=workers, port=port)
        world = run / "world"
        self.prepare_world(world, [job])
        self.baseline.verify_service(port)
        trial, artifacts = self.execute(job, run, world, trace=True)
        directory = Path(artifacts["stage_path"])
        config = self.baseline.load_json(directory / "trial1/runner_config.json")
        request_dir = directory / "requests"
        checks = {}
        for status in trial["statuses"]:
            task = status["task_id"]
            pairs, final, total = devcheck._request_pairs(
                request_dir / f"{task}.jsonl", task, status["dev_trace_attempt_id"])
            steps, exhausted = devcheck._check_history(pairs, config, status, self.prompt.read_text(encoding="utf-8"))
            if steps < 1 or exhausted or final["infra_error"]:
                raise RuntimeError(f"Dev protocol check did not execute a valid model action: {task}")
            checks[task] = {"executed_model_steps": steps, "http_requests": total,
                            "finished": status["completed"], "path": str(directory)}
        return checks

    def dev_tasks(self):
        dev_ids = []
        scenarios = set()
        for task_id in self.read_split("dev"):
            scenario = task_id.rsplit("_", 1)[0]
            if scenario not in scenarios:
                dev_ids.append(task_id)
                scenarios.add(scenario)
            if len(dev_ids) == 2:
                break
        if len(dev_ids) != 2:
            raise ValueError("Need two different Dev scenarios for the protocol check")
        return dev_ids

    def smoke(self):
        checks = self.probe(self.port, self.run / "smoke", "smoke", self.dev_tasks(), 2)
        self.collect._write_once(self.run / "gpu-smoke.json", checks)

    def report(self, results, label):
        destination = self.run / label
        destination.mkdir(exist_ok=True)
        summary = {"appworld_code": CODE_VERSION, "appworld_data": DATA_VERSION,
                   "model": self.model, "model_revision": self.baseline.MODEL_REVISION,
                   "harness": "ScholarEvolve Initial", "scorer": "AppWorld native", "stages": {}}
        for split in ("normal", "challenge"):
            names = [name for name in results if name.endswith("-" + split)]
            cells, statuses, batches = [], [], {}
            for name in names:
                trial, artifacts = results[name]
                cells.extend(trial["cells"])
                statuses.extend(trial["statuses"])
                batches[name] = artifacts
            ids = [cell["task_id"] for cell in cells]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate {split} results")
            merged = destination / f"{split}-trajectories.json"
            self.collect._write_once(merged, {"cells": cells, "statuses": statuses})
            summary["stages"][split] = dict(**self.collect._metrics(cells, ids), batches=batches,
                                             trajectories=str(merged))
        path = destination / "results.json"
        self.collect._write_once(path, summary)
        print(f"Verified {path}", flush=True)

    def evaluate(self, initial_only):
        if not (self.run / "gpu-smoke.json").is_file():
            raise RuntimeError("Complete the real-model Dev smoke check before starting the test batches")
        self.baseline.verify_service(self.port)
        results = {}
        for name, job in self.batches.items():
            print(f"Evaluating {name} ({len(job['task_ids'])} tasks)", flush=True)
            results[name] = self.execute(job, self.run, self.world)
            if name == "initial-challenge":
                self.report(results, "sample10")
                if initial_only:
                    return
        self.report(results, "sample30")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--port", "--ports", type=int, default=37495)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Validate versions, source and task roster")
    modes.add_argument("--preflight", action="store_true", help="Exercise the runner against a CPU mock")
    modes.add_argument("--smoke", action="store_true", help="Check two Dev tasks on the real model")
    modes.add_argument("--initial-only", action="store_true", help="Stop after the frozen first 60 tasks")
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Provide a valid TCP port")
    for name in ("source", "data_root", "run_root"):
        setattr(args, name, getattr(args, name).resolve())
    sys.path.insert(0, str(args.source))
    args.run_root.mkdir(exist_ok=True, parents=True)
    with (args.run_root / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = Campaign(args)
        campaign.freeze()
        if args.check:
            print(json.dumps({name: len(job["task_ids"])
                              for name, job in campaign.batches.items()}), flush=True)
        elif args.preflight:
            from legacy_preflight import run_preflight

            run_preflight(campaign)
        elif args.smoke:
            campaign.smoke()
        else:
            campaign.evaluate(args.initial_only)


if __name__ == "__main__":
    main()
