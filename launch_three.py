#!/usr/bin/env python3
"""Validate or detach the three-GPU Qwen3.5-27B legacy AppWorld campaign."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4


DOCKER = ["docker"]
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}")
MIN_GPU_MEMORY = 23552  # Permit driver overhead on nominal 24 GiB GPUs.
LABEL = "scholarevolve.appworld.qwen35-legacy-launch"
PORT = 37495
REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
REQUIRED_INDICES = ("1", "6", "7")


class GPUUnavailable(RuntimeError):
    """At least one requested GPU is in use."""


def output(args, timeout=10):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()


def gpu_rows(fields, *, processes=False):
    query = "--query-compute-apps=" if processes else "--query-gpu="
    result = output(["nvidia-smi", query + fields, "--format=csv,noheader,nounits"])
    return [tuple(field.strip() for field in line.split(","))
            for line in result.splitlines() if line and line != "No running processes found"]


def compute_pids(uuids):
    return {pid for uuid, pid in gpu_rows("gpu_uuid,pid", processes=True) if uuid in uuids}


def active_scheduler():
    scontrol = shutil.which("scontrol")
    if not scontrol:
        return False
    result = subprocess.run([scontrol, "ping"], capture_output=True, text=True, timeout=8)
    return bool(re.search(r"\bis UP\b", result.stdout))


def explicit_docker_allocations():
    containers = output(DOCKER + ["ps", "-q", "--no-trunc"]).splitlines()
    if not containers:
        return {}
    fmt = ('{{.Id}}|{{json .HostConfig.DeviceRequests}}|{{.HostConfig.Runtime}}|'
           '{{json .HostConfig.Devices}}|{{range .Config.Env}}'
           '{{if eq (printf "%.23s" .) "NVIDIA_VISIBLE_DEVICES="}}{{.}}{{end}}{{end}}')
    result = {}
    for line in output(DOCKER + ["inspect", "--format", fmt, *containers]).splitlines():
        cid, requests, runtime, devices, visible = line.split("|", 4)
        requests = json.loads(requests) or []
        ids = set()
        for request in requests:
            capabilities = {cap for group in (request.get("Capabilities") or []) for cap in group}
            if request.get("Driver") == "nvidia" or "gpu" in capabilities:
                ids.update(request.get("DeviceIDs") or [])
        for device in json.loads(devices) or []:
            match = re.fullmatch(r"/dev/nvidia(\d+)", device.get("PathOnHost", ""))
            if match:
                ids.add(match[1])
        if (runtime == "nvidia" or requests or ids) and visible.startswith("NVIDIA_VISIBLE_DEVICES="):
            ids.update(visible.partition("=")[2].split(","))
        # Broad visibility alone does not describe a per-device reservation.
        result[cid[:12]] = {item for item in ids if item.isdigit() or GPU_UUID.fullmatch(item)}
    return result


def select_gpus(selectors, allow_shared_device_access=False):
    rows = gpu_rows("index,uuid,memory.total,memory.used,utilization.gpu")
    devices = {key: (index, uid, int(total), int(used), int(util))
               for index, uid, total, used, util in rows
               for key in (index, uid)}
    if len(selectors) != 3 or any(selector not in devices for selector in selectors):
        raise ValueError("Select three GPUs by index or full UUID.")
    selected = [devices[selector] for selector in selectors]
    uuids = [row[1] for row in selected]
    if len(set(uuids)) != 3:
        raise ValueError("Select three distinct GPUs.")
    if active_scheduler():
        raise RuntimeError("Slurm is responding. Obtain the requested cards through the scheduler first.")
    allocated = {} if allow_shared_device_access else explicit_docker_allocations()
    pids = compute_pids(set(uuids))
    for index, uid, total, used, util in selected:
        if total < MIN_GPU_MEMORY:
            raise RuntimeError(f"GPU {index} exposes {total} MiB. The TP=1, PP=3 deployment requires at least 24 GiB per stage.")
        claims = [cid for cid, ids in allocated.items() if index in ids or uid in ids]
        if used > 64 or util != 0 or claims:
            raise GPUUnavailable(f"GPU {index} is unavailable: {used} MiB in use, {util}% utilization, explicit container allocations {claims}.")
    if pids:
        raise GPUUnavailable("At least one selected GPU has running compute processes.")
    return selected


def acquire(stack, path):
    descriptor = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    stack.callback(os.close, descriptor)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptor


def inspect_owner(container, token):
    fmt = '{{index .Config.Labels "' + LABEL + '"}} {{.Config.User}} {{.State.Running}}'
    result = subprocess.run(DOCKER + ["inspect", "--type", "container", "--format", fmt, container],
                            capture_output=True, text=True, timeout=8)
    if result.returncode:
        if "No such" in result.stderr:
            return False
        raise RuntimeError("Docker could not verify the experiment container.")
    return result.stdout.split() == [token, f"{os.getuid()}:{os.getgid()}", "true"]


def stop_own(container, token):
    if inspect_owner(container, token):
        subprocess.run(DOCKER + ["stop", "-t", "15", container], check=True, timeout=25)


def write_status(path, **record):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def is_within(path, root):
    return path == root or root in path.parents


def watch(container, token, status, uuids):
    waiter = subprocess.Popen(DOCKER + ["wait", container], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    foreign = set()
    stopped_for_conflict = False
    while waiter.poll() is None:
        try:
            if not inspect_owner(container, token):
                break
            running = compute_pids(set(uuids))
            own = set(output(DOCKER + ["top", container, "-eo", "pid"]).splitlines()[1:])
            outside = running.difference(pid.strip() for pid in own)
            if foreign.intersection(outside):
                stop_own(container, token)
                stopped_for_conflict = True
                break
            foreign = outside
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            print(f"GPU check failed: {type(exc).__name__}", flush=True)
        time.sleep(2 if foreign else 7)
    stdout, _ = waiter.communicate(timeout=30)
    code = int(stdout.strip()) if waiter.returncode == 0 and stdout.strip().isdigit() else None
    old_status = json.loads(Path(status).read_text(encoding="utf-8"))
    old_status.update(
        state="stopped_to_avoid_gpu_conflict" if stopped_for_conflict else "exited",
        exit_code=code,
    )
    write_status(status, **old_status)


def docker_command(project, code, model, run):
    command = DOCKER + ["run", "--pull", "never", "--init", "--rm", "--network", "none",
                        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                        "--user", f"{os.getuid()}:{os.getgid()}", "--tmpfs", "/tmp:rw,exec,size=8g",
                        "--mount", f"type=bind,source={project},target={project},readonly",
                        "--mount", f"type=bind,source={run},target={run}",
                        "--workdir", str(project / "src"), "--entrypoint", "/bin/bash"]
    for path in dict.fromkeys((code, model)):
        if not is_within(path, project):
            command.extend(["--mount", f"type=bind,source={path},target={path},readonly"])
    return command


def launch(args):
    os.umask(0o077)
    project = args.project_root.resolve(strict=True)
    code = Path(__file__).resolve().parent
    model = args.model_dir.resolve(strict=True)
    run = (project / "runs" / "legacy180").resolve()
    if not is_within(run, project):
        raise ValueError("The run directory must be inside the project directory.")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image):
        raise ValueError("Pass the locally installed Docker image ID (sha256:...).")
    output(DOCKER + ["image", "inspect", "--format", "{{.Id}}", args.image])
    run.mkdir(parents=True, exist_ok=True)
    command = docker_command(project, code, model, run)
    selectors = tuple(args.gpus or REQUIRED_INDICES)
    inner = [args.image, str(code / "run_three_inside.sh"), str(project), str(model)]
    if args.check:
        if args.gpus:
            print(json.dumps({"gpu_check": select_gpus(selectors, args.allow_shared_device_access)}), flush=True)
        subprocess.run(command + ["-e", "NVIDIA_VISIBLE_DEVICES=void", "--cpus", "2",
                                  "--memory", "8g"] + inner + ["--check"], check=True)
        return
    completed = run / "full585" / "complete.json"
    if completed.is_file():
        receipt = json.loads(completed.read_text(encoding="utf-8"))
        if receipt.get("state") != "complete" or receipt.get("scored_tasks") != 585:
            raise RuntimeError(f"Unrecognized completion receipt: {completed}")
        print(f"Results already collected: {run / 'full585' / 'results.json'}")
        return {"state": "complete", "receipt": str(completed)}
    model_receipt = json.loads((model / "verified.json").read_text(encoding="utf-8"))
    engine_receipt = json.loads((project / "inputs/vllm-ready.json").read_text(encoding="utf-8"))
    if model_receipt.get("revision") != REVISION or model_receipt.get("shards_verified") != 11:
        raise RuntimeError("The pinned BF16 snapshot has not passed verification.")
    if engine_receipt.get("vllm") != "0.27.1+cu129" or engine_receipt.get("packages") != 197:
        raise RuntimeError("The pinned vLLM environment has not passed verification.")
    if not (run / "cpu-preflight.json").is_file():
        raise RuntimeError("The legacy AppWorld CPU preflight receipt is missing.")

    with ExitStack() as stack:
        lock_dir = (args.lock_dir or project / ".gpu-locks").resolve()
        lock_dir.mkdir(parents=True, exist_ok=True)
        locks = [acquire(stack, run / "launcher.lock")]
        selected = select_gpus(selectors, args.allow_shared_device_access)
        uuids = [row[1] for row in selected]
        locks += [acquire(stack, lock_dir / uuid) for uuid in sorted(uuids)]
        if [row[1] for row in select_gpus(selectors, args.allow_shared_device_access)] != uuids:
            raise RuntimeError("Selected GPU UUIDs changed during checks.")

        token = uuid4().hex
        name = f"appworld-qwen35-legacy585-{token[:10]}"
        joined = ",".join(uuids)
        mode = "--full"
        device_arg = '"device=' + joined + '"'
        arguments = command + ["-d", "--name", name, "--label", f"{LABEL}={token}",
                               "--shm-size", "16g", "--gpus", device_arg,
                               "-e", f"NVIDIA_VISIBLE_DEVICES={joined}"]
        container = output(arguments + inner + [mode, token, *uuids], timeout=45)
        if not re.fullmatch(r"[0-9a-f]{64}", container):
            raise RuntimeError("Docker returned an unexpected container identity.")
        status = run / f"launch-{token}.json"
        try:
            write_status(status, state="started", container=container, image=args.image,
                         model="Qwen/Qwen3.5-27B", model_revision=REVISION,
                         topology="one model, TP=1, PP=3", port=PORT, pipeline_stages=[{
                             "indices": [row[0]], "uuids": [row[1]],
                         } for row in selected], mode=mode,
                         allow_shared_device_access=args.allow_shared_device_access)
            with (run / f"gpu-monitor-{token}.log").open("a") as log:
                subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--watch",
                                  container, token, str(status), *uuids], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(locks),
                                 start_new_session=True)
        except BaseException:
            stop_own(container, token)
            raise
    launch_result = {"state": "started", "container": container, "name": name, "receipt": str(status)}
    print(json.dumps(launch_result, ensure_ascii=False), flush=True)
    return launch_result


def wait_for_cards(args):
    project = args.project_root.resolve(strict=True)
    run = (project / "runs" / "legacy180").resolve()
    if not is_within(run, project):
        raise ValueError("The run directory must be inside the project directory.")
    run.mkdir(parents=True, exist_ok=True)
    status = run / "queue.json"
    selectors = list(args.gpus or REQUIRED_INDICES)
    with ExitStack() as stack:
        acquire(stack, run / "launch-queue.lock")
        prior_reason = None
        while True:
            try:
                result = launch(args)
            except (BlockingIOError, GPUUnavailable) as error:
                reason = str(error) if isinstance(error, GPUUnavailable) else "The experiment or a GPU has an active lock."
                if reason != prior_reason:
                    write_status(status, state="waiting_for_gpus", gpu_selectors=selectors,
                                 reason=reason, checked_at=time.time())
                    print(reason, flush=True)
                    prior_reason = reason
                time.sleep(15)
            except Exception as error:
                write_status(status, state="blocked", reason=str(error), checked_at=time.time())
                raise
            else:
                write_status(status, **result, gpu_selectors=selectors, checked_at=time.time())
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--allow-shared-device-access", action="store_true",
                        help="Allow device visibility in other containers while still rejecting active GPU use.")
    parser.add_argument("--gpus", nargs=3, metavar="GPU", help="GPU indices or UUIDs in pipeline order (default: 1 6 7)")
    parser.add_argument("--lock-dir", type=Path, help="Share card locks with other launches using this directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--wait", action="store_true", help="Wait for the three selected cards to become available.")
    modes.add_argument("--watch", nargs=6, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.watch:
        container, token, status, *uuids = args.watch
        if (not re.fullmatch(r"[0-9a-f]{64}", container)
                or not re.fullmatch(r"[0-9a-f]{32}", token)
                or any(not GPU_UUID.fullmatch(uuid) for uuid in uuids)):
            parser.error("Invalid detached monitor identity.")
        watch(container, token, status, uuids)
    else:
        if not all((args.project_root, args.model_dir, args.image)):
            parser.error("--project-root, --model-dir, and --image are required.")
        if args.wait:
            wait_for_cards(args)
        else:
            launch(args)


if __name__ == "__main__":
    main()
