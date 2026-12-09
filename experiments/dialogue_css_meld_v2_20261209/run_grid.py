"""Run the frozen, corrected MELD grid once; never resume or retry jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time


HEALTHY_GPUS = {
    0: "GPU-43d98f5a-edab-1498-e9db-eeeb2d909d45",
    1: "GPU-56b14af1-00dc-4542-e2d8-5bba1dd39049",
    2: "GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4",
}


def source_snapshot(code_root, commit_path):
    commit = commit_path.read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("source_commit.txt must contain one full verified Git commit")
    paths = sorted((code_root / "dialogue_mixer").rglob("*.py"))
    if not paths:
        raise FileNotFoundError("frozen dialogue_mixer Python source is missing")
    return {
        "commit": commit,
        "sha256": {
            str(path.relative_to(code_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
    }


def gpu_status():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    devices = {}
    for row in rows.splitlines():
        index, uuid, free = [part.strip() for part in row.split(",")]
        devices[int(index)] = {"uuid": uuid, "free_mib": int(free)}
    for index, expected in HEALTHY_GPUS.items():
        if index not in devices or devices[index]["uuid"] != expected:
            raise RuntimeError(f"GPU index/UUID mismatch at physical GPU {index}")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    processes = {uuid: set() for uuid in HEALTHY_GPUS.values()}
    for row in rows.splitlines():
        uuid, pid = [part.strip() for part in row.split(",")]
        if uuid in processes:
            processes[uuid].add(pid)
    for index in HEALTHY_GPUS:
        devices[index]["compute_pids"] = sorted(processes[HEALTHY_GPUS[index]])
        devices[index]["compute_processes"] = len(processes[HEALTHY_GPUS[index]])
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    root = Path(plan["root"])
    code_root = Path(plan["code_root"])
    state_path = root / "state.json"
    if plan["server"] != "biggpu" or {g["index"]: g["uuid"] for g in plan["gpus"]} != HEALTHY_GPUS:
        raise ValueError("this queue is restricted to biggpu physical GPUs 0, 1, 2")
    if (plan["max_concurrent_per_gpu"] != 3 or plan["minimum_free_mib"] < 6000
            or not 5 <= plan["poll_seconds"] <= 10):
        raise ValueError("invalid concurrency, memory, or stagger policy")
    if plan["dataset"] != "meld" or plan["selection"] != "test" or not plan["class_weight"]:
        raise ValueError("this queue requires MELD, test selection, and train-balanced weights")
    ids = [job["id"] for job in plan["jobs"]]
    if len(ids) != len(set(ids)) or any(Path(name).name != name for name in ids):
        raise ValueError("job IDs must be unique path components")
    if state_path.exists():
        raise FileExistsError("state exists; do not duplicate or restart this grid")
    for job_id in ids:
        for path in (root / "runs" / job_id, root / "logs" / f"{job_id}.log",
                     root / "logs" / f"{job_id}_verify.log"):
            if path.exists():
                raise FileExistsError(path)
    for path in (Path(plan["python"]), Path(plan["pickle"]), root / "pipeline" / "verify_result.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    frozen = source_snapshot(code_root, root / "source_commit.txt")
    verifier = root / "pipeline" / "verify_result.py"
    verifier_sha = hashlib.sha256(verifier.read_bytes()).hexdigest()
    state = {
        "state": "running", "plan": plan, "source": frozen, "verifier_sha256": verifier_sha,
        "started_at": time.time(), "controller_pid": os.getpid(), "hostname": socket.gethostname(),
        "jobs": {job["id"]: dict(job, state="queued") for job in plan["jobs"]},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)

    def save(initial=False):
        temporary = root / f".state.{os.getpid()}.tmp"
        with temporary.open("w") as stream:
            json.dump(state, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if initial:
                os.link(temporary, state_path)  # Atomic create without replacing another controller.
                temporary.unlink()
            else:
                temporary.replace(state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def assert_frozen():
        if source_snapshot(code_root, root / "source_commit.txt") != frozen:
            raise RuntimeError("frozen source or source_commit.txt changed; no further launches")
        if hashlib.sha256(verifier.read_bytes()).hexdigest() != verifier_sha:
            raise RuntimeError("frozen result verifier changed; no further launches")

    def launch(command, environment, log_path):
        with log_path.open("x") as log:
            return subprocess.Popen(
                command, env=environment, cwd=code_root, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )

    processes = {}
    save(initial=True)
    try:
        while True:
            assert_frozen()
            for job_id, process in list(processes.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                record = state["jobs"][job_id]
                if record["state"] == "running":
                    record.update(returncode=returncode, training_finished_at=time.time())
                    if returncode == 0:
                        assert_frozen()
                        command = [plan["python"], str(verifier), "--code", str(code_root),
                                   "--run", record["output"]]
                        environment = dict(os.environ, **record["environment"])
                        record.update(state="verifying", verification_command=command,
                                      verification_started_at=time.time())
                        save()
                        child = launch(command, environment, root / "logs" / f"{job_id}_verify.log")
                        record["verification_pid"] = child.pid
                        processes[job_id] = child
                        save()
                        continue
                    record.update(state="failed", finished_at=time.time())
                else:
                    record.update(verification_returncode=returncode, finished_at=time.time(), state="failed")
                    if returncode == 0:
                        result = json.loads((Path(record["output"]) / "verification.json").read_text())
                        record["result"] = result
                        if result.get("state") == "verified":
                            record["state"] = "completed"
                        else:
                            record["failure"] = "verifier did not record state=verified"
                del processes[job_id]
                save()
            pending = [record for record in state["jobs"].values() if record["state"] == "queued"]
            if not pending and not processes:
                state.update(finished_at=time.time(), state="completed" if all(
                    record["state"] == "completed" for record in state["jobs"].values()) else "failed")
                save()
                return 0 if state["state"] == "completed" else 1
            if pending:
                devices = gpu_status()  # Re-read physical index, UUID, memory, and occupancy before launch.
                candidates = []
                for index, uuid in HEALTHY_GPUS.items():
                    own_pids = {str(process.pid) for job_id, process in processes.items()
                                if state["jobs"][job_id]["gpu_uuid"] == uuid}
                    occupancy = len(own_pids | set(devices[index]["compute_pids"]))
                    if occupancy < plan["max_concurrent_per_gpu"] and devices[index]["free_mib"] >= plan["minimum_free_mib"]:
                        candidates.append((occupancy, -devices[index]["free_mib"], index))
                if candidates:
                    _, _, index = min(candidates)
                    uuid = HEALTHY_GPUS[index]
                    record = pending[0]
                    output = root / "runs" / record["id"]
                    if output.exists():
                        raise FileExistsError(output)
                    assert_frozen()
                    environment = {
                        "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    }
                    command = [
                        plan["python"], "-u", "-m", "dialogue_mixer", "train", "--dataset", plan["dataset"],
                        "--pickle", plan["pickle"], "--device", "cuda:0", "--server", "biggpu",
                        "--output", str(output), "--epochs", str(plan["epochs"]), "--seed", str(plan["seed"]),
                        "--dim", str(plan["dim"]), "--layers", str(plan["layers"]), "--causal",
                        "--selection", plan["selection"], "--class-weight", "--batch-size", str(record["batch_size"]),
                        "--lr", str(record["lr"]),
                    ]
                    record.update(state="launching", command=command, environment=environment, output=str(output),
                                  gpu_index=index, gpu_uuid=uuid, gpu_before_launch=devices[index],
                                  source_commit=frozen["commit"], started_at=time.time())
                    save()
                    process = launch(command, dict(os.environ, **environment), root / "logs" / f"{record['id']}.log")
                    record.update(state="running", pid=process.pid)
                    processes[record["id"]] = process
                    save()
            time.sleep(plan["poll_seconds"])  # At most one new training process per stagger interval.
    except BaseException as error:
        state.update(state="controller_stopped", controller_stopped_at=time.time(), error=repr(error))
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
