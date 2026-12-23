"""Create a run directory and record the code and scheduler context."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys


def utc_now():
    return datetime.now(timezone.utc)


def git(*args):
    return subprocess.check_output(["git", *args])


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def start():
    started = utc_now()
    job = os.environ["SLURM_JOB_ID"]
    commit = git("rev-parse", "HEAD").decode().strip()
    status = git("status", "--porcelain", "--untracked-files=all").decode()
    dirty = bool(status.strip())
    if dirty and os.environ.get("S2S_REQUIRE_CLEAN") == "1":
        raise RuntimeError("Commit all required code before submitting this experiment.")
    name = f"{started:%Y%m%dT%H%M%SZ}_job-{job}_git-{commit[:7]}"
    if dirty:
        name += "-dirty"
    if os.environ.get("SLURM_ARRAY_TASK_ID"):
        name += f"_task-{os.environ['SLURM_ARRAY_TASK_ID']}"
    if os.environ.get("SLURM_RESTART_COUNT", "0") != "0":
        name += f"_restart-{os.environ['SLURM_RESTART_COUNT']}"
    run = Path("runs", name).resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "metrics").mkdir()
    (run / "git-status.txt").write_text(status)
    (run / "git-diff.patch").write_bytes(git("diff", "--binary", "HEAD"))
    locks = {}
    for filename in ("flake.lock", "pixi.lock"):
        path = Path(filename)
        if path.is_file():
            locks[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(run / "metadata.json", {
        "started_at_utc": started.isoformat(),
        "git_commit": commit,
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
        "git_dirty": dirty,
        "initial_lockfile_sha256": locks,
        "slurm": {key: os.environ.get(key) for key in (
            "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION",
            "SLURM_JOB_NODELIST", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK",
            "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT",
            "CUDA_VISIBLE_DEVICES",
        )},
    })
    return run


def finish(run, code):
    locks = {}
    for filename in ("flake.lock", "pixi.lock"):
        path = Path(filename)
        if path.is_file():
            locks[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(run / "summary.json", {
        "finished_at_utc": utc_now().isoformat(),
        "script_exit_code": code,
        "script_status": "completed" if code == 0 else "failed",
        "final_lockfile_sha256": locks,
    })


if __name__ == "__main__":
    if sys.argv[1:] == ["start"]:
        print(start())
    elif len(sys.argv) == 4 and sys.argv[1] == "finish":
        finish(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        raise SystemExit("Usage: run_record.py start | finish RUN_DIR EXIT_CODE")
