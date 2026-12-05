#!/usr/bin/env python3
"""Run queue for Colab that resumes interrupted runs after a lost session."""

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
# heartbeat on Drive keeps a second machine from starting the same queue; Drive syncs with a delay
HEARTBEAT_EVERY = 60
HEARTBEAT_VALID = 6 * 60


def log(msg: str, status: Path):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with status.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_state(run_dir: Path) -> str:
    last = run_dir / "weights" / "last.pt"
    if not last.exists():
        return "new"
    import torch
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return "finished" if ckpt.get("epoch", -1) == -1 else \
        f"interrupted (epoch {ckpt['epoch'] + 1})"


def call(cmd: list, status: Path) -> bool:
    log("$ " + " ".join(str(c) for c in cmd), status)
    r = subprocess.run([sys.executable, *map(str, cmd)])
    if r.returncode != 0:
        log(f"[!] exit code {r.returncode}, queue stopped", status)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--wait", action="store_true",
                    help="if another queue is running, wait for it to finish "
                         "instead of giving up (e.g. an overnight run)")
    args = ap.parse_args()

    args.project.mkdir(parents=True, exist_ok=True)
    status = args.project / "_queue_status.txt"

    import torch
    if not torch.cuda.is_available():
        log("[!] No GPU, stopping. Change the runtime type to T4.", status)
        return 1

    hb = args.project / "_queue_heartbeat"

    def hb_age():
        try:
            return time.time() - float(hb.read_text().strip() or 0)
        except (OSError, ValueError):
            return float("inf")

    if hb_age() < HEARTBEAT_VALID:
        if not args.wait:
            log(f"[!] Another queue sent a heartbeat {hb_age():.0f} s ago, "
                f"not starting a second one. If that machine is surely gone, "
                f"try again in {HEARTBEAT_VALID - hb_age():.0f} s.", status)
            return 1
        log("Waiting for the running queue to finish...", status)
        while hb_age() < HEARTBEAT_VALID:
            time.sleep(HEARTBEAT_EVERY)

    q = json.loads(args.queue.read_text())

    stop = threading.Event()

    def beat():
        while not stop.is_set():
            hb.write_text(str(time.time()))
            stop.wait(HEARTBEAT_EVERY)
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        log(f"Queue START, GPU: {torch.cuda.get_device_name(0)}", status)
        return execute(q, args.project, status)
    finally:
        stop.set()
        thread.join()
        hb.unlink(missing_ok=True)


def execute(q: dict, project: Path, status: Path) -> int:
    for job in q["runs"]:
        run_dir = project / job["name"]
        state = run_state(run_dir)
        log(f"{job['name']}: {state}", status)
        if state == "finished":
            continue
        cmd = [TOOLS / "train.py", "--name", job["name"], "--project", project]
        if state == "new":
            cmd += ["--data", job["data"], "--note", job.get("note", ""),
                    *job.get("args", [])]
        else:
            cmd += ["--resume"]
        if not call(cmd, status):
            return 1
        log(f"{job['name']}: training finished", status)

    for job in q["runs"]:
        if (project / job["name"] / "eval_valid.json").exists():
            continue
        if not call([TOOLS / "evaluate.py", "--run", job["name"],
                     "--project", project, "--data", job["data"]], status):
            return 1

    for ev in q.get("evals", []):
        for name in ev["runs"]:
            if (project / name / f"eval_valid{ev['tag']}.json").exists():
                continue
            if not (project / name / "weights" / "best.pt").exists():
                log(f"[!] {name}: no best.pt, skipping evaluation {ev['tag']}", status)
                continue
            cmd = [TOOLS / "evaluate.py", "--run", name, "--project", project,
                   "--data", ev["data"], "--tag", ev["tag"]]
            if ev.get("by"):
                cmd += ["--by", ev["by"]]
            if not call(cmd, status):
                return 1

    m = q.get("merged")
    if m:
        out = project / f"merged_{Path(m['data']).parent.name}_valid.json"
        if not out.exists():
            if not call([TOOLS / "evaluate_merged.py", "--runs", *m["runs"],
                         "--project", project, "--data", m["data"]], status):
                return 1

    log("Queue DONE, all runs and evaluations are ready", status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
