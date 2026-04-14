import argparse
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class RunSpec:
    name: str
    pid_file: Path
    log_file: Path
    exp_dir: Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval-seconds", type=int, default=60)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Format: name|pid_file|log_file|exp_dir",
    )
    return parser.parse_args()


def parse_run_specs(run_args: List[str]) -> List[RunSpec]:
    specs = []
    for item in run_args:
        parts = item.split("|")
        if len(parts) != 4:
            raise ValueError(f"Invalid --run value: {item}")
        name, pid_file, log_file, exp_dir = parts
        specs.append(
            RunSpec(
                name=name,
                pid_file=Path(pid_file),
                log_file=Path(log_file),
                exp_dir=Path(exp_dir),
            )
        )
    return specs


def read_pid(pid_file: Path) -> Optional[int]:
    if not pid_file.exists():
        return None
    text = pid_file.read_text().strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def pid_alive(pid: Optional[int]) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_latest_progress(log_file: Path) -> str:
    if not log_file.exists():
        return "log missing"
    try:
        lines = log_file.read_text(errors="replace").splitlines()
    except OSError:
        return "log unreadable"
    for line in reversed(lines):
        if "[progress]" in line or "[info] Epoch:" in line or "Training..." in line:
            return line.strip()
    return "no progress yet"


def latest_checkpoint(exp_dir: Path) -> str:
    if not exp_dir.exists():
        return "checkpoint dir missing"
    checkpoints = sorted(exp_dir.glob("multitask_model*.pth"))
    if not checkpoints:
        return "none"
    latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(latest.stat().st_mtime))
    return f"{latest.name} @ {ts}"


def format_run_status(spec: RunSpec) -> str:
    pid = read_pid(spec.pid_file)
    alive = pid_alive(pid)
    pid_text = str(pid) if pid is not None else "n/a"
    state = "running" if alive else "stopped"
    progress = read_latest_progress(spec.log_file)
    ckpt = latest_checkpoint(spec.exp_dir)
    log_mtime = (
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(spec.log_file.stat().st_mtime))
        if spec.log_file.exists()
        else "n/a"
    )
    return "\n".join(
        [
            f"[{spec.name}] {state}",
            f"pid: {pid_text}",
            f"log: {spec.log_file}",
            f"log_updated: {log_mtime}",
            f"latest_progress: {progress}",
            f"latest_checkpoint: {ckpt}",
        ]
    )


def main():
    args = parse_args()
    specs = parse_run_specs(args.run)
    args.status_file.parent.mkdir(parents=True, exist_ok=True)

    while True:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        blocks = [f"updated_at: {now}"]
        running = False
        for spec in specs:
            block = format_run_status(spec)
            blocks.append(block)
            if "[running]" in block:
                running = True
        content = "\n\n".join(blocks) + "\n"
        args.status_file.write_text(content)
        print(content, flush=True)
        if not any(pid_alive(read_pid(spec.pid_file)) for spec in specs):
            break
        time.sleep(max(args.interval_seconds, 5))


if __name__ == "__main__":
    main()
