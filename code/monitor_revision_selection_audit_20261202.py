"""Passive independent supervisor; never fits, restarts, or kills scientific jobs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time


def birth(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if text[0] == "Z" else text[19]
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    started = birth(args.pid)
    assert started is not None
    while True:
        metadata = json.loads((args.output / "metadata.json").read_text())
        source_ok = all(hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest() == digest
                        for name, digest in metadata["source_hashes"].items())
        alive = birth(args.pid) == started
        state = {"utc": datetime.now(timezone.utc).isoformat(), "pipeline_pid": args.pid,
                 "pipeline_birth": started, "pipeline_alive": alive, "supervisor_pid": os.getpid(),
                 "status": metadata["status"], "completed": metadata["completed"],
                 "failures": metadata["failures"], "frozen_sources_match": source_ok,
                 "pipeline_failure_present": (args.output / "pipeline_failure.json").exists(),
                 "automatic_restart": False, "scientific_processes_killed": False}
        path = args.output / "operations/supervision.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(path)
        if not alive:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
