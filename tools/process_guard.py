#!/usr/bin/env python3
"""Supervise a child process with host-memory thresholds and optional timeout.

The live node selects memory-only supervision with no timeout. Only this
supervisor's child process group is stopped when a limit or signal is received.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path


MEMORY_FLOOR_KIB = 1572864


def read_memory(path=Path("/proc/meminfo")):
    values = {}
    for line in path.read_text().splitlines():
        key = line.split(":", 1)[0]
        if key in ("MemAvailable", "SwapTotal", "SwapFree"):
            values[key] = int(line.split()[1])
    if "MemAvailable" not in values:
        raise ValueError("MemAvailable is required")
    return values


def production_pids(proc=Path("/proc")):
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            raise RuntimeError(f"Cannot verify process identity: {entry.name}")
        if (
            argv
            and Path(os.fsdecode(argv[0])).name == "perception"
            and any(arg.startswith(b"--cfg_file_path") for arg in argv[1:])
        ):
            found.append(int(entry.name))
    return found


def resource_reason(memory, pids, floor_kib):
    if pids:
        return f"Production perception is running: {pids}"
    if memory["MemAvailable"] < floor_kib:
        return f"MemAvailable {memory['MemAvailable']}KiB below floor {floor_kib}KiB"
    return None


def stop_owned(child, grace=5.0):
    # Only the process group created by this Popen belongs to this supervisor.
    if child.poll() is not None:
        return child.returncode
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        return child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return child.wait()


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--output", type=Path, required=True, help="new guard JSONL log")
    argument_parser.add_argument("--floor-kib", type=int, default=MEMORY_FLOOR_KIB)
    argument_parser.add_argument("--start-min-kib", type=int, default=3670016)
    argument_parser.add_argument(
        "--approved-low-headroom",
        action="store_true",
        default=True,
        help="Compatibility flag: user-approved 4GiB start is now the "
        "default; retain 1.5GiB runtime floor",
    )
    argument_parser.add_argument(
        "--memory-only",
        action="store_true",
        help="Monitor memory without the experimental production-process exclusion",
    )
    argument_parser.add_argument("--interval", type=float, default=0.25)
    argument_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=1200.0,
        help="Phase time limit; 0 disables the time limit",
    )
    argument_parser.add_argument("command", nargs=argparse.REMAINDER)
    args = argument_parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.floor_kib < MEMORY_FLOOR_KIB:
        argument_parser.error("Do not lower the 1.5GiB host memory floor")
    minimum_start = 3670016
    if args.start_min_kib < minimum_start:
        argument_parser.error("Start minimum below user-approved headroom")

    if args.start_min_kib < args.floor_kib:
        argument_parser.error("Start minimum must be at least the floor")
    if not 0.1 <= args.interval <= 1.0:
        argument_parser.error("Guard sampling interval must be 0.1..1s")
    if not math.isfinite(args.timeout_seconds) or not 0 <= args.timeout_seconds <= 5400:
        argument_parser.error("Timeout must be 0..5400s; 0 disables the time limit")
    if not command:
        argument_parser.error("A command is required after --")
    if args.output.exists():
        raise FileExistsError("Never overwrite guard logs")
    checked_pids = (lambda: []) if args.memory_only else production_pids
    child = None
    failure = None
    interrupted = None
    started = time.monotonic()

    def interrupted_handler(sig, frame):
        nonlocal interrupted
        interrupted = sig

    old_handlers = {
        sig: signal.signal(sig, interrupted_handler) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        with args.output.open("x") as log:

            def record(event, **fields):
                line = json.dumps(
                    dict(event=event, elapsed_seconds=time.monotonic() - started, **fields)
                )
                log.write(line + "\n")
                log.flush()
                if event != "GUARD_SAMPLE":
                    print(line, flush=True)

            memory = read_memory()
            pids = checked_pids()
            failure = resource_reason(memory, pids, args.start_min_kib)
            record(
                "GUARD_PREFLIGHT",
                memory=memory,
                production_pids=pids,
                supervisor_pid=os.getpid(),
                scope=None,
                floor_kib=args.floor_kib,
                start_min_kib=args.start_min_kib,
                approved_low_headroom=args.approved_low_headroom,
                timeout_seconds=args.timeout_seconds,
                memory_only=args.memory_only,
                command=command,
                reason=failure,
                caveat="Reactive host-memory guard, not a guarantee against OOM or a "
                "peak-memory measurement",
            )
            if failure or interrupted is not None:
                return 2
            environment = dict(
                os.environ,
                FFS_PROCESS_GUARD_LOG=str(args.output.resolve()),
                FFS_PROCESS_GUARD_PID=str(os.getpid()),
            )
            child = subprocess.Popen(command, start_new_session=True, env=environment)
            record("OWNED_PROCESS_STARTED", pid=child.pid)
            minimum = memory["MemAvailable"]
            while True:
                if interrupted is not None:
                    failure = f"Interrupted by signal {interrupted}"
                    break
                code = child.poll()
                if code is not None:
                    break
                try:
                    memory = read_memory()
                    pids = checked_pids()
                    minimum = min(minimum, memory["MemAvailable"])
                    failure = resource_reason(memory, pids, args.floor_kib)
                    if (
                        args.timeout_seconds > 0
                        and time.monotonic() - started > args.timeout_seconds
                    ):
                        failure = "Process runtime limit exceeded"
                    record("GUARD_SAMPLE", memory=memory, production_pids=pids)
                except Exception as exc:
                    failure = f"Guard check failed: {type(exc).__name__}: {exc}"
                if failure:
                    break
                time.sleep(args.interval)
            if failure:
                record("OWNED_PROCESS_ABORT", pid=child.pid, reason=failure)
                code = stop_owned(child)
            else:
                code = child.wait()
            final_memory = read_memory()
            minimum = min(minimum, final_memory["MemAvailable"])
            if failure is None:
                failure = resource_reason(final_memory, checked_pids(), args.floor_kib)
            record(
                "OWNED_PROCESS_EXIT",
                pid=child.pid,
                returncode=code,
                reason=failure,
                minimum_sampled_available_kib=minimum,
                final_memory=final_memory,
            )
            # A user stopping the unlimited live node is a normal ROS shutdown.
            # Finite validation/build cancellations remain failures.
            if (
                interrupted is not None
                and args.memory_only
                and args.timeout_seconds == 0
                and code == 0
            ):
                return 0
            return 2 if failure else (0 if code == 0 else 1)
    finally:
        if child is not None and child.poll() is None:
            stop_owned(child)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
