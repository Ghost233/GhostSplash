"""Process isolation and evidence for local inference benchmarks."""

from __future__ import annotations

import fcntl
import json
import os
import plistlib
import re
import signal
import subprocess
import tempfile
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

from dev.benchmarks import qwen4b_matrix as matrix

# Keep the existing lock path shared by tools in other worktrees.
DEVICE_LOCK = Path(tempfile.gettempdir()) / "splash-qwen4b-ffn-device.lock"
CATEGORIES = (
    "target_source_weights_bytes",
    "ffn_fp16_cache_bytes",
    "draft_weights_bytes",
    "vision_weights_bytes",
    "state_bytes",
    "prefill_workspace_bytes",
    "decode_workspace_bytes",
    "kv_bytes",
    "state_staging_bytes",
    "ane_bytes",
    "unclassified_bytes",
)


def write(path, document):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def device_lock():
    # Keep the inode: unlinking a held lock would allow a second owner.
    with DEVICE_LOCK.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise matrix.MatrixError(
                "experiment device lock is held by another profile/worktree"
            ) from error
        yield


def environment(
    exclude=(), *, allow_inference_pid=None, allow_concurrent_inference=False
):
    """Benchmarks are busy while alive; services also check request activity."""
    records = []
    gpu = None
    accelerator = plistlib.loads(
        subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-a"])
    )
    for device in accelerator:
        utilization = device.get("PerformanceStatistics", {}).get(
            "Device Utilization %"
        )
        if type(utilization) in (int, float):
            gpu = max(gpu or 0, utilization)
    output = subprocess.check_output(["ps", "-Ao", "pid=,pcpu=,comm="], text=True)
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, cpu, command = int(parts[0]), float(parts[1]), parts[2]
        if pid == os.getpid() or pid in exclude:
            continue
        name = Path(command).name
        inference = "llama-server" in name
        native = name in {
            "splash",
            "backend-benchmark",
            "model-runtime-oracle",
            "qwen4b-matrix-native",
            "gguf-projection-benchmark",
            "gguf-moe-benchmark",
            "decode-profile",
            "attention-sweep",
            "qwen4b-operator-candidates",
            "drafter-fc-precision-benchmark",
        }
        if not inference and not native:
            continue
        processing = None
        if inference:
            args = subprocess.run(
                ["ps", "-p", str(pid), "-o", "args="],
                capture_output=True,
                text=True,
                check=False,
            ).stdout
            port = re.search(r"--port\s+(\d+)", args)
            if port:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port[1]}/slots", timeout=0.5
                    ) as response:
                        slots = json.load(response)
                    if isinstance(slots, list):
                        processing = any(
                            isinstance(s, dict) and s.get("is_processing") is True
                            for s in slots
                        )
                except (OSError, ValueError, TypeError):
                    pass
        records.append(
            {
                "pid": pid,
                "cpu_percent": cpu,
                "processing": processing,
                "authorized_concurrent_inference": inference
                and (allow_concurrent_inference or pid == allow_inference_pid),
                "busy": (native and name != "splash") or processing is True or cpu >= 5,
            }
        )
    return {
        "gpu_utilization_percent": gpu,
        "servers": records,
        "busy_pids": [
            r["pid"]
            for r in records
            if r["busy"] and not r["authorized_concurrent_inference"]
        ],
    }


def require_idle(
    *,
    ignore_gpu_utilization=False,
    allow_inference_pid=None,
    allow_concurrent_inference=False,
):
    samples = []
    for i in range(2):
        snapshot = (
            environment()
            if allow_inference_pid is None and not allow_concurrent_inference
            else environment(
                allow_inference_pid=allow_inference_pid,
                allow_concurrent_inference=allow_concurrent_inference,
            )
        )
        matrix.require(
            not snapshot["busy_pids"],
            f"external inference active: {snapshot['busy_pids']}",
        )
        matrix.require(
            ignore_gpu_utilization
            or (
                snapshot["gpu_utilization_percent"] is not None
                and snapshot["gpu_utilization_percent"] <= 50
            ),
            "GPU not idle enough for an isolated experiment",
        )
        samples.append(snapshot)
        if i == 0:
            time.sleep(2)
    return samples


def checked_process(
    command,
    input_text,
    stdout,
    stderr,
    timeout_seconds=1800,
    poll_seconds=2,
    correctness=False,
    allow_inference_pid=None,
    allow_concurrent_inference=False,
):
    before, observed, authorized_observed, process = [], [], [], None
    status, error, started = "failed", None, time.monotonic()
    previous_term = signal.getsignal(signal.SIGTERM)

    def terminated(signum, frame):
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, terminated)
    try:
        with device_lock():
            matrix.require(
                correctness
                or (allow_inference_pid is None and not allow_concurrent_inference),
                "parallel inference is correctness-only",
            )
            before = require_idle(
                ignore_gpu_utilization=correctness,
                allow_inference_pid=allow_inference_pid,
                allow_concurrent_inference=allow_concurrent_inference,
            )
            with stdout.open("x") as out, stderr.open("x") as err:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE
                    if input_text is not None
                    else subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    text=True,
                    start_new_session=True,
                )
                write(
                    stdout.parent / "process.json",
                    {
                        "pid": process.pid,
                        "process_group": process.pid,
                        "command": command,
                    },
                )
                if input_text is not None:
                    process.stdin.write(input_text)
                    process.stdin.close()
                while process.poll() is None:
                    snapshot = (
                        environment((process.pid,))
                        if allow_inference_pid is None
                        and not allow_concurrent_inference
                        else environment(
                            (process.pid,),
                            allow_inference_pid=allow_inference_pid,
                            allow_concurrent_inference=allow_concurrent_inference,
                        )
                    )
                    if any(
                        r.get("authorized_concurrent_inference") and r["busy"]
                        for r in snapshot.get("servers", [])
                    ):
                        authorized_observed.append(snapshot)
                    if snapshot["busy_pids"]:
                        observed.append(snapshot)
                    if time.monotonic() - started > timeout_seconds:
                        status = "timed_out"
                        raise TimeoutError("experiment process timeout")
                    time.sleep(poll_seconds)
                status = (
                    "complete"
                    if process.returncode == 0 and not observed
                    else "invalid"
                )
    except (Exception, KeyboardInterrupt) as failure:
        error = str(failure) or type(failure).__name__
        if isinstance(failure, KeyboardInterrupt):
            status = "cancelled"
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    finally:
        signal.signal(signal.SIGTERM, previous_term)
    return {
        "command": command,
        "status": status,
        "error": error,
        "exit_code": process.returncode if process is not None else None,
        "environment_before": before,
        "external_workload_observed": observed,
        "authorized_inference_pid": allow_inference_pid,
        "authorized_all_inference_services": allow_concurrent_inference,
        "authorized_concurrent_inference_observed": authorized_observed,
        "process_wall_seconds": time.monotonic() - started,
        "performance_usable": status == "complete" and not correctness,
    }
