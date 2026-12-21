"""Offline checks for local benchmark isolation."""

import json
import os
import plistlib
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dev.benchmarks import isolation
from dev.benchmarks.qwen4b_matrix import MatrixError


class BenchmarkIsolationTest(unittest.TestCase):
    def test_busy_service_prevents_inference(self):
        with patch.object(isolation, "environment", return_value={"busy_pids": [99]}):
            with self.assertRaisesRegex(MatrixError, "external inference"):
                isolation.require_idle()

    def test_low_cpu_benchmark_is_busy_but_owned_child_is_excluded(self):
        gpu = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 10}}])
        processes = "99101 0.1 /tmp/qwen4b-matrix-native\n"
        with patch.object(
            isolation.subprocess, "check_output", side_effect=[gpu, processes]
        ):
            snapshot = isolation.environment()
        self.assertEqual(snapshot["busy_pids"], [99101])
        with patch.object(
            isolation.subprocess, "check_output", side_effect=[gpu, processes]
        ):
            self.assertEqual(isolation.environment((99101,))["busy_pids"], [])

    def test_idle_llama_service_remains_allowed(self):
        import io

        gpu = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 10}}])
        with (
            patch.object(
                isolation.subprocess,
                "check_output",
                side_effect=[gpu, "99102 0.1 /tmp/llama-server\n"],
            ),
            patch.object(isolation.subprocess, "run") as ps,
            patch.object(
                isolation.urllib.request,
                "urlopen",
                return_value=io.BytesIO(b'[{"is_processing": false}]'),
            ),
        ):
            ps.return_value.stdout = "llama-server --port 9000"
            snapshot = isolation.environment()
        self.assertEqual(snapshot["busy_pids"], [])
        self.assertIs(snapshot["servers"][0]["processing"], False)

    def test_correctness_allows_display_load_but_performance_still_rejects_it(self):
        with (
            patch.object(
                isolation,
                "environment",
                return_value={"busy_pids": [], "gpu_utilization_percent": 97},
            ),
            patch.object(isolation.time, "sleep"),
        ):
            self.assertEqual(
                len(isolation.require_idle(ignore_gpu_utilization=True)), 2
            )
            with self.assertRaisesRegex(MatrixError, "GPU not idle"):
                isolation.require_idle()

    def test_correctness_display_permission_still_blocks_external_benchmark(self):
        with patch.object(
            isolation,
            "environment",
            return_value={"busy_pids": [43], "gpu_utilization_percent": 97},
        ):
            with self.assertRaisesRegex(MatrixError, "external inference active"):
                isolation.require_idle(ignore_gpu_utilization=True)

    def test_only_authorized_llama_pid_can_run_alongside_correctness(self):
        gpu = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 97}}])
        with (
            patch.object(
                isolation.subprocess,
                "check_output",
                side_effect=[
                    gpu,
                    "12794 32 /tmp/llama-server\n43 0.1 /tmp/backend-benchmark\n",
                ],
            ),
            patch.object(isolation.subprocess, "run") as ps,
        ):
            ps.return_value.stdout = "llama-server"
            snapshot = isolation.environment(allow_inference_pid=12794)
        self.assertEqual(snapshot["busy_pids"], [43])
        self.assertTrue(snapshot["servers"][0]["busy"])
        self.assertTrue(snapshot["servers"][0]["authorized_concurrent_inference"])
        with patch.object(
            isolation.subprocess,
            "check_output",
            side_effect=[gpu, "12794 0.1 /tmp/backend-benchmark\n"],
        ):
            self.assertEqual(
                isolation.environment(allow_inference_pid=12794)["busy_pids"], [12794]
            )

    def test_authorized_inference_services_survive_pid_changes(self):
        gpu = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": 97}}])
        with (
            patch.object(
                isolation.subprocess,
                "check_output",
                side_effect=[
                    gpu,
                    "101 32 /tmp/llama-server\n102 12 /tmp/llama-server\n43 0.1 /tmp/backend-benchmark\n",
                ],
            ),
            patch.object(isolation.subprocess, "run") as ps,
        ):
            ps.return_value.stdout = "llama-server"
            snapshot = isolation.environment(allow_concurrent_inference=True)
        self.assertEqual(snapshot["busy_pids"], [43])
        self.assertTrue(
            all(r["authorized_concurrent_inference"] for r in snapshot["servers"][:2])
        )
        self.assertFalse(snapshot["servers"][2]["authorized_concurrent_inference"])

    def test_high_gpu_prevents_inference(self):
        with patch.object(
            isolation,
            "environment",
            return_value={"busy_pids": [], "gpu_utilization_percent": 95},
        ):
            with self.assertRaisesRegex(MatrixError, "GPU not idle"):
                isolation.require_idle()

    def test_interrupted_replace_keeps_original_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "group.json"
            isolation.write(checkpoint, {"status": "complete", "records": [1]})
            with patch.object(
                isolation.os, "replace", side_effect=InterruptedError("interrupted")
            ):
                with self.assertRaises(InterruptedError):
                    isolation.write(
                        checkpoint, {"status": "running", "records": [2, 3]}
                    )
            self.assertEqual(
                json.loads(checkpoint.read_text()),
                {"status": "complete", "records": [1]},
            )
            self.assertEqual(list(Path(directory).glob("*.tmp-*")), [])

    def test_successful_correctness_is_not_a_performance_sample(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(isolation, "require_idle", return_value=[]),
            patch.object(
                isolation, "environment", return_value={"busy_pids": [], "servers": []}
            ),
        ):
            root = Path(directory)
            result = isolation.checked_process(
                [sys.executable, "-c", "print(1)"],
                None,
                root / "stdout",
                root / "stderr",
                poll_seconds=0.01,
                correctness=True,
                allow_concurrent_inference=True,
            )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["performance_usable"])
        self.assertTrue(result["authorized_all_inference_services"])

    def test_device_lock_blocks_launch_and_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(isolation, "DEVICE_LOCK", root / "device.lock"):
                with isolation.device_lock():
                    with patch.object(isolation.subprocess, "Popen") as launch:
                        evidence = isolation.checked_process(
                            ["never-start"], None, root / "stdout", root / "stderr"
                        )
                    launch.assert_not_called()
                    self.assertEqual(evidence["status"], "failed")
                    self.assertIn("device lock", evidence["error"])
                    self.assertIsNone(evidence["exit_code"])
                with self.assertRaisesRegex(ValueError, "simulated failure"):
                    with isolation.device_lock():
                        raise ValueError("simulated failure")
                with isolation.device_lock():
                    pass

    def test_sigterm_cancels_only_owned_child_and_records_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            out, err = Path(directory) / "stdout", Path(directory) / "stderr"

            def terminate(exclude=()):
                os.kill(os.getpid(), signal.SIGTERM)

            before = signal.getsignal(signal.SIGTERM)
            with (
                patch.object(isolation, "require_idle", return_value=[]),
                patch.object(isolation, "environment", side_effect=terminate),
            ):
                evidence = isolation.checked_process(
                    [sys.executable, "-c", "import time; time.sleep(10)"],
                    None,
                    out,
                    err,
                    poll_seconds=0.01,
                )
            self.assertEqual(evidence["status"], "cancelled")
            self.assertFalse(evidence["performance_usable"])
            self.assertIsNotNone(evidence["exit_code"])
            self.assertEqual(signal.getsignal(signal.SIGTERM), before)

    def test_nonzero_exit_is_an_invalid_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            out, err = Path(directory) / "stdout", Path(directory) / "stderr"
            with (
                patch.object(isolation, "require_idle", return_value=[]),
                patch.object(isolation, "environment", return_value={"busy_pids": []}),
            ):
                evidence = isolation.checked_process(
                    [sys.executable, "-c", "raise SystemExit(3)"],
                    None,
                    out,
                    err,
                    poll_seconds=0.01,
                )
            self.assertEqual(evidence["exit_code"], 3)
            self.assertEqual(evidence["status"], "invalid")
            self.assertFalse(evidence["performance_usable"])

    def test_timeout_returns_failed_evidence_and_keeps_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            out, err = Path(directory) / "stdout", Path(directory) / "stderr"
            with (
                patch.object(isolation, "require_idle", return_value=[]),
                patch.object(isolation, "environment", return_value={"busy_pids": []}),
            ):
                evidence = isolation.checked_process(
                    [
                        sys.executable,
                        "-c",
                        "import time; print('started', flush=True); time.sleep(10)",
                    ],
                    None,
                    out,
                    err,
                    timeout_seconds=0.1,
                    poll_seconds=0.01,
                )
            self.assertEqual(evidence["status"], "timed_out")
            self.assertFalse(evidence["performance_usable"])
            self.assertIsNotNone(evidence["exit_code"])
            self.assertIn("started", out.read_text())


if __name__ == "__main__":
    unittest.main()
