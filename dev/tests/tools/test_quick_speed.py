"""Exercise the quick benchmark's launcher and measurement lifecycle."""

import contextlib
import importlib.util
import io
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "bench-splash-speed.py"
FAKE_SERVER = r"""
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer

completed = False
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def send_json(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.send_json({"ready": True, "instance": {"pid": os.getpid(), "model": "fake"},
                        "requests": {"submitted": int(completed)},
                        "metrics": {"prefill_input_tokens": 512 if completed else 0,
                                    "prefill_wall_ms": 200 if completed else 0,
                                    "decode_output_tokens": 20 if completed else 0,
                                    "decode_wall_ms": 400 if completed else 0}})
    def do_POST(self):
        global completed
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            self.send_json({"prompt": body["messages"][0]["content"]})
        elif self.path == "/tokenize":
            self.send_json({"tokens": [0] * ((len(body["content"]) + WIDTH - 1) // WIDTH)})
        else:
            natural = not body.get("ignore_eos", False)
            if natural:
                assert "ignore_eos" not in body
                assert body.get("max_completion_tokens", 8192) == 8192
            else:
                assert body["ignore_eos"] and body["max_completion_tokens"] == 20
            count = (len(body["messages"][0]["content"]) + WIDTH - 1) // WIDTH
            assert count == 512
            if body["messages"][0]["content"].startswith("测"):
                assert body["messages"][0]["content"] == "测" * 512
            completed = True
            self.send_json({"usage": {"prompt_tokens": count, "completion_tokens": 20,
                                      "total_tokens": count + 20,
                                      "completion_tokens_details": {"reasoning_tokens": 8}},
                            "metrics": {"cache": {"matched_tokens": 0}},
                            "choices": [{"finish_reason": "stop" if natural else "length",
                                         "message": {"content": "测试输出", "reasoning_content": "推理"}}]})
HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class QuickSpeedTest(unittest.TestCase):
    def launcher(self, directory, name, port, width=1):
        server = directory / (name + ".py")
        server.write_text(f"PORT = {port}\nWIDTH = {width}\n" + FAKE_SERVER)
        launcher = directory / (name + ".sh")
        launcher.write_text(
            f'#!/bin/sh\nport={port}\nexec "{sys.executable}" "{server}"\n'
        )
        return launcher

    def test_runs_selected_launchers_sequentially_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            port = free_port()
            first = self.launcher(directory, "first", port)
            self.launcher(directory, "second", port, width=2)
            wrapper = directory / "wrapper.sh"
            wrapper.write_text(
                '#!/bin/sh\nrepo=$(dirname "$0")\nexec sh "$repo/second.sh"\n'
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--prompt-tokens",
                    "512",
                    "--decode-tokens",
                    "20",
                    str(first),
                    str(wrapper),
                ],
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("Prefill: 2560.0 token/s"), 2)
            self.assertEqual(result.stdout.count("Decode:  50.0 token/s"), 2)
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("0.0.0.0", port))

    def test_input_file_is_used_whole_and_response_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            launcher = self.launcher(directory, "file", free_port())
            input_path = directory / "input.txt"
            input_path.write_text("测" * 512, encoding="utf-8")
            report_path = directory / "report.txt"
            command = [
                sys.executable,
                str(SCRIPT),
                "--input-file",
                str(input_path),
                "--output-file",
                str(report_path),
                "--decode-tokens",
                "20",
                str(launcher),
            ]
            result = subprocess.run(command, text=True, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = report_path.read_text(encoding="utf-8")
            self.assertIn('"prompt_tokens": 512', saved)
            self.assertIn('"content": "测试输出"', saved)
            self.assertEqual(input_path.read_text(encoding="utf-8"), "测" * 512)
            duplicate = subprocess.run(
                command, text=True, capture_output=True, timeout=10
            )
            self.assertNotEqual(duplicate.returncode, 0)
            self.assertEqual(report_path.read_text(encoding="utf-8"), saved)

    def test_natural_stop_omits_limit_and_reports_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            launcher = self.launcher(directory, "natural", free_port())
            input_path = directory / "input.txt"
            input_path.write_text("测" * 512, encoding="utf-8")
            report = directory / "report.txt"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--input-file",
                    str(input_path),
                    "--output-file",
                    str(report),
                    "--natural-stop",
                    str(launcher),
                ],
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = report.read_text(encoding="utf-8").split("=" * 60)[1]
            row = json.loads(saved)
            self.assertEqual(
                (
                    row["output_tokens"],
                    row["reasoning_tokens"],
                    row["non_reasoning_tokens"],
                    row["total_tokens"],
                ),
                (20, 8, 12, 532),
            )
            self.assertIsNone(row["requested_output_tokens"])
            self.assertEqual(row["finish_reason"], "stop")
            self.assertEqual(row["message"]["reasoning_content"], "推理")

    def test_natural_stop_respects_output_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            launcher = self.launcher(directory, "natural_capped", free_port())
            source = directory / "input.txt"
            source.write_text("测" * 512, encoding="utf-8")
            report = directory / "report.txt"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--input-file",
                    str(source),
                    "--output-file",
                    str(report),
                    "--natural-stop",
                    "--decode-tokens",
                    "8192",
                    str(launcher),
                ],
                text=True,
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(report.read_text(encoding="utf-8").split("=" * 60)[1])
            self.assertEqual(row["requested_output_tokens"], 8192)
            self.assertEqual(row["finish_reason"], "stop")

    def test_diagnostics_use_request_deltas(self):
        spec = importlib.util.spec_from_file_location("quick_speed", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        before = {
            "metrics": {"drafted_tokens": 100, "accepted_draft_tokens": 50},
            "streamed_experts": {
                "decode": {"routed": 100, "read": 30, "read_wait_ms": 2000}
            },
            "streamed_table": {
                "decode": {"unique_rows": 100, "hit_rows": 50, "read_wait_ms": 100}
            },
        }
        after = {
            "metrics": {"drafted_tokens": 120, "accepted_draft_tokens": 65},
            "streamed_experts": {
                "decode": {"routed": 200, "read": 40, "read_wait_ms": 3500}
            },
            "streamed_table": {
                "decode": {"unique_rows": 200, "hit_rows": 110, "read_wait_ms": 600}
            },
            "memory_plan": {
                "budget": {
                    "configured_memory_limit_bytes": 30 * 2**30,
                    "expert_ple_pool": {"limit_bytes": 20 * 2**30},
                }
            },
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            module.print_diagnostics(before, after)
        self.assertIn("总计 30.00 GiB，专家与 PLE 共用 20.00 GiB", out.getvalue())
        self.assertIn("草稿接受: 15/20 (75.0%)", out.getvalue())
        self.assertIn("读取等待: 1.50s，命中率 90.0%", out.getvalue())
        self.assertIn("PLE读取等待: 0.50s，命中率 60.0%", out.getvalue())

    def test_diagnostics_allow_missing_expert_store_for_dense_model(self):
        spec = importlib.util.spec_from_file_location("quick_speed_dense", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        before = {"metrics": {}, "streamed_experts": None, "streamed_table": None}
        after = {
            "metrics": {},
            "streamed_experts": None,
            "streamed_table": None,
            "memory_plan": {"budget": {"expert_ple_pool": None}},
        }
        with contextlib.redirect_stdout(io.StringIO()):
            module.print_diagnostics(before, after)

    def test_refuses_an_occupied_port(self):
        with tempfile.TemporaryDirectory() as tmp, socket.socket() as listener:
            listener.bind(("0.0.0.0", 0))
            listener.listen()
            launcher = self.launcher(Path(tmp), "occupied", listener.getsockname()[1])
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(launcher)],
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("occupied.sh: 测试失败", result.stderr)


if __name__ == "__main__":
    unittest.main()
