import unittest
from types import SimpleNamespace

from dev.tests.server_fixtures import main_args
from server import startup_report


class StartupReportTests(unittest.TestCase):
    def test_official_memory_status_reports_the_store_floor_and_cap(self):
        readiness = SimpleNamespace(
            max_context_tokens=8192, max_concurrent_requests=1, vision=False
        )
        status = {
            "ready": True,
            "streamed_experts": {"chunks": 3, "floor_bytes": 700, "cap_bytes": 1200},
            "memory_governor": {
                "system_pressure": "warning",
                "growth_allowed": False,
                "host_telemetry": {"phys_footprint_bytes": 5678},
            },
        }
        text = "\n".join(startup_report.effective_lines(status, readiness))
        self.assertIn("macOS memory pressure = warning; growth_allowed=False", text)
        self.assertIn("3 live chunks; floor=700 bytes; cap=1200 bytes", text)
        self.assertIn("Process physical footprint = 5678 bytes", text)

    def test_complete_configuration_masks_secrets(self):
        args = main_args(api_key="private-secret")
        text = "\n".join(startup_report.configuration_lines(args))
        self.assertIn("--api-key = on (redacted)", text)
        self.assertNotIn("private-secret", text)
        self.assertIn("--ane-ffn-share = auto", text)
        self.assertIn("--binary = splash", text)
        self.assertIn("--max-memory = auto", text)
        self.assertIn("--expert-memory = auto", text)
        self.assertIn("--ple-memory = auto", text)
        self.assertIn("--sparse-kv-memory = auto", text)
        self.assertIn("--decode-share = default (0.5)", text)
        self.assertIn("--request-timeout = off", text)
        self.assertIn("--allow-idle-sleep = off", text)
        # New shared options must also appear without a separate reporting list.
        from server.serve_options import SERVE_OPTIONS

        for option in SERVE_OPTIONS:
            self.assertEqual(text.count(option.flag + " = "), 1)

    def test_actual_status_distinguishes_backoff_and_invalid_reference(self):
        status = {
            "ready": True,
            "ane_ffn": {
                "state": "stopped",
                "share": 0.4118,
                "minimum_rows": 512,
                "reason": "evaluation timed out",
                "recovery": {
                    "enabled": True,
                    "phase": "unavailable",
                    "reason": "no reference",
                },
                "power_reference": {
                    "valid": False,
                    "reason": "background power too high",
                },
            },
            "startup_features": {
                "drafter": "dflash2",
                "draft_layers": 5,
                "draft_block_size": 8,
                "draft_tokens": 7,
                "prefill_token_budget": 2048,
            },
        }
        readiness = SimpleNamespace(
            max_context_tokens=262144, max_concurrent_requests=4, vision=False
        )
        text = "\n".join(startup_report.effective_lines(status, readiness))
        self.assertIn("ANE = fallback", text)
        self.assertIn("evaluation timed out", text)
        self.assertIn("ANE power reference = unavailable", text)
        self.assertIn("background power too high", text)
        self.assertIn("ANE recovery = unavailable", text)
        self.assertIn("Drafter = on; kind=dflash2; layers=5; block=8; tokens=7", text)
        self.assertNotIn("Prompt lookup", text)
        self.assertNotIn("Fast top-k", text)

    def test_missing_or_stale_status_is_not_reported_as_enabled(self):
        readiness = SimpleNamespace(
            max_context_tokens=8192, max_concurrent_requests=1, vision=True
        )
        for status in (None, {}, {"ready": True, "transport": {"status_stale": True}}):
            with self.subTest(status=status):
                text = "\n".join(startup_report.effective_lines(status, readiness))
                self.assertIn("ANE = unknown", text)
                self.assertIn("Drafter = unknown", text)
                self.assertIn("FFN FP16 cache = unknown bytes", text)
                self.assertIn("Context = 8192", text)
                self.assertIn("Vision = on", text)

    def test_startup_report_includes_ffn_cache_size(self):
        readiness = SimpleNamespace(
            max_context_tokens=8192, max_concurrent_requests=1, vision=False
        )
        status = {"ready": True, "startup_features": {"ffn_cache_bytes": 4529848320}}
        text = "\n".join(startup_report.effective_lines(status, readiness))
        self.assertIn("FFN FP16 cache = 4529848320 bytes", text)

    def test_log_values_cannot_inject_additional_lines(self):
        text = "\n".join(
            startup_report.configuration_lines(
                main_args(served_model_name=["line\nforged\r"])
            )
        )
        self.assertIn("line\\nforged\\r", text)
        self.assertNotIn("line\nforged", text)

    def test_startup_error_identifies_stage_and_redacts_key(self):
        line = startup_report.failure_line(
            "weights, ANE, warmup",
            ValueError("bad private-key\nrank"),
            main_args(api_key="private-key"),
        )
        self.assertIn("Startup state = error; stage=weights, ANE, warmup", line)
        self.assertIn("later stages unconfirmed", line)
        self.assertNotIn("private-key", line)
        self.assertNotIn("\n", line)

    def test_absolute_power_recovery_does_not_require_valid_relative_reference(self):
        status = {
            "ready": True,
            "ane_ffn": {
                "state": "split",
                "power_reference": {"valid": False},
                "recovery": {"enabled": True, "phase": "running"},
            },
        }
        ready = SimpleNamespace(
            max_context_tokens=8192, max_concurrent_requests=1, vision=False
        )
        absolute = "\n".join(startup_report.effective_lines(status, ready, main_args()))
        relative = "\n".join(
            startup_report.effective_lines(
                status, ready, main_args(ane_recovery_max_power_percent=20)
            )
        )
        self.assertIn("ANE recovery = on", absolute)
        self.assertIn("ANE recovery = unavailable", relative)
