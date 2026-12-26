"""Check additional local model launchers through their server handoff."""

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import local, paths
from server import server

ROOT = Path(__file__).resolve().parents[3]
LAUNCHERS = {
    "swift15flashnextiq3xxssplash.sh": (
        "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        True,
    ),
    "axion35bq4kmsplash.sh": ("Axion-1.0-35B.Q4_K_M.gguf", False),
    "axionminiplus35bsplash.sh": ("Axion-1.0-35B.APEX-I-MiniPlus-V2.1.gguf", False),
    "qwen38flashnextudq2_0splash.sh": (
        "Qwen3.8-Flash-Next-UD-Q2_0-00001-of-00003.gguf",
        True,
    ),
    "qwen38flashnextudq2kxlsplash.sh": (
        "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf",
        True,
    ),
    "swift15flashnextabliteratediq3xxssplash.sh": (
        "Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
        True,
    ),
    "turbobrilliance50xiq3ssplash.sh": (
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        True,
    ),
}
IQ1_LAUNCHERS = {
    "qwen38flashnextudiq1msplash.sh": ("UD-IQ1_M", 8030, "25G"),
    "qwen38flashnextudiq1mautosplash.sh": ("UD-IQ1_M", 8038, "auto"),
    "qwen38flashnextudiq1ssplash.sh": ("UD-IQ1_S", 8039, "25G"),
    "qwen38flashnextudiq1sautosplash.sh": ("UD-IQ1_S", 8040, "auto"),
}


class Started(Exception):
    pass


class AdditionalLocalLaunchersTest(unittest.TestCase):
    def _exec_iq1(self, source, shared, args):
        root = Path(args[1])
        with (
            mock.patch.object(sys, "argv", args),
            mock.patch.object(paths, "BINARY", paths.BINARY),
            mock.patch("socket.socket"),
            mock.patch.object(os, "chdir"),
            mock.patch.object(
                local, "prepare_local_model", return_value=root / "installed"
            ) as prepare,
            mock.patch.object(os, "execv", side_effect=Started) as execute,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                exec(compile(source, str(shared), "exec"), {})
            except Started:
                pass
            except SystemExit as error:
                return None, error.code
        if execute.call_args is None:
            return None, "no-execv"
        command = execute.call_args.args[1]
        parsed = server.parse_args(command[4:])
        return (prepare, parsed), None

    def test_flash_next_iq1_launcher_profiles(self):
        shared = ROOT / "install/flash_next_local_launcher.sh"
        source = shared.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        for filename, (quantization, port, memory) in IQ1_LAUNCHERS.items():
            with self.subTest(launcher=filename), tempfile.TemporaryDirectory() as tmp:
                script = (ROOT / filename).read_text().splitlines()
                self.assertIn(f"quantization={quantization}", script)
                self.assertIn(f"port={port}", script)
                self.assertIn(f"max_memory={memory}", script)
                self.assertIn('. "$repo/install/flash_next_local_launcher.sh"', script)
                root = Path(tmp)
                target = root / f"Qwen3.8-Flash-Next-{quantization}-00001-of-00003.gguf"
                model_id = f"unsloth/Qwen3.8-Flash-Next-GGUF:{quantization}"
                binary = root / "splash"
                binary.touch()
                draft = root / "draft"
                draft.mkdir()
                (draft / "config.json").touch()
                (draft / "model.safetensors").touch()
                draft_gguf = root / "draft.gguf"
                (draft / "conversion.json").write_text(
                    json.dumps({"source_gguf": str(draft_gguf)})
                )
                args = [
                    filename,
                    str(root),
                    str(target),
                    str(draft),
                    str(draft_gguf),
                    model_id,
                    "127.0.0.1",
                    str(port),
                    memory,
                    str(binary),
                    filename,
                ]
                outcome, failure = self._exec_iq1(source, shared, args)
                self.assertIsNone(failure, filename)
                prepare, parsed = outcome
                self.assertEqual(prepare.call_args.args, (target,))
                self.assertEqual(prepare.call_args.kwargs["draft"], draft)
                self.assertEqual(parsed.model, model_id)
                self.assertEqual(parsed.port, port)
                self.assertEqual(
                    parsed.max_memory, None if memory == "auto" else 25 * 2**30
                )
                self.assertEqual(parsed.kv_format, "int8")
                self.assertEqual(parsed.state_format, "bf16")
                self.assertIsNone(parsed.activations)
                for option in (
                    "max_context",
                    "max_cache_disk",
                    "expert_memory",
                    "ple_memory",
                    "sparse_kv_memory",
                ):
                    self.assertIsNone(getattr(parsed, option), option)

                bf16_outcome, failure = self._exec_iq1(
                    source, shared, [*args, "--kv-format", "bf16"]
                )
                self.assertIsNone(failure)
                self.assertEqual(bf16_outcome[1].kv_format, "bf16")
                _, exit_code = self._exec_iq1(
                    source, shared, [*args, "--kv-format", "q4h"]
                )
                self.assertEqual(exit_code, 2)

    def test_launchers_prepare_the_selected_model_and_handoff_defaults(self):
        for filename, (target, flash) in LAUNCHERS.items():
            with self.subTest(launcher=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model_dir = root / "model"
                model_dir.mkdir()
                binary = root / "build/splash"
                binary.parent.mkdir()
                binary.touch()
                draft = (
                    root / "flash draft"
                    if flash
                    else root / "install/models-local/drafts/tiel-dflash2/source"
                )
                draft.mkdir(parents=True)
                (draft / "model.safetensors").touch()
                draft_gguf = root / "draft.gguf"
                (draft / "config.json").write_text("{}")
                if flash:
                    (draft / "conversion.json").write_text(
                        json.dumps({"source_gguf": str(draft_gguf)})
                    )
                script = ROOT / filename
                text = script.read_text()
                self.assertIn('"$queue_size" "int8" "$binary"', text)
                defaults = {}
                for line in text.splitlines():
                    if line.startswith(
                        (
                            "max_context=",
                            "max_memory=",
                            "max_cache_disk=",
                            "queue_size=",
                            "binary=",
                        )
                    ):
                        key, value = line.split("=", 1)
                        defaults[key] = value.strip('"')
                source = text.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
                args = [str(root), str(model_dir)]
                if flash:
                    args += [str(draft), str(draft_gguf)]
                args += [
                    "local/model",
                    "127.0.0.1",
                    "18088",
                    defaults["max_context"],
                    defaults["max_memory"],
                    defaults["max_cache_disk"],
                    defaults["queue_size"],
                    "int8",
                    defaults["binary"].replace("$repo", str(root)),
                ]
                with (
                    mock.patch.object(sys, "argv", [filename, *args]),
                    mock.patch.object(paths, "BINARY", paths.BINARY),
                    mock.patch("socket.socket"),
                    mock.patch.object(os, "chdir"),
                    mock.patch.object(
                        local, "prepare_local_model", return_value=root / "installed"
                    ) as prepare,
                    mock.patch.object(os, "execv", side_effect=Started) as execute,
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(Started),
                ):
                    exec(compile(ast.parse(source), str(script), "exec"), {})
                self.assertEqual(prepare.call_args.args[0], model_dir / target)
                self.assertEqual(prepare.call_args.kwargs["draft"], draft)
                parsed = server.parse_args(execute.call_args.args[1][4:])
                self.assertEqual(parsed.kv_format, "int8")
                self.assertEqual(Path(parsed.binary), binary)
                self.assertEqual(parsed.queue_size, 4 if flash else 1)
                self.assertEqual(parsed.decode_share, 0.25)
                self.assertEqual(parsed.max_cache_disk, 50 * 1024**3)
                if flash:
                    self.assertEqual(parsed.max_memory, 30 * 1024**3)
                    self.assertIsNone(parsed.expert_memory)
                    self.assertIsNone(parsed.ple_memory)
                else:
                    self.assertEqual(
                        parsed.max_memory,
                        (30 if filename == "flintudq4kxlsplash.sh" else 25) * 1024**3,
                    )
                    self.assertEqual(parsed.expert_memory, "off")


if __name__ == "__main__":
    unittest.main()
