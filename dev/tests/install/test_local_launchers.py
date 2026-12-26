import ast
import contextlib
import io
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install import local, paths
from server import server

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = sorted(ROOT.glob("*splash.sh"))
GGUF_SCRIPTS = [script for script in SCRIPTS if "<<'PY'" in script.read_text()]
QWEN4_SCRIPTS = sorted(ROOT.glob("qwen435ba3b*splash.sh"))

OBSOLETE_LAUNCHERS = (
    "qwen3.54bsplash.sh",
    "qwen3.54bdflashsplash.sh",
    "d3litesplash.sh",
    "d3minisplash.sh",
    "h2olightning4bsplash.sh",
)

CUSTOM_ANE_AND_ENCODER_FLAGS = (
    "--ane-ffn-share",
    "--ane-ffn-minimum-rows",
    "--ane-power-recovery",
    "--ane-power-reference",
    "--ane-recovery-idle-watts",
    "--ane-recovery-max-power-percent",
    "--encoder-option-queries",
    "--encoder-submit-batch-size",
)

ORIGNAL_TEMPLATE = (
    ROOT / "docs/templates/tiel-miniplus-v2.1.original.jinja"
).read_text()
GGUF_TEMPLATE_TEXT = (
    "before\n{{- raise_exception('System message must be at the beginning.') }}\nafter"
)


class ServerStarted(Exception):
    pass


class LocalLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="splash launcher ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.target = self.root / "target"
        self.target.mkdir()
        (self.target / "model.gguf").touch()
        (self.root / "build").mkdir()
        (self.root / "build/splash").touch()
        self.installed = self.root / "installed"
        (self.installed / "tokenizer").mkdir(parents=True)
        self.template = self.target / "chat_template.jinja"
        self.template.write_text(ORIGNAL_TEMPLATE, encoding="utf-8")

    def _make_draft_files(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text("{}", encoding="utf-8")
        (directory / "model.safetensors").touch()
        (directory / "mask_embedding.safetensors").touch()
        draft_gguf = self.target / "draft.gguf"
        draft_gguf.touch(exist_ok=True)
        (directory / "conversion.json").write_text(
            json.dumps({"source_gguf": str(draft_gguf)}), encoding="utf-8"
        )
        return directory

    def heredoc_argv(self, script, kv_format=None):
        text = script.read_text()
        pre = text.split("<<'PY'\n", 1)[0].replace("\\\n", " ")
        exec_line = next(
            line.strip()
            for line in pre.splitlines()
            if line.strip().startswith("exec ") and " - " in line
        )
        tokens = shlex.split(exec_line)
        py_tokens = [
            token
            for token in tokens[tokens.index("-") + 1 :]
            if token not in ("$@", '"$@"') and not token.startswith("<<")
        ]
        source = text.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        match = re.search(
            r"^([a-zA-Z_, \t]+)[ \t]*=[ \t]*sys\.argv\[1:(\d*)\]",
            source,
            re.MULTILINE,
        )
        self.assertIsNotNone(match, script.name)
        variables = [name.strip() for name in match.group(1).split(",")]
        self.assertEqual(
            len(variables), len(py_tokens), f"exec argv mismatch in {script.name}"
        )
        draft_dir = self._make_draft_files(self.root / "draft")
        for ref in set(
            re.findall(
                r"install/models-local/drafts/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*",
                source,
            )
        ):
            self._make_draft_files(self.root / ref)

        values = {
            "repo": str(self.root),
            "model_dir": str(self.target),
            "model_id": "community/local-model",
            "draft_dir": str(draft_dir),
            "draft_gguf": str(self.target / "draft.gguf"),
            "chat_template": str(self.template),
            "template": str(self.template),
            "host": "127.0.0.1",
            "port": "18004",
            "context": "262144",
            "max_context": "262144",
            "memory": "40G",
            "max_memory": "40G",
            "cache_disk": "50G",
            "max_cache_disk": "50G",
            "queue": "4",
            "queue_size": "4",
            "binary": str(self.root / "build/splash"),
        }
        arguments = []
        for name, token in zip(variables, py_tokens):
            if name == "kv_format":
                if kv_format is not None:
                    value = kv_format
                elif not token.startswith("$"):
                    value = token
                else:
                    value = "int8"
            else:
                self.assertIn(name, values, f"unmapped {name} in {script.name}")
                value = values[name]
            arguments.append(value)
        return arguments, source

    def launch(self, script, *, kv_format=None, startup_options=()):
        arguments, source = self.heredoc_argv(script, kv_format=kv_format)
        source_line = script.read_text().split("<<'PY'\n", 1)[0].count("\n") + 1
        tree = ast.increment_lineno(ast.parse(source), source_line)
        stderr = io.StringIO()
        with (
            mock.patch.object(sys, "argv", [str(script), *arguments, *startup_options]),
            mock.patch.object(paths, "BINARY", paths.BINARY),
            mock.patch("socket.socket"),
            mock.patch.object(os, "chdir"),
            mock.patch.object(
                local, "prepare_local_model", return_value=self.installed
            ) as prepare,
            mock.patch(
                "huggingface_hub.snapshot_download",
                return_value=str(self.root / "draft"),
            ),
            mock.patch("install.gguf.Metadata") as metadata,
            mock.patch.object(os, "execv", side_effect=ServerStarted) as execute,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            metadata.return_value.require.return_value = GGUF_TEMPLATE_TEXT
            with self.assertRaises(ServerStarted):
                exec(compile(tree, str(script), "exec"), {})
            command = execute.call_args.args[1]
            parsed = server.parse_args(command[4:])
            self.assertEqual(parsed.model_root, str(self.installed))
            self.assertEqual(parsed.model, "community/local-model")
            self.assertEqual(parsed.host, "127.0.0.1")
            self.assertEqual(parsed.port, 18004)
            self.assertEqual(parsed.max_context, 262144)
            self.assertEqual(parsed.queue_size, 4)
            self.assertIn(parsed.activations, (None, "auto"))
            self.assertTrue(parsed.no_webui)
            self.assertNotIn("--tokenizer", command)
            prepare.assert_called_once()
            self.assertEqual(
                prepare.call_args.kwargs["models_dir"],
                self.root / "install/models-local",
            )
            self.assertTrue(prepare.call_args.kwargs["language_only"])
            self.assertTrue(Path(prepare.call_args.args[0]).is_relative_to(self.target))
            if script.name == "tielminiplus35ba3bsplash.sh":
                template = Path(parsed.chat_template).read_text(encoding="utf-8")
                self.assertIn("<function=", template)
                self.assertNotIn("System message must be at the beginning.", template)
            return parsed

    def test_swift_forwards_official_startup_switches_with_spaces(self):
        script = ROOT / "swift1527biq3ssplash.sh"
        binary = self.root / "alternate binary"
        binary.touch()
        parsed = self.launch(
            script,
            startup_options=(
                "--binary",
                str(binary),
                "--kv-format",
                "bf16",
            ),
        )
        self.assertEqual(parsed.binary, str(binary))
        self.assertEqual(parsed.kv_format, "bf16")

    def test_obsolete_launchers_are_removed(self):
        for name in (*OBSOLETE_LAUNCHERS, "saluki27biq2mixsplash.sh"):
            with self.subTest(launcher=name):
                self.assertFalse((ROOT / name).exists())

    def test_flash_next_uses_official_automatic_memory_planning(self):
        script = ROOT / "swift15flashnextsplash.sh"
        args = self.launch(script)
        self.assertIsNone(args.ple_memory)
        self.assertIsNone(args.expert_memory)
        self.assertTrue(args.disable_ane)
        changed = self.launch(
            script,
            startup_options=(
                "--ple-memory",
                "256M",
                "--expert-memory",
                "off",
            ),
        )
        self.assertEqual(changed.ple_memory, 256 * 1024**2)
        self.assertEqual(changed.expert_memory, "off")

    def test_launchers_reject_removed_q4_0_kv(self):
        script = ROOT / "swift15flashnextsplash.sh"
        for kind in ("q4_0", "q4_0_unrotated"):
            with self.subTest(kind=kind):
                with self.assertRaises(SystemExit) as error:
                    self.launch(script, kv_format=kind)
                self.assertEqual(error.exception.code, 2)
                with self.assertRaises(SystemExit) as flag_error:
                    self.launch(
                        script,
                        startup_options=("--kv-format", kind),
                    )
                self.assertEqual(flag_error.exception.code, 2)

    def test_launcher_kv_helper_uses_official_defaults(self):
        def run_helper(*args):
            proc = subprocess.run(
                [
                    "sh",
                    "-c",
                    '. "$0/dev/tools/launcher_kv.sh"; '
                    "launcher_allow_baseline=0; "
                    'splash_parse_launcher_options "$@" >/dev/null; '
                    'printf "%s" "$kv_format"',
                    str(ROOT),
                    *args,
                ],
                capture_output=True,
                text=True,
            )
            return proc.returncode, proc.stdout, proc.stderr

        code, out, _ = run_helper()
        self.assertEqual((code, out), (0, "int8"))
        code, out, _ = run_helper("--kv-format", "bf16")
        self.assertEqual((code, out), (0, "bf16"))
        code, _, err = run_helper("--kv-format", "q4h")
        self.assertEqual(code, 2)
        self.assertNotIn("q4h", err)
        code, out, _ = run_helper("--help")
        self.assertEqual(code, 0)
        self.assertNotIn("q4h", out)

    def test_qwen4_launchers_use_nvfp4_and_consistent_model_args(self):
        self.assertEqual(len(QWEN4_SCRIPTS), 7)
        for script in QWEN4_SCRIPTS:
            with self.subTest(script=script.name):
                text = script.read_text()
                self.assertIn("--kv-format nvfp4", text)
                self.assertNotIn("--kv-format q4h", text)
                self.assertIn('"$python" -B -m install.local', text)
                self.assertIn('-- "$target"', text)
                self.assertRegex(text, r'server\.server "\$model_dir"')
                self.assertIn('--model "$model_id"', text)
                assignments = dict(
                    line.split("=", 1)
                    for line in text.splitlines()
                    if line.startswith(("model_id=", "target="))
                )
                model_id = assignments["model_id"].strip('"')
                target_dir = Path(assignments["target"].strip('"')).parent
                self.assertEqual(
                    model_id.split(":", 1)[0],
                    f"{target_dir.parent.name}/{target_dir.name}",
                )

    def test_inkling_and_compat_launchers_keep_official_int8_kv(self):
        for name in (
            "inkling2minifastiq4nlsplash.sh",
            "inkling2miniiq4nlsplash.sh",
            "inkling2minioq4esplash.sh",
            "inkling2miniq4kxlsplash.sh",
        ):
            self.assertIn("kv_format=int8", (ROOT / name).read_text())
        self.assertIn("--kv-format int8", (ROOT / "swift1527bsplash.sh").read_text())

    def test_modern_launchers_reject_removed_optional_options(self):
        for name in (
            "swift1527biq3ssplash.sh",
            "flintminiplussplash.sh",
            "ornith122biq3ssplash.sh",
        ):
            for flag in (
                "--compact-draft-head",
                "--prompt-lookup",
                "--prompt-lookup-min-match",
                "--fast-topk",
            ):
                with self.subTest(launcher=name, flag=flag):
                    with self.assertRaises(SystemExit) as error:
                        self.launch(
                            ROOT / name,
                            startup_options=(flag, "off"),
                        )
                    self.assertEqual(error.exception.code, 2)

    def test_no_launcher_references_q4h_or_custom_ane_encoder_flags(self):
        for script in SCRIPTS:
            text = script.read_text()
            with self.subTest(script=script.name):
                self.assertNotIn("q4h", text)
                for flag in CUSTOM_ANE_AND_ENCODER_FLAGS:
                    self.assertNotIn(flag, text)

    def test_every_gguf_launcher_first_install_and_server_arguments(self):
        self.assertEqual(len(GGUF_SCRIPTS), 24)
        for script in GGUF_SCRIPTS:
            with self.subTest(script=script.name):
                parsed = self.launch(script)
                self.assertEqual(parsed.kv_format, "int8")

    def test_every_gguf_launcher_forwards_official_kv_formats(self):
        for script in GGUF_SCRIPTS:
            for kv_format in ("int8", "bf16"):
                with self.subTest(script=script.name, kv_format=kv_format):
                    parsed = self.launch(script, kv_format=kv_format)
                    self.assertEqual(parsed.kv_format, kv_format)

    def test_launchers_bind_only_wildcard_or_loopback(self):
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                text = script.read_text()
                hosts = re.findall(r"(?m)^host=([0-9.]+)$", text)
                hosts += re.findall(r"--host\s+([0-9.]+)", text)
                self.assertTrue(hosts)
                for host in hosts:
                    self.assertIn(host, ("127.0.0.1", "0.0.0.0"))
                    with socket.socket() as listener:
                        listener.bind((host, 0))


if __name__ == "__main__":
    unittest.main()
