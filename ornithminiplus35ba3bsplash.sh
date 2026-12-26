#!/bin/sh
set -eu

# Local Ornith MiniPlus target with the existing Qwen3.6 35B DFlash2 draft.
model_dir=${HOME}/.lmstudio/models/IsValorum/Ornith-1.5-35B-A3B-APEX-I-MiniPlus-V2.1-GGUF
model_id=IsValorum/Ornith-1.5-35B-A3B-APEX-I-MiniPlus-V2.1-GGUF
host=0.0.0.0
port=8025
max_context=262144
max_memory=25G
max_cache_disk=50G
queue_size=1
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
if [ ! -x "$python" ]; then
    echo "Missing: $python" >&2
    exit 1
fi

unset SPLASH_API_KEY
exec "$python" -u - "$repo" "$model_dir" "$model_id" "$host" "$port" \
    "$max_context" "$max_memory" "$max_cache_disk" "$queue_size" "int8" "$binary" "$@" <<'PY'
import argparse
import hashlib
import os
import socket
import sys
from pathlib import Path

repo, model_dir, model_id, host, port, context, memory, cache_disk, queue, kv_format, binary = sys.argv[1:12]
repo = Path(repo)
sys.path.insert(0, str(repo))
from install import models, paths
from install.gguf import Metadata
from install.local import prepare_local_model
from server import serve_options

parser = argparse.ArgumentParser(
    prog="ornithminiplus35ba3bsplash.sh",
    description="Ornith MiniPlus 35B-A3B with local DFlash2 draft",
    epilog="Defaults: context=262144, KV=int8, queue=1, memory=25G, "
           "decode-share=0.25, "
           "expert-memory=off, SSD cache=50G.",
)
parser.add_argument("--port", type=int, default=int(port))
parser.add_argument("--binary", default=binary)
serve_options.add_serve_arguments(parser)
parser.set_defaults(
    host=host, max_context=serve_options.parse_max_context(context),
    max_memory=serve_options.parse_max_memory(memory),
    max_cache_disk=serve_options.parse_max_cache_disk(cache_disk),
    queue_size=int(queue), kv_format=kv_format, no_webui=True,
    decode_share=0.25,
    expert_memory=serve_options.parse_expert_memory("off"),
)
args = parser.parse_args(sys.argv[12:])
serve_options.check_serve_arguments(parser, args)
if not 0 <= args.port <= 65535:
    parser.error("--port must be in [0, 65535]")
args.binary = str(Path(args.binary).expanduser().absolute())
if not Path(args.binary).is_file():
    parser.error("native binary is missing: " + args.binary)
paths.BINARY = Path(args.binary)
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.host, args.port))

draft_dir = repo / "install/models-local/drafts/tiel-dflash2/source"
for name in ("config.json", "model.safetensors"):
    if not (draft_dir / name).is_file():
        parser.error("local DFlash2 is missing: " + str(draft_dir / name))
target = Path(model_dir) / "Ornith-1.5-35B-A3B.APEX-I-MiniPlus-V2.1.gguf"
root = prepare_local_model(
    target, draft=draft_dir, language_only=True, models_dir=repo / "install/models-local",
)
# The GGUF already uses Splash XML tool calls; permit later system messages,
# matching the Tiel launcher while preserving Ornith's own model template.
template = Metadata(target).require("tokenizer.chat_template", str)
old = "{{- raise_exception('System message must be at the beginning.') }}"
new = r"{{- '<|im_start|>system\n' + content + '<|im_end|>\n' }}"
if template.count(old) != 1:
    raise models.ModelError("Ornith chat template changed; review its Splash adaptation")
template = template.replace(old, new, 1)
identity = hashlib.sha256((str(root) + template).encode()).hexdigest()
template_dir = repo / "build/template-overrides/ornith-miniplus" / identity
template_dir.mkdir(parents=True, exist_ok=True)
template_file = template_dir / "chat_template.jinja"
template_file.write_text(template, encoding="utf-8")
print(f"Chat template: Ornith GGUF (Splash XML tool calls, later system messages)", flush=True)
print(f"Main model: {target}", flush=True)
print(f"Draft: {draft_dir}", flush=True)
print(f"Ornith MiniPlus: context={args.max_context}, KV={args.kv_format}, "
      f"queue={args.queue_size}, memory={args.max_memory}, "
      f"experts={args.expert_memory if args.expert_memory is not None else 'auto'}", flush=True)
print(f"Ornith MiniPlus Splash: http://127.0.0.1:{args.port}/v1 "
      f"(WebUI disabled; listening on {args.host})", flush=True)
command = [
    str(repo / ".venv/bin/python"), "-u", "-m", "server.server", str(root),
    "--chat-template", str(template_file),
    "--model", model_id, "--served-model-name", "splash_" + model_id,
    "--binary", args.binary, "--port", str(args.port),
    *serve_options.serve_argv(args),
]
if args.api_key is not None:
    command.extend(("--api-key", args.api_key))
os.chdir(repo)
os.execv(command[0], command)
PY
