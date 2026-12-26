#!/bin/sh
set -eu

# Local unsloth Qwen3.8-27B UD-Q4_K_XL GGUF, text only, with the converted
# Qwen3.8-27B DFlash2 BF16 draft. All optimization switches are exposed via "$@".
model_dir=${HOME}/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF
model_id=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
host=0.0.0.0
port=8042
max_context=262144
max_memory=40G
max_cache_disk=50G
queue_size=1
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
draft_dir="$repo/install/models-local/drafts/qwen38-27b-dflash2-bf16/bf16"
if [ ! -x "$python" ]; then
    echo "Missing: $python" >&2
    exit 1
fi

unset SPLASH_API_KEY
exec "$python" -u - "$repo" "$model_dir" "$model_id" "$host" "$port" \
    "$max_context" "$max_memory" "$max_cache_disk" "$queue_size" "int8" "$binary" "$draft_dir" "$@" <<'PY'
import argparse
import os
import socket
import sys
from pathlib import Path

repo, model_dir, model_id, host, port, context, memory, cache_disk, queue, kv_format, binary, draft_dir = sys.argv[1:13]
repo = Path(repo)
sys.path.insert(0, str(repo))
from install import paths
from install.local import prepare_local_model
from server import serve_options

parser = argparse.ArgumentParser(
    prog="qwen3827budq4kxlsplash.sh",
    description="unsloth Qwen3.8-27B UD-Q4_K_XL with the converted Qwen3.8-27B DFlash2 BF16 draft",
    epilog="Defaults: context=262144, KV=int8, queue=1, memory=40G, decode-share=0.25, "
           "ANE on (share=auto, recovery=on at 50%).",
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
)
args = parser.parse_args(sys.argv[13:])
serve_options.check_serve_arguments(parser, args)
if not 0 <= args.port <= 65535:
    parser.error("--port must be in [0, 65535]")
args.binary = str(Path(args.binary).expanduser().absolute())
if not Path(args.binary).is_file():
    parser.error("native binary is missing: " + args.binary)
paths.BINARY = Path(args.binary)
host, port = args.host, args.port
print(f"unsloth Qwen3.8-27B UD-Q4_K_XL: context={args.max_context}, KV={args.kv_format}, "
      f"queue={args.queue_size}, memory={args.max_memory}", flush=True)

with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, int(port)))

draft_path = Path(draft_dir)
for name in ("config.json", "model.safetensors", "conversion.json"):
    if not (draft_path / name).is_file():
        parser.error("converted draft is missing: " + str(draft_path / name)
                     + "; prepare it with python -m dev.tools.dequantize_dflash2_gguf")
root = prepare_local_model(
    Path(model_dir) / "Qwen3.8-27B-UD-Q4_K_XL.gguf", draft=draft_path,
    language_only=True, models_dir=repo / "install/models-local",
)
print(f"Draft: {draft_path} (converted Qwen3.8-27B DFlash2 BF16)", flush=True)
print(f"unsloth Qwen3.8-27B Splash: http://127.0.0.1:{port}/v1 (WebUI disabled; listening on {host})", flush=True)
command = [
    str(repo / ".venv/bin/python"), "-u", "-m", "server.server",
    str(root),
    "--model", model_id, "--served-model-name", "splash_" + model_id,
    "--binary", args.binary, "--port", str(port),
    *serve_options.serve_argv(args),
]
if args.api_key is not None:
    command.extend(("--api-key", args.api_key))
os.chdir(repo)
os.execv(command[0], command)
PY
