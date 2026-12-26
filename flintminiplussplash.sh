#!/bin/sh
set -eu

# Local Flint v1.1 APEX-I-MiniPlus V2.1, with its converted BF16 DFlash2 draft.
model_dir=${HOME}/.lmstudio/models/IsValorum/Flint-v1.1-APEX-I-MiniPlus-V2.1-GGUF
draft_gguf=${HOME}/.lmstudio/models/incoai/Flint-DFlash2-GGUF/Flint-DFlash2-BF16.gguf
model_id=IsValorum/Flint-v1.1-APEX-I-MiniPlus-V2.1-GGUF
host=0.0.0.0
port=8020
max_context=262144
max_memory=30G
max_cache_disk=50G
queue_size=1
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
draft_dir="$repo/install/models-local/drafts/flint-dflash2-bf16/bf16"
if [ ! -x "$python" ]; then
    echo "Missing: $python" >&2
    exit 1
fi

unset SPLASH_API_KEY
exec "$python" -u - "$repo" "$model_dir" "$draft_dir" "$draft_gguf" "$model_id" "$host" "$port" \
    "$max_context" "$max_memory" "$max_cache_disk" "$queue_size" "int8" "$binary" "$@" <<'PY'
import argparse
import json
import os
import socket
import sys
from pathlib import Path

repo, model_dir, draft_dir, draft_gguf, model_id, host, port, context, memory, cache_disk, queue, kv_format, binary = sys.argv[1:14]
repo = Path(repo)
sys.path.insert(0, str(repo))
from install import models, paths
from install.local import prepare_local_model
from server import serve_options

parser = argparse.ArgumentParser(
    prog="flintminiplussplash.sh",
    description="Flint v1.1 APEX-I-MiniPlus V2.1 with local BF16 DFlash2",
    epilog="Defaults: context=262144, KV=int8, queue=1, memory=30G, "
           "weights=auto, activations=auto, SSD cache=50G, "
           "temperature=1.0, top_k=20, top_p=0.95.",
)
parser.add_argument("--port", type=int, default=int(port))
parser.add_argument("--binary", default=binary)
serve_options.add_serve_arguments(parser)
parser.set_defaults(
    host=host, max_context=serve_options.parse_max_context(context),
    max_memory=serve_options.parse_max_memory(memory),
    max_cache_disk=serve_options.parse_max_cache_disk(cache_disk),
    queue_size=int(queue), kv_format=kv_format, no_webui=True,
    weights="auto", activations="auto", verify_rows="auto",
    decode_share=0.25,
    sampling_default=[("temperature", 1.0), ("top_k", 20), ("top_p", 0.95)],
)
args = parser.parse_args(sys.argv[14:])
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

draft_dir = Path(draft_dir)
for name in ("config.json", "model.safetensors", "conversion.json"):
    if not (draft_dir / name).is_file():
        parser.error("converted draft is missing: " + str(draft_dir / name)
                     + "; prepare it with python -m dev.tools.dequantize_dflash2_gguf")
conversion = json.loads((draft_dir / "conversion.json").read_text())
if Path(conversion["source_gguf"]).resolve() != Path(draft_gguf).resolve():
    raise models.ModelError("Converted draft does not match the selected Flint DFlash2 GGUF")
target = Path(model_dir) / "Flint-v1.1-APEX-I-MiniPlus-V2.1.gguf"
root = prepare_local_model(
    target, draft=draft_dir, language_only=True, models_dir=repo / "install/models-local",
)
print(f"Main model: {target}", flush=True)
print(f"Draft: {draft_dir}", flush=True)
print(f"Flint v1.1 APEX-I-MiniPlus V2.1: context={args.max_context}, KV={args.kv_format}, "
       f"queue={args.queue_size}, memory={args.max_memory}, "
       f"experts={args.expert_memory if args.expert_memory is not None else 'auto'}", flush=True)
print(f"Sampling defaults: {dict(args.sampling_default)}", flush=True)
print(f"Flint MiniPlus Splash: http://127.0.0.1:{args.port}/v1 "
      f"(WebUI disabled; listening on {args.host})", flush=True)
command = [
    str(repo / ".venv/bin/python"), "-u", "-m", "server.server", str(root),
    "--model", model_id, "--served-model-name", "splash_" + model_id,
    "--binary", args.binary, "--port", str(args.port),
    *serve_options.serve_argv(args),
]
if args.api_key is not None:
    command.extend(("--api-key", args.api_key))
os.chdir(repo)
os.execv(command[0], command)
PY
