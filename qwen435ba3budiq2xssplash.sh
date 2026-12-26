#!/bin/sh
set -eu

# Local SC117 Qwen4-35B-A3B Abliterated UD-IQ2_XS with the incoai BF16 DFlash2 draft.
model_id=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ2_XS
target=${HOME}/.lmstudio/models/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
draft="${HOME}/.lmstudio/models/incoai/Qwen4-35B-A3B-DFlash2"
models_dir="$repo/install/models-local/qwen4-35b-a3b-abliterated-ud-iq2-xs"

for executable in "$python" "$binary"; do
    if [ ! -x "$executable" ]; then
        printf "Missing executable: %s\n" "$executable" >&2
        exit 1
    fi
done
for path in "$repo/build/splash.metallib" "$draft/config.json" "$draft/model.safetensors"; do
    if [ ! -r "$path" ]; then
        printf "Missing file: %s\n" "$path" >&2
        exit 1
    fi
done

cd "$repo"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
# The installer finds all GGUF parts next to the first shard.
model_dir=$("$python" -B -m install.local --models "$models_dir" \
    --draft-model "$draft" --language-only -- "$target")

exec "$python" -B -u -m server.server "$model_dir" \
    --model "$model_id" --binary "$binary" --host 127.0.0.1 --port 8051 \
    --max-context 524288 --max-concurrent-requests 2 --queue-size 2 \
    --max-memory 32G --expert-memory off --ple-memory 512M \
    --max-cache-disk 0 --kv-format nvfp4 --activations bf16 \
    --sampling-default temperature=1.0 --sampling-default top_k=20 --sampling-default top_p=0.95 \
    --no-webui "$@"
