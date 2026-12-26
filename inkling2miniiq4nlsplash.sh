#!/bin/sh
set -eu

# Local Inkling 2 Mini APEX-I-MiniPlus V2.1 with the official incoai DFlash2 draft.
model_id=IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF
host=127.0.0.1
port=18080
max_context=262144
max_concurrent_requests=2
max_memory=35G
expert_memory=off
max_cache_disk=0
kv_format=int8
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
source_dir=${HOME}/.lmstudio/models/IsValorum/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-GGUF
target="$source_dir/Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf"
models_dir="$repo/install/models-local/inkling-apex"
draft_dir="$repo/install/models-local/inkling-dflash2"

for path in "$python" "$binary"; do
    if [ ! -x "$path" ]; then
        echo "Missing executable: $path" >&2
        exit 1
    fi
done
for path in "$repo/build/splash.metallib" "$target" \
    "$draft_dir/config.json" "$draft_dir/model.safetensors"; do
    if [ ! -r "$path" ]; then
        echo "Missing: $path" >&2
        exit 1
    fi
done

cd "$repo"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
if ! model_dir=$("$python" -B -m install.local --models "$models_dir" \
    --draft-model "$draft_dir" --language-only -- "$target"); then
    printf "%s\n" "$model_dir" >&2
    exit 1
fi

echo "KV format: $kv_format"
exec "$python" -B -u -m server.server "$model_dir" \
    --model "$model_id" --served-model-name "splash_$model_id" \
    --binary "$binary" --host "$host" --port "$port" \
    --max-context "$max_context" --max-concurrent-requests "$max_concurrent_requests" \
    --max-memory "$max_memory" --expert-memory "$expert_memory" \
    --kv-format "$kv_format" --activations auto --verify-rows auto \
    --max-cache-disk "$max_cache_disk" "$@"
