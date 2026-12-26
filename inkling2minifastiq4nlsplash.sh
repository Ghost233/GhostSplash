#!/bin/sh
set -eu

# Local Lucebox Inkling 2 Mini Fast IQ4_NL with the official incoai DFlash2 draft.
model_id=Lucebox/Inkling-2-Mini-Fast-GGUF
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
target="${HOME}/.lmstudio/models/Lucebox/Inkling-2-Mini-Fast-GGUF/Inkling-2-Mini-Fast-IQ4_NL.gguf"
models_dir="$repo/install/models-local/inkling-lucebox-fast-iq4nl"
draft_dir="$repo/install/models-local/inkling-dflash2"

for path in "$python" "$binary"; do
    if [ ! -x "$path" ]; then
        printf "Missing executable: %s\n" "$path" >&2
        exit 1
    fi
done
for path in "$repo/build/splash.metallib" "$target" \
    "$draft_dir/config.json" "$draft_dir/model.safetensors"; do
    if [ ! -r "$path" ]; then
        printf "Missing file: %s\n" "$path" >&2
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

exec "$python" -B -u -m server.server "$model_dir" \
    --model "$model_id" --binary "$binary" --host "$host" --port "$port" \
    --max-context "$max_context" --max-concurrent-requests "$max_concurrent_requests" \
    --max-memory "$max_memory" --expert-memory "$expert_memory" --max-cache-disk "$max_cache_disk" \
    --kv-format "$kv_format" --activations auto --verify-rows all \
    --sampling-default top_k=0 --sampling-default top_p=0.95 --sampling-default temperature=1.0 \
    --idle-release off --no-webui "$@"
