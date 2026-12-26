#!/bin/sh
set -eu

# Local SC117 GSQ-RCO IQ3_XXS Abliterated with BF16 Engram and incoai DFlash2.
model_id=SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF:IQ3_XXS
target=${HOME}/.lmstudio/models/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
port=8052
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
python="$repo/.venv/bin/python"
binary="$repo/build/splash"
draft=${HOME}/.lmstudio/models/incoai/Qwen4-35B-A3B-DFlash2
models_dir="$repo/install/models-local/qwen4-35b-a3b-gsq-rco-iq3-xxs-abliterated"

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
# Splash resolves the second GGUF shard, which contains the BF16 Engram table.
model_dir=$("$python" -B -m install.local --models "$models_dir" \
    --draft-model "$draft" --language-only -- "$target")

exec "$python" -B -u -m server.server "$model_dir" \
    --model "$model_id" --binary "$binary" --host 127.0.0.1 --port "$port" \
    --max-context 524288 --max-concurrent-requests 2 --queue-size 2 \
    --max-memory 32G --expert-memory off --ple-memory 512M \
    --max-cache-disk 0 --kv-format nvfp4 --activations bf16 \
    --sampling-default temperature=1.0 --sampling-default top_k=20 --sampling-default top_p=0.95 \
    --no-webui "$@"
