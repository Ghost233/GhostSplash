#!/bin/sh
set -eu

host=0.0.0.0
port=8040
quantization=UD-IQ1_S
max_memory=auto
repo=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
. "$repo/install/flash_next_local_launcher.sh"
