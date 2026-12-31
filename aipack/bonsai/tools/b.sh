#!/bin/bash
BONSAI_DIR="${AWZEAL_BONSAI_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
# b.sh <log> <bz.sh args...> -- like bg.sh, env passthrough (BZ_GGUF, BZ_CPU, BZ_THREADS, BZ_THINK)
LOG=$1; shift
mkdir -p "$(dirname "$LOG")"
for f in $BONSAI_DIR/*.sh; do sed -i 's/\r$//' "$f"; done
bash $BONSAI_DIR/bz.sh "$@" > "$LOG" 2>&1
echo "rc=$?" >> "$LOG"
tail -60 "$LOG"
