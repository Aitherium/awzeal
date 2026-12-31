#!/bin/bash
BONSAI_DIR="${AWZEAL_BONSAI_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
# bg.sh <log> <bz.sh args...> -- run a bz.sh verb with all output in <log> (wsl.exe re-splits ';')
LOG=$1; shift
mkdir -p "$(dirname "$LOG")"
sed -i 's/\r$//' $BONSAI_DIR/bz.sh
bash $BONSAI_DIR/bz.sh "$@" > "$LOG" 2>&1
echo "rc=$?" >> "$LOG"
tail -60 "$LOG"
