#!/bin/bash
BONSAI_DIR="${AWZEAL_BONSAI_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
for f in $BONSAI_DIR/*.sh; do sed -i 's/\r$//' "$f"; done
bash $BONSAI_DIR/bz.sh build 2>&1 | grep -E "PARITY|relocs|FAIL|error"
python3 -u $BONSAI_DIR/tools/tokcmp.py /root/zealos-ai/bonsai/out/harness /root/zealos-ai/models/Ternary-Bonsai-2-4B-PTQ1_0.gguf 2>&1
