#!/bin/bash
BONSAI_DIR="${AWZEAL_BONSAI_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
python3 $BONSAI_DIR/tools/ref_greedy.py http://127.0.0.1:8267 $BONSAI_DIR/tools/ref_france_4b.json
