#!/usr/bin/env bash
# Push local rewind/ to the IQ-9075 EVK (same workflow as pantry-pilot: rsync, venv lives on the board).
# Usage: ./sync.sh            (uses BOARD below)
#        BOARD=ubuntu@192.168.1.50 ./sync.sh
set -euo pipefail
BOARD="${BOARD:-ubuntu@rewind.local}"
HERE="$(cd "$(dirname "$0")" && pwd)"
rsync -avz --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  --exclude='recordings' --exclude='*.db' --exclude='.DS_Store' \
  "$HERE/" "$BOARD:~/rewind/"
