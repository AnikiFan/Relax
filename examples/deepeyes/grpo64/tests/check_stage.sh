#!/usr/bin/env bash
# Offline check of the private source patch. Never starts Ray, tokenization, or a device.
set -euo pipefail
export WORK=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$WORK"
export PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export RUN="$tmp" TMPDIR="$tmp" RELAXROOT="$tmp/stage"
cp -R scripts "$RUN/"
python3 scripts/params.py r00
python3 scripts/stage.py
(cd "$RUN";sha256sum -c "$WORK/configs/runtime.sha256")
(cd baseline;sha256sum --quiet -c configs/{inputs,training,generation,judging}.sha256)
