#!/usr/bin/env bash
set -euo pipefail
policy=$1;lane=$2
[[ "$policy" =~ ^[a-z0-9-]+$ && "$lane" =~ ^[a-c][0-3]$ ]]
test "$(cat jobs/$policy/host)" = "$(hostname)"
test ! -e "jobs/$policy/rc"
export ASCEND_RT_VISIBLE_DEVICES=$(sed -n 's/^ASCEND_RT_VISIBLE_DEVICES=//p' "jobs/$policy/env.txt" |cut -d, -f1)
sha256sum -c --quiet configs/generation.sha256
sha256sum -c --quiet evidence/datasets.sha256
python3 -u scripts/evaluate.py "$@"
