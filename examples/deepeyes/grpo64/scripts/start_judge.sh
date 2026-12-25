#!/bin/bash
set -eo pipefail
umask 077
export WORK=$(cd "$(dirname "$0")/.." && pwd -P)
test -f "$WORK/source-commit.txt"
cd "$WORK"
export RUN="$WORK/sessions/$1"
[[ "$1" =~ ^judge-[0-9]+$ ]]
mkdir "$RUN"
mkdir -p queue/{traces,consumed}
if test -L queue/active;then
    old=$(readlink -f queue/active)
    [[ "$old" == "$WORK"/sessions/judge-* && -f "$old/rc" ]] && test "$(cat "$old/rc")" = 0 || exit 10
    if compgen -G 'queue/*.request' >/dev/null;then echo "Unfinished judge requests";exit 11;fi
    test ! -L "queue/archived-$(basename "$old")"
    mv queue/active "queue/archived-$(basename "$old")"
fi
test ! -e queue/active
ln -s "$RUN" queue/active
cp scripts/{start_judge.sh,judge_worker.py} "$RUN/"
hostname >"$RUN/host"
nohup setsid bash -c '
set -eo pipefail
trap '\''rc=$?; echo "$rc" >"$RUN/rc";date -u'\'' EXIT
date -u
cd "$WORK/baseline"
source scripts/boot.sh
export ASCEND_RT_VISIBLE_DEVICES=0
python3 scripts/slot_guard.py 0 "${JUDGE_PHYSICAL:?}"
sha256sum -c --quiet configs/judging.sha256 evidence/judge.sha256
python3 -u "$RUN/judge_worker.py"
' </dev/null >"$RUN/console.log" 2>&1 &
echo "$!" >"$RUN/pid"
echo "$1 $!"
