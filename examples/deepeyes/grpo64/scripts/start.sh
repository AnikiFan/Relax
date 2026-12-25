#!/usr/bin/env bash
set -euo pipefail
umask 077
export WORK=$(cd "$(dirname "$0")/.." && pwd -P)
test -f "$WORK/source-commit.txt"
cd "$WORK"
id=$1
[[ "$id" =~ ^r[0-9]+$ && ! -e sessions/$id ]]
test -f queue/active/ready.json && test ! -e queue/active/rc
for prev in sessions/r*/pid; do [[ ! -e "$prev" || -f "${prev%/pid}/rc" ]] || { echo "Previous attempt still active" >&2; exit 1; }; done
export RUN="$WORK/sessions/$id"
export RL_RUN="$RUN"
mkdir "$RUN"
mkdir "$RUN"/{events,responses,traces,optim,steps}
python3 scripts/params.py "$@"
cp configs/turbo.yaml "$RUN/turbo.yaml"
cp -r scripts "$RUN/scripts"
printf '%q ' bash scripts/start.sh "$@" >"$RUN/launch.txt"
printf '\n' >> "$RUN/launch.txt"
hostname > "$RUN/host"
date -u +%FT%TZ > "$RUN/begin"
nohup setsid bash "$RUN/scripts/launch.sh" "$id" </dev/null >"$RUN/console.log" 2>&1 &
echo $! >"$RUN/pid"
echo "Started $id $!"
