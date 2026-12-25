#!/usr/bin/env bash
# Run one TP2 service and its assigned queue, or one dedicated judge lane.
set -eo pipefail
umask 077
cd "$(dirname "$0")"
action=$1 model=$2 lane=$3 id=$4
[[ "$model" =~ ^(Thinking|post-[a-z0-9-]+)$ && "$id" =~ ^[a-z0-9-]{1,35}$ ]]
case "$action" in
  serve)
    read -r mask phys port < <(python3 -c 'import json,sys; p=json.load(open("configs/shards.json"))[sys.argv[1]];print(p["mask"],p["first_physical"],p["port"])' "$lane")
    bash scripts/start.sh "srv-$id" serve.sh "$model" "$mask" "${5:-$phys}" "$port" 1225
    ;;
  evaluate)
    test "$(cat "jobs/srv-$id/model")" = "$model"
    bash scripts/start.sh "gen-$id" evaluate.sh "srv-$id" "$lane"
    ;;
  judge)
    [[ "$lane" =~ ^[01]$ ]]
    export RUN="$PWD/jobs/judge-$id" ASCEND_RT_VISIBLE_DEVICES=0
    mkdir "$RUN"
    source scripts/boot.sh
    python3 -u scripts/judge.py "$model" "$lane" "${5:?physical die}" 2>&1 | tee "$RUN/console.log"
    ;;
  *) exit 2;;
esac
