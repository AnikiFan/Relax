#!/usr/bin/env bash
set -eo pipefail
model=$1;mask=$2;phy0=$3;port=$4;seed=$5;shift 5
[[ "$model" =~ ^(Thinking|post-[a-z0-9-]+)$ && "$port" =~ ^2[0-9]{4}$ && "$mask" =~ ^([0-7]|[0-7],[0-7])$ && "$phy0" =~ ^[0-7]$ && "$seed" =~ ^[0-9]+$ ]]
export ASCEND_RT_VISIBLE_DEVICES="$mask"
# Only for one fixed checkpoint per server. Never cache embeddings across training updates.
export SGLANG_VLM_CACHE_SIZE_MB=4096
echo "SGLANG_VLM_CACHE_SIZE_MB=$SGLANG_VLM_CACHE_SIZE_MB" >>"$RUN/env.txt"
tp=0
for n in ${mask//,/ }; do
   ASCEND_RT_VISIBLE_DEVICES="$n" python3 -u scripts/slot_guard.py "$n" "$((phy0+tp))"
   mv "$RUN/device.json" "$RUN/device-$n.json"
   tp=$((tp+1))
done
printf '%s\n' "$port" >"$RUN/port";printf '%s\n' "$model" >"$RUN/model"
printf 'ASCEND_RT_VISIBLE_DEVICES=%s\n' "$mask" >>"$RUN/env.txt"
test -f "evidence/checkpoint-$model.json"
args=(--enable-multimodal --mm-attention-backend ascend_attn --mem-fraction-static 0.8
      --context-length 65536 --max-running-requests 12 --max-total-tokens 196608)
cmd=(python3 -u -m sglang.launch_server --model-path "$B/models/$model"
     --host 127.0.0.1 --port "$port" --tp-size "$tp"
     --device npu --attention-backend ascend --disable-cuda-graph --dtype bfloat16
     --chunked-prefill-size 4096 --max-prefill-tokens 32768 --random-seed "$seed" --sampling-backend pytorch
     "${args[@]}" "$@")
printf '%q ' "${cmd[@]}" > "$RUN/command.txt";printf '\n' >>"$RUN/command.txt"
echo $$ >"$RUN/service.pid"
exec "${cmd[@]}"
