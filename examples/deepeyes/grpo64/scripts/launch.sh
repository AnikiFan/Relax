#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
on_exit(){
    rr=$?
    trap - EXIT
    if test -n "$relaypid";then touch "$RUN/relay.finish";wait "$relaypid" || true;fi
    date -u +%FT%TZ >"$RUN/end";echo "TRAIN EXIT $rr";echo "$rr" > "$RUN/rc.pending";mv "$RUN/rc.pending" "$RUN/rc"
}
trap on_exit EXIT
date -u
cd "$WORK/baseline"
sha256sum -c --quiet configs/{generation,judging,training}.sha256 evidence/recipe-data.sha256
source scripts/boot.sh
TMPDIR=$(mktemp -d /tmp/grpo64-XXXXXXXX)
export TMPDIR
export PYTHONPYCACHEPREFIX="$LOCALROOT/pycache-deep-rl" ASCEND_CACHE_PATH="$TMPDIR/ascend" ASCEND_PROCESS_LOG_PATH="$TMPDIR/npu-logs" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$ASCEND_CACHE_PATH" "$ASCEND_PROCESS_LOG_PATH" "$TRITON_CACHE_DIR"
export RELAXROOT="$TMPDIR/relax-local"
export PYTHONPATH="$RELAXROOT:$RUN/scripts:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export PYTHONUNBUFFERED=1 RELAX_ENTRYPOINT_MODE=local RAY_USAGE_STATS_ENABLED=0
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 RAY_DEDUP_LOGS=0 FSDPTURBO_SYNC_CPU_SHM=1
export HCCL_HOST_SOCKET_PORT_RANGE=63000-63050 HCCL_NPU_SOCKET_PORT_RANGE=64000-64050
export MASTER_ADDR=127.0.0.1 CUDA_DEVICE_MAX_CONNECTIONS=1 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export GLOO_SOCKET_IFNAME=eth0 HCCL_SOCKET_IFNAME=eth0 HCCL_IF_IP="$POD_IP" HCCL_EXEC_TIMEOUT=600 HCCL_CONNECT_TIMEOUT=300
export RELAX_FSDPTURBO_CKPT_DCP=1 RELAX_FSDPTURBO_CKPT_EXPORT_HF=0
export DEEPEYES_V1_JUDGE_URL="http://127.0.0.1:18793/judge" DEEPEYES_ORIGINALS="$WORK/originals"
export MODEL_PATH="$B/models/Thinking" TRAIN_DIR="$B/recipe-data"
export RELAX_PROPAGATE_ENV_VARS=RL_RUN,RL_BATCH,DEEPEYES_ORIGINALS,DEEPEYES_V1_JUDGE_URL,RELAX_BRIDGE_ROOT,MINDSPEED_BRIDGE_AUTOREG_MODE,MINDSPEED_BRIDGE_GDN_BACKEND,SGLANG_VLM_CACHE_SIZE_MB,HCCL_HOST_SOCKET_PORT_RANGE,HCCL_NPU_SOCKET_PORT_RANGE,RELAX_FSDPTURBO_CKPT_DCP,RELAX_FSDPTURBO_CKPT_EXPORT_HF,FSDPTURBO_SYNC_CPU_SHM
export PYTHONWARNINGS="ignore::SyntaxWarning"
cd "$RUN"
read -r steps prompts batch save_every < <(python3 -c 'import json;p=json.load(open("params.json"));print(p["steps"],p["prompts"],p["batch_size"],p["save_interval"])')
export RL_BATCH=$batch
python3 scripts/stage.py
sha256sum -c "$WORK/configs/runtime.sha256"
source "$RELAXROOT/examples/deepeyes/qwen3vl8b_v1_args.sh"
python3 - <<'PY'
from pathlib import Path
import socket,os,sys
assert sorted(os.environ['ASCEND_VISIBLE_DEVICES'].split(','))==list("01234567")
assert all(p.read_text().strip()!='gcs_server' for p in Path('/proc').glob('[0-9]*/comm') if p.exists()),'Existing Ray process'
for port in (8000,18793):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',port))
PY
python3 -m pip list --format freeze > packages.txt
env | grep -E '^(ASCEND_RT_VISIBLE_DEVICES|ASCEND_VISIBLE_DEVICES|ASCEND_HOME_PATH|HCCL_[A-Z_]+|PYTHONPATH|SGLANG_VLM_CACHE_SIZE_MB|RELAX_PROPAGATE_ENV_VARS|RAY_[A-Z_]+|OMP_NUM_THREADS|RL_BATCH|RL_RUN|FSDPTURBO_SYNC_CPU_SHM|PYTHONPYCACHEPREFIX|TMPDIR|RELAXROOT|DEEPEYES_V1_JUDGE_URL|DEEPEYES_ORIGINALS|TRAIN_DIR|MODEL_PATH|HF_HUB_OFFLINE)=' | sort >env.txt
for i in {0..7};do
 ( mkdir -p "$RUN/steps/die$i"; export RUN="$RUN/steps/die$i" ASCEND_RT_VISIBLE_DEVICES="$i";python3 -u "$B/scripts/slot_guard.py" "$i" "$i" ) >"steps/check-$i.log" 2>&1 &
 preflight+=($!)
done
for p in "${preflight[@]}";do wait "$p";done
echo '8 device checks passed'
python3 -u scripts/relay.py 18793 > relay.log 2>&1 &
relaypid=$!
for i in {1..20};do test -e relay.ready && break;sleep 1;done
test -e relay.ready
curl -fSs --noproxy '*' http://127.0.0.1:18793/health
python3 - <<'PY'
import rl_events
rl_events.emit(0,{'system/train_dies_free_at_start':8,'system/judge_dies':1,'system/judge_ready':1})
PY
save_root="$RUN/checkpoints"
distributed_timeout=20
if python3 -c 'import json;exit(0 if json.load(open("params.json")).get("checkpoint_staging")=="local disk then verified EFS" else 1)';then
    save_root="$TMPDIR/checkpoints"
    distributed_timeout=$(python3 -c 'import json;print(json.load(open("params.json"))["distributed_timeout_minutes"])')
    test "$(df -B1 --output=avail "$TMPDIR" |tail -1)" -gt 536870912000
    mkdir "$save_root" "$RUN/checkpoints"
    printf '%s\n' "$save_root" > "$RUN/staging-path.txt"
fi
resource='{"actor":[1,8],"rollout":[1,8]}'
# Native FSDPTurbo composes the recipe model, dataset and rollout vectors.
# For padded RL use micro-batches of one, independently of the maximum length.
cmd=(python3 -u scripts/train.py
  --train-backend fsdp_turbo --hf-checkpoint "$MODEL_PATH" --ref-load "$MODEL_PATH" --megatron-to-hf-mode bridge
  "${MODEL_ARGS[@]}" "${V1_DATA_ARGS[@]}" "${V1_ROLLOUT_ARGS[@]}"
  --num-rollout "$steps" --rollout-batch-size "$prompts" --global-batch-size "$batch" --micro-batch-size 1
  --save "$save_root" --save-interval "$save_every" --max-actor-ckpt-to-keep 2
  --advantage-estimator grpo --kl-loss-coef 0 --kl-coef 0 --kl-loss-type low_var_kl --entropy-coef 0
  --eps-clip 0.2 --eps-clip-high 0.28 --eps-clip-c 3 --use-tis
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
  --no-rope-fusion --attention-backend flash --attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
  --num-gpus-per-node 8 --resource "$resource" --max-staleness 0 --num-data-storage-units 1 --colocate
  --no-offload-train --offload-rollout --turbo-config "$RUN/turbo.yaml" --seed 1225 --rollout-seed 1225
  --sglang-router-policy round_robin --sglang-mem-fraction-static 0.285 --sglang-max-total-tokens 61440
  --sglang-max-running-requests 12 --sglang-server-concurrency 10
  --update-weight-buffer-size 268435456 --distributed-timeout-minutes "$distributed_timeout" --no-use-metrics-service)
prior=$(python3 scripts/resume_args.py "$WORK" params.json)
if [[ -n "$prior" ]];then
    cmd+=(--load "$prior" --start-rollout-id "$(python3 -c 'import json;print(json.load(open("params.json"))["resume_step"])')")
fi
printf '%q ' "${cmd[@]}" >command.txt;printf '\n' >>command.txt
time "${cmd[@]}"
