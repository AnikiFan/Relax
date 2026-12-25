#!/usr/bin/env bash
# Reuse private container-local dependencies only. Load code and examples from the evaluated revision.
set -eo pipefail
umask 077
ulimit -c 0
export B=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ -n "${RELAX_BRIDGE_ROOT:-}" && -z "${RELAX_ENV:-}" ]]; then export PYTHONPATH="$B/../configs/bridge_boot:${PYTHONPATH:-}" MINDSPEED_BRIDGE_AUTOREG_MODE=strict; fi
if [[ -n "${RELAX_ENV:-}" ]];then source "$RELAX_ENV" nativeplus;fi
export LOCALROOT=${LOCALROOT:-/tmp/relax-grpo64}
cd "$B"
export RELAXROOT="$B/upstream" REV=$(cut -d' ' -f1 sources/head.txt)
test "$REV" = 5a81f9034ac9aecb81180cad06320a28610d29cd
export PYTHONPATH="$RELAXROOT:$B/scripts:${PYTHONPATH:-}" PYTHONPYCACHEPREFIX="$LOCALROOT/pycache-$REV"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled PYTHONHASHSEED=0 MINDSPEED_BRIDGE_GDN_BACKEND=torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export SGLANG_USE_MODELSCOPE=false SGLANG_DISABLE_CUDA_GRAPH=1 SGLANG_VLM_CACHE_SIZE_MB=0 STREAMS_PER_DEVICE=32
export GLOO_SOCKET_IFNAME=eth0 HCCL_SOCKET_IFNAME=eth0 HCCL_IF_IP="${POD_IP:?}"
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=240
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
if [[ -n "${RUN:-}" ]]; then
  mkdir -p "$LOCALROOT/deepeyes"; TMPDIR=$(mktemp -d "$LOCALROOT/deepeyes/job-XXXXXXXX"); export TMPDIR
  export ASCEND_CACHE_PATH="$TMPDIR/ascend" ASCEND_PROCESS_LOG_PATH="$TMPDIR/npu-logs" TRITON_CACHE_DIR="$TMPDIR/triton"
  mkdir -p "$TMPDIR" "$ASCEND_CACHE_PATH" "$ASCEND_PROCESS_LOG_PATH" "$TRITON_CACHE_DIR"
fi
