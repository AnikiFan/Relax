#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
id=$1;shift
[[ "$id" =~ ^[a-z0-9-]{1,45}$ ]]
[[ "$1" == serve.sh || "$1" == evaluate.sh || "$1" == inspect.sh ]]
export RUN="$PWD/jobs/$id"
mkdir "$RUN"
printf '%q ' bash scripts/start.sh "$id" "$@" >"$RUN/launch.txt";printf '\n' >>"$RUN/launch.txt"
cp sources/head.txt "$RUN/revision.txt"
hostname >"$RUN/host"
tar --exclude=__pycache__ -czf "$RUN/driver.tar.gz" scripts
nohup setsid bash -c '
  set -eo pipefail
  trap '\''rc=$?;echo EXIT "$rc";date -u;echo "$rc" >"$RUN/rc"'\'' EXIT
  date -u;hostname;uname -m
  source scripts/boot.sh
  env | grep -E "^(ASCEND_VISIBLE_DEVICES|ASCEND_HOME_PATH|ASCEND_TOOLKIT_HOME|OMP_NUM_THREADS|OPENBLAS_NUM_THREADS|HF_HUB_OFFLINE|SGLANG_[A-Z_]+|PYTORCH_NPU_ALLOC_CONF|PYTHONPATH|LOCALROOT|REV|RELAXROOT|PYTHONNOUSERSITE|PYTHONPYCACHEPREFIX|TRITON_CACHE_DIR|TMPDIR|STREAMS_PER_DEVICE|GLOO_SOCKET_IFNAME|HCCL_SOCKET_IFNAME)="|sort >"$RUN/env.txt"
  bash "scripts/$1" "${@:2}"
' -- "$@" </dev/null >"$RUN/console.log" 2>&1 &
echo $! >"$RUN/pid"
echo "$id $!"
