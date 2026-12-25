#!/usr/bin/env bash
# Source this profile when assembling a future training command. Running this file prints arguments only.
# It does not initialize Ray, start a judge service, train the policy or open any benchmark labels.
set -eo pipefail
DEEPEYES_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
: "${MODEL_PATH:?path to Qwen3-VL-8B-Thinking}"
: "${TRAIN_DIR:?directory containing both DeepEyes visual_toolbox_v2 training parquet files}"
: "${DEEPEYES_ORIGINALS:?shared cache directory for source images}"
: "${DEEPEYES_V1_JUDGE_URL:?address of the Qwen3.5-4B judge, including /judge}"
export DEEPEYES_ORIGINALS DEEPEYES_V1_JUDGE_URL
export SGLANG_VLM_CACHE_SIZE_MB=0
source "$DEEPEYES_DIR/../../scripts/models/qwen3-vl-8B.sh"
V1_TRAIN_SET="['$TRAIN_DIR/data_0.1.2_visual_toolbox_v2.parquet@[0:5000]','$TRAIN_DIR/data_v0.8_visual_toolbox_v2.parquet@[0:5000]']"
V1_DATA_ARGS=(
   --prompt-data "$V1_TRAIN_SET" --input-key prompt --label-key reward_model --metadata-key extra_info
   --multimodal-keys '{"image":"images"}' --apply-chat-template --normalize-bbox
   --custom-prompt-path examples.deepeyes.vision_v1.prepare_row
   --custom-generate-function-path examples.deepeyes.rollout.generate
   --custom-config-path "$DEEPEYES_DIR/deepeyes_v1.yaml"
   --custom-rm-path examples.deepeyes.training_v1.reward_func --reward-key score
   --use-streaming-dataset --streaming-buffer-size 32 --prefetch-max-cached 8 --prefetch-chunk-size 4
   --rollout-shuffle --rollout-temperature 1 --n-samples-per-prompt 8
   --rollout-max-prompt-len 8192 --rollout-max-response-len 10240 --rollout-max-context-len 28672
)
V1_ROLLOUT_ARGS=(
   --rollout-num-gpus-per-engine 2 --sglang-device npu --sglang-attention-backend ascend
   --sglang-mm-attention-backend ascend_attn --sglang-sampling-backend pytorch
   --sglang-disable-radix-cache --sglang-disable-cuda-graph --sglang-chunked-prefill-size 4096
   --sglang-context-length 28676 --sglang-max-prefill-tokens 32768
)
V1_ARGS=(
   "${MODEL_ARGS[@]}" --hf-checkpoint "$MODEL_PATH" --ref-load "$MODEL_PATH"
   "${V1_DATA_ARGS[@]}" "${V1_ROLLOUT_ARGS[@]}"
   --advantage-estimator grpo --kl-loss-coef 0 --entropy-coef 0 --optimizer adam --lr 1e-6
   --max-tokens-per-gpu 28672 --no-rope-fusion
)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
   python3 -c 'import json,sys;print(json.dumps(sys.argv[1:],indent=2))' "${V1_ARGS[@]}"
fi
