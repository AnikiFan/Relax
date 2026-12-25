#!/usr/bin/env bash
# Export the exact public Relax patches into a NEW folder. Never edit installed dependencies.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd -P)
dest=$(realpath -m "${1:?new directory}")
mkdir "$dest"
cd "$repo"
export_patch(){
  local file="$1:docker/npu_patch/$2"
  test "$(git rev-parse "$file")" = "$4"
  git show "$file" >"$dest/$3.patch"
}
code=5a81f9034ac9aecb81180cad06320a28610d29cd
runtime=3c8205a586e60648a3da70aabbf05bdad0307354
export_patch "$code" fsdp_turbo/fsdpturbo.patch FSDPTurbo 50544a240e0aa44939b4cccdef0234706dd42f09
export_patch "$code" megatron-bridge.patch NeMo 450c49dd2ffcc9b4cb16715750d2e90da2a6f7ea
export_patch "$code" megatron-adaptor.patch MegatronAdaptor 97236f4c4eea8b2c11995d29d526bf9755bef521
export_patch "$code" transformer-engine-npu.patch TransformerEngineNPU 27634efb874f6d5ff723341f4ebe2c0cb24f31bf
export_patch "$code" mindspeed-ops.patch MindSpeed-Ops 5553488fa17e5dfa44df54c9c2ebc01b4d44b6c4
export_patch "$runtime" megatron.patch Megatron-LM c4db3c6352dc0cde3b32ada9e26377831c0fbd7c
export_patch "$runtime" mindspeed-bridge-qwen3-vl-gdn-backend.patch MindSpeed-Bridge 03feb3a50895ccd3566f1e47a1de5b00f5b4048c
export_patch "$runtime" sglang-npu.patch sglang 248060cbf5a18be2c7afa03db71aab7f1f74fdf2
(cd "$dest"; sha256sum *.patch > SHA256SUMS)
