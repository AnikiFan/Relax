#!/usr/bin/env bash
# Build in a new shared directory; never run the recipe inside the checkout.
set -euo pipefail
umask 077
unset CDPATH
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
out=$(realpath -m "${1:?new shared output directory}")
assets=$(realpath -e "${2:?asset folder}")
[[ "$out" != "$repo" && "$out" != "$repo/"* && "$out" != "$assets" && "$out" != "$assets/"* ]]
mkdir "$out"
cd "$out"
cp -R "$here"/{scripts,configs,baseline,tests} .
mkdir sessions exports originals baseline/{jobs,results,sources,models,upstream} baseline/training
echo 5a81f9034ac9aecb81180cad06320a28610d29cd >baseline/sources/head.txt
git -C "$repo" rev-parse HEAD >source-commit.txt
mkdir baseline/training/upstream
tar -C "$repo" --exclude=grpo64 --exclude=__pycache__ --exclude='*.pyc' -cf - relax configs scripts/models examples/{__init__.py,deepeyes} | tar -C baseline/training/upstream -xf -
cp -R baseline/training/upstream/. baseline/upstream/
(cd baseline/upstream; git apply --no-index --reverse "$out/configs/train-only.patch")
cd baseline
for model in Thinking judge; do
  ln -s "$(realpath -e "$assets/models/$model")" "models/$model"
done
if [[ -d "$assets/recipe-data" ]];then
  ln -s "$assets/recipe-data" recipe-data
else
  DEEPEYES_PARQUETS="$assets" python3 scripts/recipe_data.py
fi
if [[ -f "$assets/configs/questions.jsonl" ]];then
  ln -s "$assets/data" data
  cp "$assets"/configs/{questions.jsonl,keys.jsonl,images.sha256,shards.json} configs/
else
  mkdir data
  for file in test_questions.jsonl vstar hr_bench_{4,8}k.parquet; do
    ln -s "$(realpath -e "$assets/data/$file")" "data/$file"
  done
  python3 scripts/prepare_data.py vstar hr4 hr8
  python3 scripts/prepare.py
  python3 scripts/plan.py
fi
sha256sum --quiet -c configs/inputs.sha256
sha256sum configs/{questions.jsonl,images.sha256,shards.json,prompts.json,protocol.json} scripts/{protocol.py,serve.sh,evaluate.py,evaluate.sh,boot.sh} upstream/examples/deepeyes/{*.py,deepeyes_v1.yaml} upstream/relax/engine/rollout/sglang_rollout.py >configs/generation.sha256
sha256sum scripts/{judging,judge}.py configs/{generation.sha256,keys.jsonl} evidence/judge.sha256 >configs/judging.sha256
sha256sum training/upstream/examples/deepeyes/{*.py,*.yaml,qwen3vl8b_v1_args.sh} training/upstream/scripts/models/qwen3-vl-8B.sh ../scripts/{train,stage,rl_events,rl_nll}.py ../configs/{turbo.yaml,r05.json} >configs/training.sha256
sha256sum --quiet -c configs/{generation,judging,training}.sha256
echo "Prepared $out. Verify model and data hashes before launching."
