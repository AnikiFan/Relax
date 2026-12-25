# DeepEyes v1 · Qwen3-VL-8B-Thinking · Ascend 910C
复现一次同步、共卡、全参数 GRPO 的 64 步训练及训练前后配对评测。以 Relax 5a81f9034ac9aecb81180cad06320a28610d29cd 为父提交。**只在已分配的空闲 Ascend 节点运行。** 此目录不含权重、题目、标签、日志、访问凭据或私有环境。

原实验由第 8、32、40 步等已验证的 DCP 接续完成。新运行从基础权重开始，全程启用最后一段的显存修复，不复刻中断和失败。固定配置不保证随机采样和浮点结果逐位一致。主线应保留 64 次优化器更新及同步，512 个问题组，4096 条轨迹。不能把重试结果重复计入。

## 环境和物料
- 完整 clone 本分支。单机 8 Die、96 CPU、至少 500 GiB 空闲 /tmp，另一个独立 Die 运行训练 Judge。共享目录须支持硬链接及原子改名，预留至少 1 TiB 给八份完整 DCP 及日志。另一个容器负责独立读回。物理编号须按实际分配核对。
- 复用已安装的 Linux aarch64、CANN 9.1.0、Python 3.12.13 环境。每个节点设置 POD_IP 和相同的共享输出路径。可设置 RELAX_ENV 为环境激活脚本的绝对路径，boot.sh 会用 nativeplus 参数 source 它。否则先自行激活完整环境，提供必要的 PYTHONPATH、LD_LIBRARY_PATH、RELAX_BRIDGE_ROOT。configs/versions.txt 为运行时版本记录，不是通用 pip 安装文件。
- 外部依赖版本见 configs/backend.json 和 native-pins.json。需要重建环境时，在完整仓库执行下列命令导出已核对 Git 对象的补丁。训练代码与旧版容器适配层分开锁定。缺少旧对象可先从 Relax 上游 fetch 该提交。仅在独立依赖源码副本中逐个 git apply --check 和 git apply 同名补丁，不能重复打在已经适配的镜像上。NeMo 补丁针对 Megatron Bridge。SGLang 使用 python/pyproject_npu.toml 构建，版本 0.5.15+eef4271。该脚本只导出补丁，不安装 CANN、私有镜像或依赖。
```bash
recipe=examples/deepeyes/grpo64
bash "$recipe/backend_patches.sh" /tmp/grpo64-patches-new
```
- 输入目录 ASSETS 包含 models/Thinking 和 models/judge 两个 HF 目录，分别为 Qwen/Qwen3-VL-8B-Thinking、Qwen/Qwen3.5-4B。configs/sources.json 给出数据版本和 Judge 各文件实际来源。按 baseline/evidence 下 SHA-256 清单校验。
- 已备份输入可直接指定原评测目录，仅读取 models、recipe-data、data 和 configs 下的输入。也可从原始数据生成。ASSETS/tools 下放 ChenShawn/DeepEyes-Datasets-47k 的 data_0.1.2_visual_toolbox_v2.parquet 和 data_v0.8_visual_toolbox_v2.parquet，脚本各取前 5000 行。ASSETS/data 下放 V★ 的 test_questions.jsonl、vstar/ 图片目录，以及 HR 的 hr_bench_4k.parquet、hr_bench_8k.parquet。文件、题序和图像不匹配时停止，核对来源及 Pillow、PyArrow 版本。
## 创建独立目录和离线核查
使用干净的 Git checkout。下方路径为示例，各节点均设置相同的 OUT。每次独立实验使用全新的 OUT，不能在上次输出目录内初始化。不要使用 python -O。
```bash
export OUT=/shared/grpo64-new ASSETS=/shared/inputs
bash examples/deepeyes/grpo64/init.sh "$OUT" "$ASSETS"
cd "$OUT"
bash tests/check_stage.sh
python3 -B tests/replication.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -B tests/nll_equivalence.py
( source baseline/scripts/boot.sh; python3 ../scripts/check_env.py )
(cd baseline && sha256sum --quiet -c evidence/{policy,judge,recipe-data,datasets}.sha256 configs/images.sha256)
```
训练与评测各用独立源码副本。初始化反向应用 train-only.patch 恢复评测用的原版 DeepEyes 实现。训练仅在临时目录执行 stage.py，检查每个锚点并对照 r05 的 runtime.patch SHA-256。保留原 GRPO、TIS 和同奖组 FP32 处理。运行时调整包括 Ray Serve 回环地址、0.82 分配器上限、单序列长度至少 8192 时分块 NLL、主机暂存及权重版本和优化器观测。该 NLL 路径限微批 1、未分词表、无熵奖励。
## 训练及恢复
每个终端先进入 OUT 并激活环境。先在独立单 Die 节点启动 Judge。下例假设可见物理编号为 3，逻辑编号为 0。
```bash
JUDGE_PHYSICAL=3 bash scripts/start_judge.sh judge-01
# 等待 queue/active/ready.json，失败查看 sessions/judge-01/console.log
```
在独占 8 Die 节点（物理 0–7）执行。启动器在后台运行。复制和校验各用一个常驻终端，每个角色只运行一个进程。
```bash
bash scripts/start.sh r01
python3 -u scripts/persist.py r01 prepare
```
在另一台挂载相同共享存储的主机，训练启动后立即运行以下命令。校验依赖兼容的 PyTorch 环境。
```bash
python3 -u scripts/persist.py r01 publish
```
- 观察 sessions/r01/console.log、command.txt、params.json、events、responses、traces、optim、replicas 和 checkpoint-receipts。事件为 JSON，未绑定原作者的 MLflow 服务。每 8 步暂存到本地，再独立校验分片摘要、模型结构、优化器及游标。复制异常时立即排查，避免本地保留窗口滚过未复制步骤。不得将临时分片当作有效 DCP。
- 如训练中断，等待旧进程退出，核对最新已发布的收据。示例从 r01 的第 40 步继续，运行 bash scripts/start.sh r02 r01 40，两个持久化命令中的 r01 改为 r02。旧运行目录保持原样。若无已验证收据，请勿跳过校验。
- 成功要求 rc 为 0 且第 64 步收据存在。全部训练结束且队列排空后，再通知本次 Judge 退出。下方假设成功的运行名为 r01。
```bash
test "$(cat sessions/r01/rc)" = 0 && test -f sessions/r01/checkpoint-receipts/00064.json
touch queue/active/finish
python3 scripts/export.py r01 64
python3 baseline/scripts/register_post.py Thinking "$OUT/exports/r01-step64-bf16" post-r01 --training-run r01-step64
```
## 前后配对评测
训练前评测 Thinking，训练后评测 post-r01。保持相同的 TP2、种子 1225、BF16、贪心解码、原图裁剪和 Judge。直接回答限 1 轮，允许工具最多 11 轮。训练的 5 轮限制单独生效。详见 baseline/configs/protocol.json。V★ 首图用原图，HR、训练图及裁剪使用 28 网格，再按模型 32 网格处理。

在 OUT/baseline 执行。按 configs/shards.json 的 a0–a3、b0–b1、c0 共 7 个分片逐个或并行执行。每个分片和模型使用唯一的作业名。示例用 a0 的 0,1 两个设备，末尾数字为首个物理编号。待 SGLang 就绪后，在同一节点启动对应生成命令。
```bash
bash eval.sh serve Thinking a0 pre-a0 0
# 检查 jobs/srv-pre-a0/console.log 及服务健康状态
bash eval.sh evaluate Thinking a0 pre-a0
# 确认 jobs/gen-pre-a0/rc 为 0 后，按 jobs/srv-pre-a0/service.pid 核对并结束自己的服务
```
两个 Judge 分片都要完成。每个使用一个空闲单 Die 容器，末尾是实际物理编号。建议生成完毕再启动，等待新结果超时为一小时。
```bash
bash eval.sh judge Thinking 0 pre-j0 3
bash eval.sh judge Thinking 1 pre-j1 4
# 对 post-r01 重复全部分片，替换模型及作业名，再运行
python3 ../scripts/scores.py post-r01
```
计分核对题目 UID、策略文件摘要和模型版本，只接受 Judge 原始 0/1。每个模型共 3582 条，V★ 191、HR4K 800、HR8K 800 各两种协议。缺失或损坏将终止汇总。BF16 导出用于评测，恢复训练必须使用完整 DCP。
