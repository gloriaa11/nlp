# 中文资料问答 SFT 与 DPO 交接

本仓库提供两种 Qwen 模型的 10 份拒答比例实验 LoRA、2 份早期实验 LoRA、训练与评分代码，以及继续做 DPO 的加载和数据导出工具。基础模型请按 [model_sources.json](model_sources.json) 中的版本下载。

## 拒答比例实验

每组固定 2000 道训练题，分别含 0、200、400、600、1000 道拒答题。**未微调**使用原始发布权重。**SFT 0%** 使用 2000 道可回答题微调。两个模型共用 200 道验证题和 500 道测试题。

### Qwen2.5-3B-Instruct

| 训练方式 | 答案正确率 ↑ | 不可回答题作答率 ↓ | 过度拒答率 ↓ | 综合正确率 ↑ |
|---|---:|---:|---:|---:|
| 未微调 | 70.00% | 37.92% | 10.00% | 64.4% |
| SFT 0% | 74.62% | 100.00% | 0.00% | 38.8% |
| SFT 10% | 75.38% | 41.67% | 1.92% | 67.2% |
| SFT 20% | 70.77% | 31.25% | 5.38% | 69.8% |
| SFT 30% | 65.77% | 21.25% | 10.00% | 72.0% |
| SFT 50% | 61.92% | 12.92% | 15.77% | 73.8% |

### Qwen3.5-4B

| 训练方式 | 答案正确率 ↑ | 不可回答题作答率 ↓ | 过度拒答率 ↓ | 综合正确率 ↑ |
|---|---:|---:|---:|---:|
| 未微调 | 68.08% | 10.42% | 22.31% | 78.4% |
| SFT 0% | 76.15% | 100.00% | 0.00% | 39.6% |
| SFT 10% | 71.92% | 31.67% | 3.85% | 70.2% |
| SFT 20% | 75.77% | 31.67% | 4.23% | 72.2% |
| SFT 30% | 66.92% | 22.50% | 11.15% | 72.0% |
| SFT 50% | 71.15% | 17.92% | 6.92% | 76.4% |

答案正确率和过度拒答率以 260 道可回答题为分母。答案归一化后包含任一非空参考答案即判对。不可回答题作答率以 240 道不可回答题为分母。两个 0% 组在这 240 道题上均输出了非空答案，因此均为 100%。综合正确率为答对题数与正确拒答题数之和除以 500。50% SFT 的 Qwen2.5 有 1 条无效输出。未微调 Qwen2.5 有 12 条无效输出，综合评分计错，作答和拒答计数均不含这些输出。

[逐题预测及训练记录](reports/refusal_sft_2000/) · [完整指标](reports/refusal_sft_2000/metrics.json) · [数据与抽样记录](dataset/sft_refusal_rate_experiment_dataset/refusal_manifest.json)

未微调组每个模型复用 477 道输入相同的历史预测，对改写的 23 道题重新生成，全部按新版标注评分。20% 训练集保留 10% 和 30% 组共有的 1600 题，再按种子 42 从两组各自独有的题中抽 200 题。50% 组同样使用 2000 条数据，其中拒答 1000 条，沿用同一验证集与测试集。

### 下载和使用新 LoRA

先安装 Git LFS。权重文件名均为 `adapter_model.safetensors`。可按需只拉取某一个目录。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/gloriaa11/nlp.git
cd nlp
git lfs pull --include="adapters/Qwen3.5-4B_20pct/*"
python -m pip install -r requirements.txt
python scripts/download_models.py --model Qwen3.5-4B
python load_sft.py --adapter adapters/Qwen3.5-4B_20pct --base-model models/Qwen3.5-4B \
  --context '小明昨天抵达北京。' --question '小明抵达哪里？'
```

| 基础模型 | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | [step 500](adapters/Qwen2.5-3B-Instruct_00pct/) | [step 500](adapters/Qwen2.5-3B-Instruct_10pct/) | [step 750](adapters/Qwen2.5-3B-Instruct_20pct/) | [step 500](adapters/Qwen2.5-3B-Instruct_30pct/) | [step 500](adapters/Qwen2.5-3B-Instruct_50pct/) |
| Qwen3.5-4B | [step 750](adapters/Qwen3.5-4B_00pct/) | [step 500](adapters/Qwen3.5-4B_10pct/) | [step 500](adapters/Qwen3.5-4B_20pct/) | [step 250](adapters/Qwen3.5-4B_30pct/) | [step 750](adapters/Qwen3.5-4B_50pct/) |

每个目录均含对应 tokenizer、聊天模板及固定基础模型版本。DPO 加载沿用第 5 节的 `load_sft_model`，替换 adapter 和基础模型路径即可。导出脚本按原目录名自动选择新训练集和验证集，请保留目录名。

### 复现与核查

复算表格只需要 Python 标准库和仓库内预测。训练和评估需要对应基础模型。以下命令各自独立运行。

```bash
python scripts/check_refusal_results.py
python scripts/prepare_refusal_sft.py
python scripts/run_refusal_sft.py --model Qwen3.5-4B --refusal-pct 20 --prepare-only
CUDA_VISIBLE_DEVICES=0 python scripts/run_refusal_sft.py --model Qwen3.5-4B --refusal-pct 20
CUDA_VISIBLE_DEVICES=0 python scripts/run_refusal_sft.py --model Qwen3.5-4B --refusal-pct 20 --eval-only
CUDA_VISIBLE_DEVICES=0 python scripts/run_refusal_sft.py --model Qwen3.5-4B --untrained
python scripts/export_dpo_inputs.py --adapter adapters/Qwen3.5-4B_20pct \
  --split train --output dpo_data/qwen35_20pct_train.jsonl
```

`--refusal-pct` 可选 0、10、20、30、50。训练从基础模型开始，每组 3 轮，共 750 步，单卡 batch 2，梯度累积 4 次，学习率 1e-4，LoRA rank 16，种子 42。每轮按验证集 `joint_accuracy` 选择最佳权重。该指标对可回答题要求文本和起点同时精确匹配，表中综合正确率使用 `decision_accuracy`。评估命令 `--eval-only` 加载上表中的交接权重。新训练结果保存在 `outputs/refusal_sft_2000/train/`，每次重跑可用 `--output-dir` 指定新目录。

## 1. 早期实验与通用工具

下文的 `*_neutral_sft` 使用早期 4000 题训练集及旧版验证、测试标注。请分开比较两轮结果。第 6 节原始命令使用早期数据，本轮请使用上面的脚本。

```text
.
├── README.md
├── requirements.txt
├── model_sources.json            # 公开模型 ID、精确 revision、权重哈希
├── SHA256SUMS                    # 交接文件完整性校验
├── .gitattributes                # 全部 adapter_model.safetensors 使用 Git LFS
├── .gitignore
├── train_sft.py                  # SFT 训练、校验和评分
├── load_sft.py                   # 推理和可训练 adapter 的统一加载入口
├── baseline/                    # 原解析、评分、SQuAD 转换函数和测试集 JSONL
├── dataset/                     # train / validation / test，含来源声明
├── adapters/
│   ├── Qwen*_{00,10,20,30,50}pct/ # 拒答比例实验的 10 份权重
│   ├── Qwen2.5-3B-Instruct_neutral_sft/
│   └── Qwen3.5-4B_neutral_sft/
├── reports/                     # 参数、训练历史、最佳 checkpoint 信息、测试预测和评分
└── scripts/
    ├── prepare_refusal_sft.py   # 复建 20% 组并检查数据
    ├── run_refusal_sft.py       # 新版单组训练、微调前后评估
    ├── check_refusal_results.py # 复算两张表的 12 行指标
    ├── download_models.py       # 下载训练时使用的基础模型版本
    ├── export_dpo_inputs.py     # 导出 prompt + chosen，rejected 由 DPO 同学构造
    ├── verify_package.py        # 纯标准库校验文件和真实 LFS 权重
    ├── check_data.py            # 数据划分、标签位置和泄漏检查
    └── test_answer_matching.py  # 原有评分回归检查
```

| Adapter 目录（位于 `adapters/`） | 基础模型 | 权重大小 | 验证集选出的 checkpoint |
| --- | --- | --- | --- |
| `Qwen2.5-3B-Instruct_neutral_sft` | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 114.25 MiB | step 1000，joint_accuracy=0.430 |
| `Qwen3.5-4B_neutral_sft` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 123.91 MiB | step 1500，joint_accuracy=0.462 |

`adapter/` 来自原训练结束时恢复的最佳模型。Qwen2.5 的最佳模型在第 2 个 epoch，Qwen3.5 在第 3 个 epoch。两份权重保持原始字节；仅将 adapter 配置里的本地基础模型路径替换为公开模型 ID，并加入精确 revision。

每份 adapter 都包含 `adapter_model.safetensors`、`adapter_config.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`。它们要配套使用，不能交换两个模型的 adapter/tokenizer。

未打包基础模型、虚拟环境、下载缓存、optimizer/scheduler/RNG 状态、中间 checkpoint、临时日志和实验网页。可加载 SFT 结果开始新的 DPO 训练；不支持精确恢复原 SFT 的中途训练状态。

## 2. 克隆和校验完整仓库

安装 [Git LFS](https://git-lfs.com/) 后，按下面的命令下载全部 12 份权重并核对校验清单。按需下载部分目录时可跳过完整校验。

```bash
git lfs install
git clone https://github.com/gloriaa11/nlp.git
cd nlp
git lfs pull
python3 scripts/verify_package.py
```

校验通过后，权重是完整 safetensors 文件。如果只有一百多字节的文本指针，先解决 LFS 下载问题。校验用于确认完整交接包；后续自己编辑文件后出现 `CHANGED` 是正常的，应自行更新清单。

## 3. Python 环境与基础模型下载

建议 Linux、Python 3.10，以及支持 PyTorch 的 NVIDIA GPU。原 SFT 在单张 48 GB Quadro RTX 8000 上运行；这里不承诺其他显存容量可直接使用同样 batch size。DPO 显存开销取决于参考模型与训练实现。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# 如机器需要指定 CUDA wheel，请先安装匹配驱动的 PyTorch，再装以下依赖。
python -m pip install -r requirements.txt
python scripts/check_data.py
python scripts/test_answer_matching.py
```

依赖文件采用本机用于交接加载检查的 Transformers 5.17 / PEFT 0.21 系列；交接检查使用 PyTorch 2.5.1+cu121。如果之后要恢复完整 Trainer optimizer-state，需要 PyTorch >=2.6。原先两次训练使用的确切版本不同，均记录在 `reports/<模型>_neutral_sft/run_config.json` 的 `versions` 中。没有锁定 TRL，也没有附带已经完成的 DPO 训练脚本；由负责 DPO 的同学按自己的实现选择 TRL 版本。

只下载准备使用的一个模型即可：

```bash
python scripts/download_models.py --model Qwen2.5-3B-Instruct
# 或：
python scripts/download_models.py --model Qwen3.5-4B
# 两个都要：
python scripts/download_models.py --model all
```

下载到 `models/<模型名称>/`，已在 `.gitignore` 中排除。固定版本来自原始 Hugging Face 下载元数据：

| 基础模型 | revision |
| --- | --- |
| Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

`train_sft.py` 保留原始离线加载逻辑，因此训练/评估前必须下载到本地。`load_sft.py` 不传 `--base-model` 时可自动从 Hugging Face 下载对应 revision；传本地目录则直接使用本地文件。

## 4. 加载已训练模型进行推理

所有命令从仓库根目录运行。以下是自造的流程检查输入，不是性能评测：

```bash
CUDA_VISIBLE_DEVICES=0 python load_sft.py \
  --adapter adapters/Qwen2.5-3B-Instruct_neutral_sft \
  --base-model models/Qwen2.5-3B-Instruct \
  --context '小明于2024年5月1日抵达北京。' \
  --question '小明抵达哪里？'

CUDA_VISIBLE_DEVICES=0 python load_sft.py \
  --adapter adapters/Qwen3.5-4B_neutral_sft \
  --base-model models/Qwen3.5-4B \
  --context '小明于2024年5月1日抵达北京。' \
  --question '小明抵达哪里？'
```

默认设备为 `cuda:0`（即 `CUDA_VISIBLE_DEVICES` 指定的第一张卡）。可用 `--device cpu` 在 CPU 加载，但速度较慢且占用更多内存。

**Qwen3.5 使用 `Qwen3_5ForCausalLM` 加载文本部分。** 公开基础模型包含视觉组件，本项目训练的是文本模型；不要直接替换为多模态 ConditionalGeneration 类后挂载这份 adapter。`load_sft.py` 和 `train_sft.py` 已做模型类型分支处理。

## 5. 同学继续做 DPO 的接口

### 5.1 加载可训练的 SFT policy

```python
from load_sft import load_sft_model

policy, tokenizer = load_sft_model(
    "adapters/Qwen2.5-3B-Instruct_neutral_sft",
    base_model="models/Qwen2.5-3B-Instruct",
    device="cuda:0",
    is_trainable=True,
)
policy.print_trainable_parameters()
# policy 已加载 SFT 权重，仅 LoRA 参数可训练；tokenizer.padding_side 为 left。
# 将 policy/tokenizer 接入同学自己的 DPO 训练实现。
```

Qwen3.5 只需同时替换 adapter 与基础模型路径。`is_trainable=False`（默认）会冻结所有参数并切到 eval 模式，适合推理；训练时必须明确传 `True`。

DPO 的 reference 应按实验设计固定。本任务若比较“SFT 起点 → DPO 改进”，reference 应为**这一份 SFT 模型**。如果禁用 SFT LoRA，得到的是原始基础模型。不要无意中把它作为 SFT reference。TRL 各版本对 PEFT reference 的处理不同，请核对所用版本的 [DPOTrainer 文档](https://huggingface.co/docs/trl/dpo_trainer)，并在第一步验证 policy/reference 的初始化输出。

需要普通 Transformers 形式的 SFT reference 时，可以在本地把冻结的 SFT adapter 合并：

```python
from load_sft import load_sft_model

reference, tokenizer = load_sft_model(
    "adapters/Qwen2.5-3B-Instruct_neutral_sft",
    base_model="models/Qwen2.5-3B-Instruct",
    device="cpu",
    is_trainable=False,
)
reference = reference.merge_and_unload()
reference.requires_grad_(False)
reference.eval()
# 可在 DPO 进程中使用，或保存到忽略上传的目录：
reference.save_pretrained("merged_models/qwen25_sft", safe_serialization=True)
tokenizer.save_pretrained("merged_models/qwen25_sft")
```

这会生成数 GB 的合并模型，只按同学的训练实现需要执行。交接时不必先合并，也无需重新训练 SFT。这里提供加载与导出接口，未运行完整 DPO 训练。

### 5.2 数据与 prompt 约定

- 原数据为 SQuAD JSON：`context`、`question`、`answers[{text, answer_start}]`、`is_impossible`。
- train=4000、validation=500、test=500，每个划分可回答/不可回答各一半。数据之间按文章隔离，并有 id/context 等交集检查。
- SFT 只对 assistant completion 计算 loss；system/user prompt 的 label 是 `-100`。
- 输出 JSON 有五个字段：`decision`、`is_impossible`、`answer`、`answer_start`、`evidence`。拒答时为 `refuse / true / 空字符串 / -1 / 空字符串`。
- `answer_start` 是原 context 的 Python 字符下标，从 0 开始。不要裁剪或规范化 context 后继续沿用旧位置。
- prompt 与 SFT 保持一致：复用 `train_sft.prompt(row, tokenizer)`；使用 `enable_thinking=False`。Qwen3.5 非思考 assistant 前缀也由该函数产生。
- SFT target 选择最短合法参考答案，再按最靠前位置打破平局；证据截取规则见 `train_sft.target`。

导出用于构造偏好对的输入，无需下载基础模型权重，只需仓库内 tokenizer：

```bash
python scripts/export_dpo_inputs.py \
  --adapter adapters/Qwen2.5-3B-Instruct_neutral_sft \
  --split train --output dpo_data/qwen25_train_inputs.jsonl

python scripts/export_dpo_inputs.py \
  --adapter adapters/Qwen2.5-3B-Instruct_neutral_sft \
  --split validation --output dpo_data/qwen25_validation_inputs.jsonl
```

Qwen3.5 需用自己的 adapter 再导出，两个模型的序列化 prompt 不可混用。每行含 `id`、已应用 chat template 的 `prompt`、来自 gold 的 `chosen` JSON 字符串，以及原始问题和标签。**这些不是完整 DPO 数据：尚无 `rejected`。** 同学需生成/筛选负例并核查偏好。先划分再构造偏好对；test 仅用于最终评估，不能拿来造训练负例。

完整偏好对通常为字符串字段 `prompt/chosen/rejected`；`chosen/rejected` 只含 assistant 回复。导出的 prompt 已有完整 system/user/assistant 前缀，不能再套一次 chat template。导出 completion 没有手动拼 EOS；接入训练器时核对其 EOS 和截断策略。原 SFT 上限是 2048 tokens，DPO 的 rejected 也必须单独检查长度，避免截断资料后破坏字符标签。

## 6. 复现 SFT 与评估

先检查数据和 token 长度（只需基础模型 tokenizer，不使用 GPU）：

```bash
python train_sft.py --model models/Qwen2.5-3B-Instruct \
  --prepare-only --output-dir outputs/qwen25_prepare
```

复现原 Qwen2.5 训练参数：

```bash
CUDA_VISIBLE_DEVICES=0 python train_sft.py \
  --model models/Qwen2.5-3B-Instruct \
  --output-dir outputs/Qwen2.5-3B-Instruct_neutral_sft \
  --epochs 3 --batch-size 2 --gradient-accumulation-steps 4 \
  --eval-batch-size 8 --learning-rate 1e-4 \
  --lora-r 16 --max-length 2048 --max-new-tokens 384 --seed 42
```

Qwen3.5 使用同样超参数，替换 `--model` 和 `--output-dir` 即可。单卡、有效 batch size=8、LoRA alpha=32/dropout=0.05/target_modules=all-linear、cosine 学习率、warmup=总步数的 5%。每 epoch 做验证，按验证集 `joint_accuracy` 保存并恢复最佳模型，再做测试。不同软硬件版本可能使结果存在差异。

只评估已有 SFT adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python train_sft.py \
  --model models/Qwen2.5-3B-Instruct \
  --adapter adapters/Qwen2.5-3B-Instruct_neutral_sft \
  --eval-only --output-dir outputs/qwen25_sft_recheck --eval-batch-size 8
```

`--adapter` 在此脚本中仅用于 `--eval-only`；继续做 DPO 请使用第 5 节加载函数。原 `--resume-from-checkpoint` 需要完整 checkpoint，此包没有对应训练状态。

附带测试报告（固定 500 题）供接手后核对，未在打包时重跑全量测试：

| 模型 | answer_accuracy | unsupported_answer_rate | over_refusal_rate | joint_accuracy |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-3B SFT | 62.0% | 16.8% | 19.2% | 45.2% |
| Qwen3.5-4B SFT | 61.6% | 16.0% | 18.4% | 46.4% |

主答案正确率：对 answer 和参考答案做 NFKC、小写、去空白/标点归一化，预测 answer 包含任一非空参考答案即判对；只检查 answer 字段。位置相关指标独立评分：`joint_accuracy` 要求可回答题的答案文本和起点匹配同一条标注，不可回答题合法拒答。不要把这两个指标混用。证据支持率只是词面代理指标。

无需模型即可比较附带报告：

```bash
python train_sft.py --compare-runs \
  reports/Qwen2.5-3B-Instruct_neutral_sft reports/Qwen3.5-4B_neutral_sft \
  --output-dir outputs/sft_comparison
```

## 7. 溯源与交接验证

原代码、权重和报告来自 `hw` 项目。训练脚本、解析/评分/转换函数、数据和 adapter 权重原样复制；报告配置中的数据绝对路径改为仓库相对路径。新增加载、下载、数据导出、校验脚本。报告中历史 checkpoint 路径只用于溯源，路径对应的大文件未随包提供。

数据来源及现有使用声明见 [dataset/README.md](dataset/README.md)；保留原声明，不为第三方数据另行添加再分发授权。基础模型遵守各自模型页面的条款。

两轮交接的验证范围和结果见 [VALIDATION.md](VALIDATION.md)。
