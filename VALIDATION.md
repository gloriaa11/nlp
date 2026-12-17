# 交接检查记录

## 2026-12-17 拒答比例实验

- 对两个模型的 8 份 LoRA，逐一比较交接权重、训练导出权重和验证集最佳检查点的 SHA-256，三者一致。每份均使用对应本地基础模型和交接 tokenizer 在 GPU 上成功加载，单条样本的前向计算得到有限 loss。
- 已检查四组各 2000 道训练题的类别数、答案起点、题目唯一性，以及各组与验证集、测试集的 ID、问题和正文交集。20% 组按种子 42 复建，文件与训练时一致。
- 用打包的 10 份预测重新解析原始输出，复算新版测试集各项指标，与 metrics.json 及 README 两表一致。运行 `python scripts/check_refusal_results.py` 即可复核，无需 GPU。
- 对 Qwen2.5 的 0% 组和 Qwen3.5 的 20% 组运行数据预处理，统计与训练记录一致。两者均导出 2000 条 DPO 训练输入，另核对 Qwen3.5 的 30% 组导出 200 条验证输入。导出内容不含 rejected。
- 原有 4 个评分回归测试通过。本次交接未重训模型。生成未微调对照时每个模型复用 477 条同输入预测并补跑 23 条变更输入。训练环境版本见各组 run_config.json。

## 2026-12-08 早期两份 LoRA

检查日期：2026-12-08（UTC）。结构化记录见 [reports/handoff_validation.json](reports/handoff_validation.json)。

使用 Python 3.10.19、PyTorch 2.5.1+cu121、Transformers 5.17.0、PEFT 0.21.3、huggingface-hub 1.33.0、Accelerate 1.12.0，以及 Quadro RTX 8000。检查使用已有环境和本地基础模型，没有重新下载或重新安装依赖。

已完成：

- 原核心训练/解析/评分/转换代码逐字节一致。
- 两份 adapter 权重的 SHA256 同时匹配原 `adapter/` 和各自最佳 checkpoint。
- train=4000、validation=500、test=500；各类比例、答案字符位置、题号唯一性和划分隔离检查通过。
- 原有 4 项答案匹配回归测试通过。
- 两套模型对全部训练/验证数据完成 `--prepare-only`，最大 token 长度与原训练记录一致：Qwen2.5 为 1026/597，Qwen3.5 为 965/574。
- 每个模型导出 4000 条 DPO 输入，逐条确认 prompt 与基础 tokenizer/保存的 tokenizer 模板一致，chosen 与原 SFT target 一致。抽样核对两种 tokenizer 的 token ID 一致。未虚构 rejected。
- 使用包内预测文件重新计算全部测试指标，与附带报告一致；报告比较命令正常输出。
- 两套模型均通过真实基础模型 + adapter 加载、短文本生成、completion loss 和 LoRA 反向传播检查。只有 LoRA 参数可训练；梯度有限且存在非零梯度；未执行 optimizer step，也未保存修改后的模型。
- `.gitattributes` 对两份权重的 filter 均为 `lfs`。

| 检查项 | Qwen2.5-3B | Qwen3.5-4B |
| --- | ---: | ---: |
| 可训练 LoRA 参数量 | 29,933,568 | 32,464,896 |
| 权重加载 | 通过 | 通过 |
| 短文本生成及五字段 JSON 格式 | 通过 | 通过 |
| 有限、非零 LoRA 梯度 | 通过 | 通过 |

单个自造输入的生成/梯度检查用于验证交接代码可以工作，不代表性能评估或 DPO 训练成功。单样本显存峰值不能用于推断完整 SFT/DPO 的最低显存需求。

没有执行全量 SFT 重训、全量测试生成、DPO 训练或合并模型导出。以上记录对应本地打包检查，远程 GitHub 发布不属于这份检查记录。上传及克隆机器需先安装 Git LFS。线上下载脚本使用原下载元数据中的固定 revision，本次检查复用了已有本地权重。

首次收到交接包后可运行 `python scripts/verify_package.py`，验证所有清单文件及真实 adapter 内容；修改代码后应自行维护校验清单。
