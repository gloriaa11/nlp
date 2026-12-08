---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- lora
---

# Qwen2.5-3B-Instruct 中文资料问答 SFT adapter

对应基础模型：[Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)。基础模型 revision：`aa8e72537993ba99e69dfaafa59ed015b17504d1`。

从 `outputs/Qwen2.5-3B-Instruct_neutral_sft/adapter` 导出，训练结束时已恢复验证集 joint_accuracy 最佳 checkpoint（`checkpoint-1000`）。LoRA r=16、alpha=32、dropout=0.05、all-linear；4000 条样本训练 3 epochs。

此目录包含真实训练权重、adapter 配置以及训练时保存的 tokenizer/chat template。
`adapter_config.json` 中基础模型路径已改为公开模型 ID，并记录下载 revision；权重未修改。

加载请使用仓库根目录 `load_sft.py`，完整说明见根目录 README。
Qwen3.5 只加载文本 `Qwen3_5ForCausalLM`；本 adapter 不包含视觉编码器训练。

基础模型和数据沿用各自来源的使用条款；数据来源见 `dataset/README.md`。
