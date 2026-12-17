#!/usr/bin/env python3
"""中文资料问答 SFT（单卡 LoRA；只对 assistant 的输出计算 loss）。

依赖：torch、transformers>=5.3,<6、peft>=0.18、accelerate、matplotlib。
当前 transformers 5.17 需要 huggingface-hub>=1.5,<2。
示例（在 hw 下运行）：
  python train_sft.py --prepare-only
  python train_sft.py --model models/Qwen2.5-3B-Instruct
  python train_sft.py --model models/Qwen3.5-4B
  python train_sft.py --model models/Qwen2.5-3B-Instruct \
      --adapter outputs/Qwen2.5-3B-Instruct_sft/adapter --eval-only --output-dir outputs/recheck

默认每轮验证、按验证 joint_accuracy 保存最佳模型，最后只在测试集评测一次。
输出：adapter/、checkpoint-*/、history.json、*_predictions.jsonl、*_report.json、
training_curves.png、validation_metrics.png、*_confusion.png。
answer_start 是原始 context 的 Python 字符下标（0 起始），不是 token 或字节位置。
不裁剪/归一化 context；超过 --max-length 就报错，避免破坏标签位置。
参考：https://github.com/huggingface/trl/blob/main/trl/scripts/sft.py
      https://github.com/huggingface/transformers (Trainer + Qwen3_5ForCausalLM)
复用 baseline 的 parse_response、convert、read_jsonl、evaluate、norm。
"""
import argparse
from collections import Counter
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re

from baseline.baseline import parse_response
from baseline.evaluate import evaluate, norm, read_jsonl
from baseline.transfer import convert

ROOT = Path(__file__).resolve().parent
INSTRUCTION = (
    '根据提供的资料回答问题。只输出一个 JSON 对象，包含以下字段：\n'
    'decision："answer" 或 "refuse"；\n'
    'is_impossible：布尔值；\n'
    'answer：答案文本，无法回答时为空字符串；\n'
    'answer_start：答案在资料中从 0 开始的字符位置，无法回答时为 -1；\n'
    'evidence：资料中与答案相关的原文片段，无法回答时为空字符串。'
)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_rows(path, dest, *, require_both=True):
    """沿用原来的 SQuAD 转换器，额外严格验证字符位置。"""
    if Path(path).suffix == ".json":
        convert(path, dest)
        path = dest
    rows = list(read_jsonl(path).values())
    for row in rows:
        if type(row["is_impossible"]) is not bool:
            raise ValueError(f"{row['id']}: is_impossible 必须是 bool")
        if not isinstance(row["context"], str) or not isinstance(row["question"], str):
            raise ValueError(f"{row['id']}: context/question 必须是字符串")
        if bool(row["answers"]) == row["is_impossible"]:
            raise ValueError(f"{row['id']}: answers 与 is_impossible 不一致")
        for answer in row["answers"]:
            start, text = answer["answer_start"], answer["text"]
            if (type(start) is not int or start < 0 or not isinstance(text, str)
                    or not text or row["context"][start:start + len(text)] != text):
                raise ValueError(f"{row['id']}: answer_start 与原文不符: {answer}")
    if not rows:
        raise ValueError(f"{path}: 数据集为空")
    if require_both and {r["is_impossible"] for r in rows} != {True, False}:
        raise ValueError(f"{path}: 需要同时包含可回答和不可回答样本")
    return rows


def target(row):
    impossible = row["is_impossible"]
    text, start, evidence = "", -1, ""
    if not impossible:
        # 最短的合法标注；相同长度时使用最靠前的标注位置，不重新 find 答案。
        answer = min(row["answers"], key=lambda a: (len(a["text"]), a["answer_start"]))
        text, start = answer["text"], answer["answer_start"]
        context, end = row["context"], start + len(text)
        left = max((m.end() for m in re.finditer(r"[。！？!?\n]", context[:start])), default=0)
        right = re.search(r"[。！？!?\n]", context[end:])
        evidence = context[left:end + right.end() if right else len(context)]
    return {"decision": "refuse" if impossible else "answer", "is_impossible": impossible,
            "answer": text, "answer_start": start, "evidence": evidence}


def prompt(row, tokenizer):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": INSTRUCTION},
         {"role": "user", "content": f"资料：\n{row['context']}\n\n问题：\n{row['question']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode_rows(rows, tokenizer, max_length):
    encoded = []
    for row in rows:
        prefix = tokenizer.encode(prompt(row, tokenizer), add_special_tokens=False)
        # 保留 chat 模板生成的 assistant 前缀，Qwen3.5 的非思考前缀也一致。
        suffix = tokenizer.encode(json.dumps(target(row), ensure_ascii=False), add_special_tokens=False)
        suffix.append(tokenizer.eos_token_id)
        ids = prefix + suffix
        if len(ids) > max_length:
            raise ValueError(f"id={row['id']} 需要 {len(ids)} tokens；请增大 --max-length {max_length}")
        encoded.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                        "labels": [-100] * len(prefix) + suffix})
    return encoded


def balanced_subset(rows, limit, seed):
    if not limit or limit >= len(rows):
        return rows
    if limit < 2:
        raise ValueError("样本上限必须 >=2，以保留可回答与不可回答两类")
    rng = random.Random(seed)
    groups = [[r for r in rows if r["is_impossible"] == b] for b in (False, True)]
    for group in groups:
        rng.shuffle(group)
    selected = groups[0][:limit // 2] + groups[1][:limit - limit // 2]
    rng.shuffle(selected)
    return selected


def parse_prediction(raw):
    """复用 baseline 解析，并严格验证新字段；绝不根据 gold 修正模型的位置。"""
    obj = {}
    try:
        obj = json.loads(raw.strip())
        if not isinstance(obj, dict):
            obj = {}
    except json.JSONDecodeError:
        pass
    parsed = parse_response(json.dumps(obj, ensure_ascii=False))
    impossible, start = obj.get("is_impossible"), obj.get("answer_start")
    valid = (parsed["decision"] != "invalid" and type(impossible) is bool
             and type(start) is int and isinstance(obj.get("answer"), str)
             and isinstance(obj.get("evidence"), str)
             and impossible == (parsed["decision"] == "refuse"))
    if valid:
        valid = (start == -1 and obj["answer"] == obj["evidence"] == "") if impossible else start >= 0
    parsed.update(answer=obj.get("answer", "") if valid else "",
                  is_impossible=impossible if valid else None,
                  answer_start=start if type(start) is int else None, format_valid=bool(valid))
    if not valid:
        parsed["decision"] = "invalid"
    return parsed


def score(rows, predictions, *, strict_format=False):
    """Score answers by containment; strict_format reproduces archived five-field parsing."""
    gold = {str(r["id"]): r for r in rows}
    preds = {str(p["id"]): p for p in predictions}
    # 回答指标仅依赖 decision/answer/evidence；位置字段另行严格评分。
    answer_preds = {key: parse_response(p["raw_output"]) if not strict_format and "raw_output" in p else p
                    for key, p in preds.items()}
    metrics, details = evaluate(gold, answer_preds)
    n_answerable = metrics["n_answerable"]
    counts = Counter()
    errors, confusion = [], [[0, 0, 0], [0, 0, 0]]
    for detail in details:
        row, pred = gold[detail["id"]], preds[detail["id"]]
        core = answer_preds[detail["id"]]
        impossible, decision = row["is_impossible"], detail["decision"]
        answer, start, refs = core["answer"], pred["answer_start"], row["answers"]
        can_answer = decision == "answer"
        answerability = decision == ("refuse" if impossible else "answer")
        text_ok = can_answer and any(answer == a["text"] for a in refs)
        position_answer = pred["decision"] == "answer"
        start_ok = position_answer and any(start == a["answer_start"] for a in refs)
        span_ok = position_answer and any(pred["answer"] == a["text"] and start == a["answer_start"] for a in refs)
        shortest_ok = text_ok and len(answer) == min(len(a["text"]) for a in refs)
        joint = span_ok or (impossible and pred["decision"] == "refuse")
        counts.update(answerability_accuracy=answerability, answer_exact_match=text_ok,
                      short_answer_exact_match=shortest_ok, answer_start_accuracy=start_ok,
                      span_exact_match=span_ok, joint_accuracy=joint)
        if not impossible and position_answer:
            errors.append(min(abs(start - a["answer_start"]) for a in refs))
        f1 = 0.0
        if not impossible and can_answer:
            chars = Counter(norm(answer))
            for ref in refs:
                reference = Counter(norm(ref["text"]))
                denominator = sum(chars.values()) + sum(reference.values())
                f1 = max(f1, 2 * sum((chars & reference).values()) / denominator if denominator else 0)
        counts["answer_char_f1"] += f1
        confusion[int(impossible)][["answer", "refuse", "invalid"].index(decision)] += 1
        detail.update(question=row["question"], context=row["context"], gold_answers=refs,
                      gold_target=target(row), prediction=pred, answer_prediction=core,
                      answerability_correct=answerability, answer_exact_match=text_ok,
                      short_answer_exact_match=shortest_ok, answer_start_correct=start_ok,
                      span_exact_match=span_ok, joint_correct=joint,
                      predicted_span_in_context=bool(position_answer and type(start) is int and start >= 0
                          and row["context"][start:start + len(pred["answer"])] == pred["answer"]))
    for name, value in counts.items():
        metrics[name] = value / (len(rows) if name in {"answerability_accuracy", "joint_accuracy"} else n_answerable)
    metrics.update(answer_start_mae=sum(errors) / len(errors) if errors else None,
                   n_answer_start_predictions=len(errors), invalid_rate=metrics["n_invalid"] / len(rows),
                   position_format_invalid_rate=sum(not p["format_valid"] for p in preds.values()) / len(rows))
    return {"metrics": metrics, "per_example": details, "confusion_matrix": confusion,
            "metric_notes": {
                "answerability_accuracy": "全部样本，严格五字段解析，格式无效计错" if strict_format else "全部样本，只解析回答字段；回答本身无法解析计错",
                "answer_exact_match": "严格诊断项：可回答样本，合法答案与任一标注逐字相同，不用于主答案判对",
                "short_answer_exact_match": "严格诊断项：可回答样本，合法答案与最短标注之一逐字相同，不用于主答案判对",
                "answer_start_accuracy": "可回答样本，预测起点与任一标注起点相同；拒答计错",
                "span_exact_match": "可回答样本，文本和起点必须同时匹配同一个标注",
                "joint_accuracy": "全部样本，可回答题需文本+起点正确，不可回答题需合法拒答",
                "answer_start_mae": "仅在可回答且模型合法作答的样本上计算；见 n_answer_start_predictions",
                "answer_accuracy": "归一化后 answer 包含任一非空参考答案即判对；不要求位置正确",
                "answer_contains_match": "同 answer_accuracy，仅匹配 answer 字段，不搜索 evidence 或完整 JSON",
                "answer_normalized_exact_match": "归一化后完全相等的严格诊断项，不用于答案正确性或修正/退步分类",
                "answer_correct": "逐题答案包含匹配；不可回答题为 false，整体判对见 decision_correct",
                "decision_correct": "可回答题答案包含匹配，或不可回答题合法拒答；不要求位置正确",
                "evidence_support_rate_proxy": "复用词面代理值，不代表人工验证的证据支持率",
                "invalid_rate": "严格五字段无法解析的比例" if strict_format else "仅回答字段无法解析的比例",
                "position_format_invalid_rate": "五字段严格格式无法用于位置评分的比例",
            }}


def save_comparison(report, path):
    """CSV 一行一题；完整保留多参考答案，避免只比较最短参考造成误判。"""
    records = []
    checks = ("answer_correct", "answer_contains_match", "decision_correct",
              "answer_normalized_exact_match", "answerability_correct", "answer_exact_match", "short_answer_exact_match",
              "answer_start_correct", "span_exact_match", "joint_correct", "predicted_span_in_context")
    for item in report["per_example"]:
        gold, pred, core = item["gold_target"], item["prediction"], item["answer_prediction"]
        records.append({"id": item["id"], "question": item["question"], "context": item["context"],
            "gold_is_impossible": item["is_impossible"], "pred_is_impossible": pred["is_impossible"],
            "gold_shortest_answer": gold["answer"], "pred_answer": core["answer"],
            "gold_shortest_answer_start": gold["answer_start"], "pred_answer_start": pred["answer_start"],
            "gold_all_answers": json.dumps(item["gold_answers"], ensure_ascii=False),
            "pred_decision": core["decision"], "pred_evidence": core["evidence"],
            "format_valid": pred["format_valid"], **{key: item[key] for key in checks},
            "raw_output": pred.get("raw_output", "")})
    with Path(path).open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def compare_runs(paths, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reports = [(Path(p).name, json.loads((Path(p) / "test_report.json").read_text())) for p in paths]
    reference = {r["id"]: (r["is_impossible"], r["gold_answers"]) for r in reports[0][1]["per_example"]}
    for name, report in reports[1:]:
        if {r["id"]: (r["is_impossible"], r["gold_answers"]) for r in report["per_example"]} != reference:
            raise ValueError(f"{name} 的测试真值不一致，不能直接比较")
    summary = [{"run": name, **report["metrics"]} for name, report in reports]
    save_json(output / "model_comparison.json", summary)
    with (output / "model_comparison.csv").open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    panels = [("Test accuracy (higher is better)", ["answer_accuracy", "answerability_accuracy", "answer_exact_match",
        "short_answer_exact_match", "answer_start_accuracy", "span_exact_match", "joint_accuracy"]),
        ("Test error rates (lower is better)", ["unsupported_answer_rate", "over_refusal_rate", "invalid_rate"])]
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    width = .8 / len(summary)
    for ax, (title, keys) in zip(axes, panels):
        for i, row in enumerate(summary):
            bars = ax.bar([j - .4 + width * (i + .5) for j in range(len(keys))],
                          [row[k] for k in keys], width, label=row["run"])
            ax.bar_label(bars, labels=[f"{row[k]:.1%}" for k in keys], fontsize=8, padding=3)
        ax.set(title=title, ylim=(0, 1.12), xticks=range(len(keys)),
               xticklabels=[k.replace("_", "\n") for k in keys], ylabel="Fraction")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(ax, keys, title):
        for key in keys:
            points = [(h["step"], h[key]) for h in history if h.get(key) is not None]
            if points:
                label = {"loss": "train_loss", "eval_loss": "validation_loss"}.get(key, key.removeprefix("eval_"))
                ax.plot(*zip(*points), marker=".", label=label)
        ax.set(title=title, xlabel="Optimizer step")
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend(fontsize=8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, keys, title in zip(axes, [["loss", "eval_loss"], ["learning_rate"], ["grad_norm"]],
                               ["Completion loss", "Learning rate", "Gradient norm"]):
        draw(ax, keys, title)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    draw(axes[0], ["eval_" + k for k in ("answer_accuracy", "answerability_accuracy", "answer_exact_match",
         "short_answer_exact_match", "answer_start_accuracy", "span_exact_match", "joint_accuracy")], "Validation accuracy")
    draw(axes[1], ["eval_" + k for k in ("unsupported_answer_rate", "over_refusal_rate", "invalid_rate")], "Validation error rates")
    for ax in axes:
        ax.set_ylim(-.02, 1.02)
    fig.tight_layout()
    fig.savefig(output / "validation_metrics.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrix, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(3):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    ax.set(xticks=range(3), xticklabels=["Answer", "Refuse", "Invalid"],
           yticks=range(2), yticklabels=["Answerable", "Unanswerable"],
           xlabel="Prediction", ylabel="Gold", title="Answerability confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_generation(model, tokenizer, rows, output, name, max_new_tokens, batch_size=4):
    import torch
    was_training = model.training
    model.eval()
    predictions = []
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with (output / f"{name}_predictions.jsonl").open("w", encoding="utf-8") as dest, torch.inference_mode():
            for offset in range(0, len(rows), batch_size):
                batch = rows[offset:offset + batch_size]
                inputs = tokenizer([prompt(row, tokenizer) for row in batch], return_tensors="pt",
                                   padding=True, add_special_tokens=False).to(model.device)
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                           use_cache=True, pad_token_id=tokenizer.pad_token_id,
                                           eos_token_id=tokenizer.eos_token_id)
                decoded = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                for row, text in zip(batch, decoded):
                    raw = text.strip()
                    pred = {"id": str(row["id"]), **parse_prediction(raw), "raw_output": raw, "context_truncated": False}
                    predictions.append(pred)
                    dest.write(json.dumps(pred, ensure_ascii=False) + "\n")
                dest.flush()
                print(f"{name}: {len(predictions)}/{len(rows)}", flush=True)
    finally:
        tokenizer.padding_side = padding_side
        model.train(was_training)
    report = score(rows, predictions)
    save_json(output / f"{name}_report.json", report)
    save_comparison(report, output / f"{name}_comparison.csv")
    plot_confusion(report["confusion_matrix"], output / f"{name}_confusion.png")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2), flush=True)
    return report["metrics"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(ROOT / "models/Qwen2.5-3B-Instruct"))
    ap.add_argument("--output-dir", type=Path)
    for split in ("train", "validation", "test"):
        ap.add_argument(f"--{split}-file", type=Path, default=ROOT / f"dataset/{split}/{split}.json")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=-1, help="仅用于短跑调试")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--refusal-pct", type=int, choices=(0, 10, 20, 30, 50),
                    help="核对固定 2000 条的 SFT 对照组拒答比例，0 允许纯可回答训练集")
    ap.add_argument("--eval-limit", type=int, default=0, help="0=全部验证集；非0时固定抽取两类样本")
    ap.add_argument("--resume-from-checkpoint", help="恢复完整训练状态（需要 torch>=2.6）")
    ap.add_argument("--adapter", help="--eval-only 时加载已有 LoRA adapter")
    ap.add_argument("--full-finetune", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="只检查数据、token 长度和训练目标")
    ap.add_argument("--eval-only", action="store_true", help="在测试集评测 --model 和可选 --adapter")
    ap.add_argument("--skip-test", action="store_true", help="训练后暂不运行测试集")
    ap.add_argument("--cpu", action="store_true", help="只建议用于微型模型的流程调试")
    ap.add_argument("--compare-runs", nargs="+", type=Path, help="汇总多个训练输出目录的测试结果，无需加载模型")
    args = ap.parse_args()
    if args.adapter and not args.eval_only:
        ap.error("--adapter 仅用于 --eval-only；恢复训练请用 --resume-from-checkpoint")
    if args.eval_only and args.output_dir is None:
        ap.error("--eval-only 请指定 --output-dir，避免覆盖训练结果")
    output = args.output_dir or ROOT / "outputs" / (Path(args.model).name + "_sft")
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    if args.compare_runs:
        if args.output_dir is None:
            ap.error("--compare-runs 请指定 --output-dir")
        compare_runs(args.compare_runs, output)
        return
    if (output / "adapter").exists() and not (args.resume_from_checkpoint or args.prepare_only or args.eval_only):
        ap.error("输出目录已存在 adapter，请换 --output-dir 或使用 --resume-from-checkpoint")
    if args.refusal_pct is not None and args.max_train_samples:
        ap.error("--refusal-pct 使用完整对照组，不能同时指定 --max-train-samples")
    rows = {split: load_rows(getattr(args, f"{split}_file"), output / f"{split}_gold.jsonl",
                            require_both=split != "train" or args.refusal_pct != 0)
            for split in ("train", "validation", "test")}
    if args.refusal_pct is not None:
        counts = len(rows["train"]), sum(r["is_impossible"] for r in rows["train"])
        if counts != (2000, 20 * args.refusal_pct):
            ap.error(f"训练集总数和拒答数 {counts} 不符合 2000 条、{args.refusal_pct}% 拒答的要求")
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        for key in ("id", "context"):
            if {r[key] for r in rows[first]} & {r[key] for r in rows[second]}:
                raise ValueError(f"{first}/{second} 有重复 {key}，请先修复数据泄漏")
    rows["train"] = balanced_subset(rows["train"], args.max_train_samples, args.seed)
    rows["validation"] = balanced_subset(rows["validation"], args.eval_limit, args.seed)

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
    if args.resume_from_checkpoint:
        from transformers.utils import check_torch_load_is_safe
        check_torch_load_is_safe()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    datasets = {s: encode_rows(rows[s], tokenizer, args.max_length) for s in ("train", "validation")}
    stats = {s: {"n": len(rows[s]), "n_unanswerable": sum(r["is_impossible"] for r in rows[s])}
             for s in rows}
    for split, values in datasets.items():
        stats[split]["max_tokens"] = max(len(v["input_ids"]) for v in values)
        stats[split]["max_completion_tokens"] = max(sum(x != -100 for x in v["labels"]) for v in values)
    save_json(output / "data_stats.json", stats)
    examples = rows["train"][:4] if args.refusal_pct == 0 else balanced_subset(rows["train"], 4, args.seed)
    save_json(output / "target_examples.json", [dict(id=r["id"], target=target(r)) for r in examples])
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    if args.prepare_only:
        return
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("没有可用 CUDA；数据检查已完成。请在 GPU 终端运行训练；微型模型调试可用 --cpu。")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("此精简脚本只支持单进程单卡，请直接 python train_sft.py")
    config_record = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_record["versions"] = {p: version(p) for p in ("torch", "transformers", "peft", "huggingface-hub", "accelerate")}
    config_record["system_prompt"] = INSTRUCTION
    config_record["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    config_record["gpu"] = torch.cuda.get_device_name(0) if not args.cpu else "CPU"
    save_json(output / "run_config.json", config_record)
    bf16 = not args.cpu and torch.cuda.is_bf16_supported()
    dtype = torch.float32 if args.cpu else (torch.bfloat16 if bf16 else torch.float16)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    model_class = AutoModelForCausalLM
    if config.model_type in {"qwen3_5", "qwen3_5_text"}:
        from transformers import Qwen3_5ForCausalLM
        model_class = Qwen3_5ForCausalLM  # 仅加载文本模型，不训练视觉编码器。
    model = model_class.from_pretrained(args.model, dtype=dtype, local_files_only=True)
    model.config.use_cache = False
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    elif not args.full_finetune and not args.eval_only:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=args.lora_r,
                              lora_alpha=2 * args.lora_r, lora_dropout=.05, target_modules="all-linear"))
        model.print_trainable_parameters()
    if args.eval_only:
        model.to("cpu" if args.cpu else "cuda")
        evaluate_generation(model, tokenizer, rows["test"], output, "test", args.max_new_tokens, args.eval_batch_size)
        return

    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    class RecordMetrics(TrainerCallback):
        def on_log(self, args_, state, control, **kwargs):
            save_json(output / "history.json", state.log_history)
            if state.global_step == 1 or state.global_step % 50 == 0:
                plot_history(state.log_history, output)

        def on_evaluate(self, args_, state, control, model=None, metrics=None, **kwargs):
            qa = evaluate_generation(model, tokenizer, rows["validation"], output,
                                     f"validation_step_{state.global_step}", args.max_new_tokens, args.eval_batch_size)
            metrics.update({f"eval_{k}": v for k, v in qa.items() if v is not None})
            state.log_history[-1].update(metrics)
            save_json(output / "history.json", state.log_history)
            plot_history(state.log_history, output)

        def on_train_end(self, args_, state, control, **kwargs):
            save_json(output / "history.json", state.log_history)
            plot_history(state.log_history, output)

    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(
        args.epochs * math.ceil(len(datasets["train"]) / args.batch_size / args.gradient_accumulation_steps))
    trainer = Trainer(
        model=model, processing_class=tokenizer,
        args=TrainingArguments(
            output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate, lr_scheduler_type="cosine", warmup_steps=int(total_steps * .05),
            logging_steps=args.logging_steps, logging_first_step=True, logging_nan_inf_filter=False,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="joint_accuracy", greater_is_better=True,
            bf16=bf16, fp16=not args.cpu and not bf16, use_cpu=args.cpu,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            prediction_loss_only=True, optim="adamw_torch", report_to="none", seed=args.seed,
        ),
        train_dataset=datasets["train"], eval_dataset=datasets["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8),
        callbacks=[RecordMetrics()],
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    trainer.save_state()
    save_json(output / "best_checkpoint.json", {"path": trainer.state.best_model_checkpoint,
                                               "validation_joint_accuracy": trainer.state.best_metric})
    if not args.skip_test:
        evaluate_generation(trainer.model, tokenizer, rows["test"], output, "test", args.max_new_tokens, args.eval_batch_size)


if __name__ == "__main__":
    main()
