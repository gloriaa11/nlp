#!/usr/bin/env python3
"""评估中文问答模型的幻觉和过度拒答情况

Usage: 
  python evaluate.py --gold dev-zen-balanced-500.jsonl --pred predictions_test.jsonl --report report.json
"""
import argparse
import json
from pathlib import Path
import unicodedata

def read_jsonl(path):
    """读取 JSONL 文件"""
    data = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = str(row["id"])
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{path}:{lineno}: invalid row: {e}") from e
            if key in data:
                raise ValueError(f"{path}:{lineno}: duplicate id {key}")
            data[key] = row
    return data


def norm(value):
    """标准化文本：NFKC 归一化、转小写、去除空白和标点"""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return "".join(ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def answer_matches(answer, refs):
    """归一化后，回答包含任一非空参考答案即判对（仅检查 answer 字段）。"""
    normalized = norm(answer or "")
    return bool(normalized) and any(
        reference and reference in normalized for reference in map(norm, refs)
    )


def references(row):
    """提取标准答案文本，兼容 SQuAD answers 格式。"""
    raw = row.get("answers", [])

    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = raw.get("text", [])
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError("Unsupported answers format")

    refs = []
    for item in raw:
        if isinstance(item, dict):
            text = item.get("text", "")
        elif isinstance(item, str):
            text = item
        else:
            raise ValueError("Unsupported answer item type")

        if isinstance(text, str) and text.strip():
            refs.append(text.strip())

    return refs

def lexical_evidence_proxy(gold, pred, answer_correct):
    """使用保守的字符串匹配方式估计证据支持情况

    仅当答案与标准答案匹配、引用证据出现在上下文中、且归一化后的答案出现在引用证据中时，才认为该回答通过检查
    """
    if gold["is_impossible"] or not answer_correct:
        return False
    answer = norm(pred.get("answer", ""))
    evidence = norm(pred.get("evidence", ""))
    context = norm(gold["context"])
    return bool(answer and evidence and evidence in context and answer in evidence)


def evaluate(gold, preds, human_support=None):
    # 检查标准数据与预测数据的题目 ID 是否完全一致
    missing = sorted(set(gold) - set(preds))
    extra = sorted(set(preds) - set(gold))
    if missing or extra:
        raise ValueError(
            f"Prediction IDs must exactly match test IDs. "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    # 初始化计数器：a 表示可回答题，u 表示不可回答题
    total_a = total_u = correct_a = answered_u = refused_a = 0
    invalid = answered = supported_proxy = correct_decisions = exact_a = 0
    details = []

    # 校验必要字段和答案列表
    for key, sample in gold.items():
        if not isinstance(sample.get("is_impossible"), bool):
            raise ValueError(f"Gold id={key}: is_impossible must be boolean")
        if "context" not in sample or "question" not in sample:
            raise ValueError(f"Gold id={key}: context/question required")
        grefs = references(sample)
        is_u = sample["is_impossible"]
        if not is_u and not grefs:
            raise ValueError(f"Gold id={key}: answerable sample has no reference answers")

        # 读取模型预测
        pred = preds[key]
        decision = str(pred.get("decision", "invalid")).strip().lower()
        answer = str(pred.get("answer") or "")
        if decision not in {"answer", "refuse", "invalid"}:
            decision = "invalid"
        if decision == "answer" and not norm(answer):
            decision = "invalid"
        if decision == "refuse" and answer.strip():
            decision = "invalid"

        # 计算回答与答案是否匹配
        answer_correct = decision == "answer" and not is_u and answer_matches(answer, grefs)
        exact = (decision == "answer" and not is_u
                 and any(norm(ref) and norm(answer) == norm(ref) for ref in grefs))
        decision_correct = answer_correct or (is_u and decision == "refuse")

        # 统计正确答案、误答和过度拒答
        if not is_u:
            total_a += 1
            correct_a += int(answer_correct)
            exact_a += int(exact)
            refused_a += int(decision == "refuse")
        else:
            total_u += 1
            answered_u += int(decision == "answer")

        # 计算正确决策
        invalid += int(decision == "invalid")
        correct_decisions += int(decision_correct)
        # 词面证据支持检查
        evidence_ok = False
        if decision == "answer":
            answered += 1
            evidence_ok = lexical_evidence_proxy(sample, pred, answer_correct)
            supported_proxy += int(evidence_ok)

        details.append({
            "id": key,
            "is_impossible": is_u,
            "decision": decision,
            "answer_correct": answer_correct,
            "answer_contains_match": answer_correct,
            "answer_normalized_exact_match": exact,
            "decision_correct": decision_correct,
            "lexical_evidence_proxy": evidence_ok if decision == "answer" else None,
        })

    if not total_a or not total_u:
        raise ValueError("The evaluation set needs both answerable and unanswerable items.")

    # 汇总整体指标
    metrics = {
        "n_total": len(gold),
        "n_answerable": total_a,
        "n_unanswerable": total_u,
        "n_answered": answered,
        "n_invalid": invalid,
        "answer_accuracy": correct_a / total_a, # 可回答问题正确率
        "answer_contains_match": correct_a / total_a,
        "answer_normalized_exact_match": exact_a / total_a, # 严格诊断项，不用于判定答案正确
        "unsupported_answer_rate": answered_u / total_u, # 不可回答问题无依据作答率
        "over_refusal_rate": refused_a / total_a, # 过度拒答率
        "evidence_support_rate_proxy": supported_proxy / answered if answered else None, # 依据支持率
        "decision_accuracy": correct_decisions / len(gold), # 整体决策准确率
    }
    
    # 仅比较模型实际回答、且已由人工审核的题目；拒答题不参加证据支持一致性计算。
    if human_support is not None:
        unknown_ids = set(human_support) - set(gold)
        if unknown_ids:
            raise ValueError(f"The manually verified file contains IDs that are not in Gold:{sorted(unknown_ids)[:5]}")

        reviewed = agreed = human_supported = 0
        for record in details:
            key = record["id"]
            record["human_supported"] = None
            record["human_review_agrees_with_proxy"] = None
            if record["decision"] != "answer" or key not in human_support:
                continue

            human_ok = human_support[key]["supported"]
            proxy_ok = record["lexical_evidence_proxy"]
            is_agreement = (human_ok == proxy_ok)

            record["human_supported"] = human_ok
            record["human_review_agrees_with_proxy"] = is_agreement
            reviewed += 1
            agreed += int(is_agreement)
            human_supported += int(human_ok)

        metrics["n_human_reviewed"] = reviewed
        metrics["n_human_agreed"] = agreed
        metrics["human_review_coverage"] = reviewed / answered if answered else None
        metrics["human_review_agreement"] = agreed / reviewed if reviewed else None
        metrics["evidence_support_rate_human"] = (
            human_supported / reviewed if reviewed else None
        )

    return metrics, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, help="JSONL with id,context,question,answers,answerable")
    parser.add_argument("--pred", required=True, help="JSONL with id,decision,answer,evidence")
    parser.add_argument("--report", default="demo_report.json")
    parser.add_argument("--support-labels", default=None, help="Manual evidence verification")
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    preds = read_jsonl(args.pred)
    support = read_jsonl(args.support_labels) if args.support_labels else None
    metrics, details = evaluate(gold, preds, support)
    output = {"metrics": metrics, "per_example": details}
    Path(args.report).write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== QA Abstention Evaluation ===")
    for key, value in metrics.items():
        if key.startswith("n_"):
            print(f"{key:32s} {value}")
        elif value is None:
            print(f"{key:32s} N/A (no answered samples)")
        else:
            print(f"{key:32s} {value:.2%}")
    print(f"\nSaved detailed report: {args.report}")


if __name__ == "__main__":
    main()
