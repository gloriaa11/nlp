"""Recompute the twelve README rows from the packaged raw predictions on CPU."""
import json
from pathlib import Path
import tempfile

from prepare_refusal_sft import DATA, ROOT
from train_sft import load_rows, parse_prediction, read_jsonl, score

REPORTS = ROOT / "reports/refusal_sft_2000"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        gold = load_rows(DATA / "test/test.json", Path(tmp) / "gold.jsonl")
    archived = json.loads((REPORTS / "metrics.json").read_text())
    models = json.loads((ROOT / "model_sources.json").read_text())
    groups = ["未微调", "SFT 0%", "SFT 10%", "SFT 20%", "SFT 30%", "SFT 50%"]
    if [(r["model"], r["group"]) for r in archived] != [(m, g) for m in models for g in groups]:
        raise ValueError("Expected two models with six results each")
    markdown = (ROOT / "README.md").read_text()
    for row in archived:
        model, group = row["model"], row["group"]
        suffix = "untrained" if group == "未微调" else f"{int(group[4:-1]):02d}pct"
        name = f"{model}_{suffix}"
        saved = read_jsonl(REPORTS / name / "test_predictions.jsonl")
        preds = [dict(id=k, raw_output=p["raw_output"], **parse_prediction(p["raw_output"]))
                 for k, p in saved.items()]
        report = score(gold, preds)
        m = report["metrics"]
        for key, value in m.items():
            if value != row[key]:
                raise ValueError(f"{name}: {key} differs from archived metrics")
        line = (f"| {group} | {m['answer_accuracy']:.2%} | {m['unsupported_answer_rate']:.2%} | "
                f"{m['over_refusal_rate']:.2%} | {m['decision_accuracy']:.1%} |")
        section = markdown.split(f"### {model}\n", 1)[1].split("\n##", 1)[0]
        if line not in section.splitlines():
            raise ValueError(f"README mismatch for {name}: {line}")
        print(model, line)


if __name__ == "__main__":
    main()
