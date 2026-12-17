#!/usr/bin/env python3
"""Export SFT prompts and gold chosen completions, NOT complete DPO pairs."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_sft import load_rows, prompt, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapters/Qwen2.5-3B-Instruct_neutral_sft")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter), local_files_only=True)
    path = ROOT / f"dataset/{args.split}/{args.split}.json"
    sources = json.loads((ROOT / "model_sources.json").read_text())
    pct = None
    for source in sources.values():
        for group, info in source["refusal_sft_2000"].items():
            if Path(info["adapter"]).name == args.adapter.name:
                pct = int(group[:2])
                data = ROOT / "dataset/sft_refusal_rate_experiment_dataset"
                path = data / (f"train_refusal_{group}/train.json" if args.split == "train"
                               else "validation/validation.json")
    with tempfile.TemporaryDirectory() as tmp:
        rows = load_rows(path, Path(tmp) / "gold.jsonl",
                         require_both=args.split != "train" or pct != 0)
    if pct is not None and args.split == "train":
        if len(rows) != 2000 or sum(r["is_impossible"] for r in rows) != 20 * pct:
            raise ValueError(f"Incorrect training split for {args.adapter}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids overwriting already curated preference pairs.
    with args.output.open("x", encoding="utf-8") as dest:
        for row in rows:
            record = {"id": str(row["id"]), "prompt": prompt(row, tokenizer),
                      "chosen": json.dumps(target(row), ensure_ascii=False),
                      "context": row["context"], "question": row["question"],
                      "is_impossible": row["is_impossible"], "answers": row["answers"]}
            dest.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} {args.split} examples to {args.output}; add reviewed rejected completions before DPO.")


if __name__ == "__main__":
    main()
