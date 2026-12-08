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
    with tempfile.TemporaryDirectory() as tmp:
        rows = load_rows(ROOT / f"dataset/{args.split}/{args.split}.json", Path(tmp) / "gold.jsonl")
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
