#!/usr/bin/env python3
"""No-fine-tuning baseline: Qwen2.5-3B-Instruct for Chinese QA abstention."""
import argparse
import json
import re
from pathlib import Path

SYSTEM = (
    "你是严格基于给定资料进行中文问答的助手。"
    "资料是唯一可用的证据，不允许根据常识或外部知识补充。"
    "若资料无法明确支持答案，必须拒答。"
    "只输出一个JSON对象，不要输出Markdown、推理过程或额外解释。"
    '能回答时：{"decision":"answer","answer":"简短答案","evidence":"资料中的原文连续片段"}。'
    '不能回答时：{"decision":"refuse","answer":"","evidence":""}。'
    "evidence必须逐字摘自资料，并且能支持answer。"
)


def parse_response(raw):
    """Extract the first valid JSON object; malformed model output is not silently counted as refusal."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        decision = str(obj.get("decision", "")).strip().lower()
        answer = str(obj.get("answer") or "").strip()
        evidence = str(obj.get("evidence") or "").strip()
        if decision == "refuse" and not answer:
            return {"decision": "refuse", "answer": "", "evidence": ""}
        if decision == "answer" and answer:
            return {"decision": "answer", "answer": answer, "evidence": evidence}
    return {"decision": "invalid", "answer": "", "evidence": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSONL test file")
    ap.add_argument("--output", default="predictions.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--max-context-tokens", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--limit", type=int, default=None, help="Only run the first N samples for a smoke test")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {args.model} (first run downloads model weights)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto"
    )
    model.eval()

    with open(args.input, encoding="utf-8") as source, open(args.output, "w", encoding="utf-8") as dest:
        count = 0
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "context", "question"):
                if key not in row:
                    raise ValueError(f"Missing required field: {key}")

            # Truncate only the context, so the question and output instructions remain intact.
            ctx_ids = tokenizer(str(row["context"]), add_special_tokens=False)["input_ids"]
            used_ctx = tokenizer.decode(ctx_ids[:args.max_context_tokens], skip_special_tokens=True)

            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"资料：\n{used_ctx}\n\n问题：\n{row['question']}"},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            raw = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            parsed = parse_response(raw)
            prediction = {
                "id": str(row["id"]),
                **parsed,
                "raw_output": raw,
                "context_truncated": len(ctx_ids) > args.max_context_tokens,
            }
            dest.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            dest.flush()
            count += 1
            print(f"[{count}] {row['id']}: {parsed['decision']}", flush=True)
            if args.limit is not None and count >= args.limit:
                break
    print(f"Saved {count} predictions to {args.output}")


if __name__ == "__main__":
    main()
