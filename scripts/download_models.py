#!/usr/bin/env python3
"""Download the exact public base revision used for SFT; no adapter download needed."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sources = json.loads((ROOT / "model_sources.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*sources, "all"], default="Qwen2.5-3B-Instruct")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    for name in sources if args.model == "all" else [args.model]:
        item = sources[name]
        path = snapshot_download(repo_id=item["repo_id"], revision=item["revision"],
                                 local_dir=str(ROOT / item["local_dir"]))
        print(f"{name}: {path}", flush=True)


if __name__ == "__main__":
    main()
