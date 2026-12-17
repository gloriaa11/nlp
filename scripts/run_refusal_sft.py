"""Train or evaluate one of the 2,000-example SFT runs on a single GPU."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from prepare_refusal_sft import DATA, ROOT, train_file


def main():
    sources = json.loads((ROOT / "model_sources.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sources)
    parser.add_argument("--refusal-pct", type=int, choices=[0, 10, 20, 30, 50])
    parser.add_argument("--base-model", type=Path, help="Local base model directory")
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--eval-only", action="store_true", help="Evaluate the packaged adapter")
    mode.add_argument("--untrained", action="store_true", help="Evaluate the base without a LoRA")
    args = parser.parse_args()
    if args.untrained != (args.refusal_pct is None):
        parser.error("Specify either --untrained or --refusal-pct N")
    source = sources[args.model]
    # The shared trainer also validates a train split in evaluation mode.
    # No train example is passed to generate().
    pct = 0 if args.untrained else args.refusal_pct
    group = f"{pct:02d}pct"
    name = args.model + ("_untrained" if args.untrained else "_" + group)
    action = "prepare" if args.prepare_only else "eval" if args.eval_only or args.untrained else "train"
    out = args.output_dir or ROOT / "outputs/refusal_sft_2000" / action / name
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}")
    files = dict(train=train_file(pct), validation=DATA / "validation/validation.json",
                 test=DATA / "test/test.json")
    manifest = json.loads((DATA / "refusal_manifest.json").read_text())
    cmd = [sys.executable, "-u", str(ROOT / "train_sft.py"),
           "--model", str(args.base_model or ROOT / source["local_dir"]), "--output-dir", str(out),
           "--refusal-pct", str(pct), "--epochs", "3", "--batch-size", "2",
           "--gradient-accumulation-steps", "4", "--eval-batch-size", "8",
           "--learning-rate", "1e-4", "--lora-r", "16", "--max-length", "2048",
           "--max-new-tokens", "384", "--seed", "42"]
    for split, path in files.items():
        expected = manifest["files"][str(path.relative_to(DATA))]["sha256"]
        if sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"Data checksum mismatch: {path}")
        cmd.extend([f"--{split}-file", str(path)])
    if args.prepare_only:
        cmd.append("--prepare-only")
    if args.eval_only or args.untrained:
        cmd.append("--eval-only")
    if args.eval_only:
        adapter = source["refusal_sft_2000"][group]["adapter"]
        cmd.extend(["--adapter", str(ROOT / adapter)])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
