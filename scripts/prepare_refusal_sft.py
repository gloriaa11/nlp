"""Build the missing 20% group from the merged 10% and 30% SQuAD files."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_sft import load_rows, save_json

DATA = ROOT / "dataset/sft_refusal_rate_experiment_dataset"
REV = "c8b5c2d9991e2ebe6b0ab52d660754b9be3be714"
SEED = 42


def train_file(pct):
    return DATA / f"train_refusal_{pct:02d}pct/train.json"


def index(path):
    rows = {}
    for article in json.loads(path.read_text())["data"]:
        for part in article["paragraphs"]:
            for qa in part["qas"]:
                if qa["id"] in rows:
                    raise ValueError(f"Duplicate ID in {path}: {qa['id']}")
                rows[qa["id"]] = (article["title"], part["context"], qa)
    return rows


def build_midpoint():
    low, high = index(train_file(10)), index(train_file(30))
    shared = low.keys() & high.keys()
    if len(shared) != 1600 or any(low[k] != high[k] for k in shared):
        raise ValueError("Unexpected overlap or conflicting annotations")
    rng = random.Random(SEED)
    keep = shared.copy()
    for source, other, refusal in [(low, high, False), (high, low, True)]:
        extra = sorted(source.keys() - other.keys())
        if len(extra) != 400 or any(source[k][2]["is_impossible"] is not refusal for k in extra):
            raise ValueError("Expected nested answerable and refusal pools")
        keep.update(rng.sample(extra, 200))
    articles = defaultdict(lambda: defaultdict(list))
    for key, (title, context, qa) in (low | high).items():
        if key in keep:
            articles[title][context].append(qa)
    data = [{"title": title, "paragraphs": [{"context": c, "qas": qs} for c, qs in parts.items()]}
            for title, parts in articles.items()]
    path = train_file(20)
    path.parent.mkdir(exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != {"data": data}:
        raise ValueError(f"Refusing to replace different data in {path}")
    save_json(path, {"data": data})


def main():
    build_midpoint()
    manifest = dict(source="https://github.com/gloriaa11/nlp", revision=REV, seed=SEED,
                    derived="20% = all common IDs + 200 sampled per sorted unique pool (10%, then 30%)",
                    files={})
    with tempfile.TemporaryDirectory() as tmp:
        seen = {k: set() for k in ("id", "context", "question")}
        for name, refused, total in [("validation", 100, 200), ("test", 240, 500),
                                     (0, 0, 2000), (10, 200, 2000), (20, 400, 2000), (30, 600, 2000), (50, 1000, 2000)]:
            train = isinstance(name, int)
            path = train_file(name) if train else DATA / name / f"{name}.json"
            rows = load_rows(path, Path(tmp) / "rows.jsonl", require_both=name != 0)
            if len(rows) != total or sum(r["is_impossible"] for r in rows) != refused:
                raise ValueError(f"Unexpected class counts: {path}")
            for key, previous in seen.items():
                values = {r[key] for r in rows}
                if previous & values:
                    raise ValueError(f"Cross-split {key} leakage: {path}")
                if not train:
                    previous.update(values)
            manifest["files"][str(path.relative_to(DATA))] = dict(
                total=total, refused=refused, sha256=sha256(path.read_bytes()).hexdigest())
    save_json(DATA / "refusal_manifest.json", manifest)


if __name__ == "__main__":
    main()
