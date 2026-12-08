import argparse
import json
from pathlib import Path


def convert(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for article in data["data"]:
            for paragraph in article["paragraphs"]:
                context = paragraph["context"]

                for qa in paragraph["qas"]:
                    row = {
                        "id": qa["id"],
                        "context": context,
                        "question": qa["question"],
                        "answers": qa.get("answers", []),
                        "is_impossible": qa.get("is_impossible", False),
                    }

                    f.write(
                        json.dumps(row, ensure_ascii=False) + "\n"
                    )
                    count += 1

    print(f"转换完成，共 {count} 条问答样本")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    output = args.output or str(
        Path(args.input).with_suffix(".jsonl")
    )

    convert(args.input, output)