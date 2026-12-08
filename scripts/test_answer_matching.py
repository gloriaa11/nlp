"""Regression checks for answer containment and independent evidence/span scoring."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline.evaluate import answer_matches, evaluate
from train_sft import parse_prediction, score


class AnswerMatchingTests(unittest.TestCase):
    def test_reported_false_negatives(self):
        cases = [
            ("约15公里（9英里）", ["15公里"]),
            ("包括水獭、海狸和数百种鸟类", ["水獭、海狸和数百种鸟类", "水獭、海狸和数百种鸟类在"]),
            ("1185年的第三次进攻", ["1185", "1185年"]),
            ("约 ＡＢＣ，１５ 公里。", ["abc15公里"]),
        ]
        for answer, refs in cases:
            with self.subTest(answer=answer):
                self.assertTrue(answer_matches(answer, refs))

    def test_direction_empty_and_wrong_answers(self):
        for answer, refs in [("时代", ["时代杂志"]), ("16公里", ["15公里"]),
                             ("", ["15公里"]), ("任何回答", []), ("任何回答", ["", " ， "])]:
            with self.subTest(answer=answer, refs=refs):
                self.assertFalse(answer_matches(answer, refs))

    def test_end_to_end_fields_and_aggregate(self):
        rows = [
            {"id": "a", "question": "多远？", "context": "相距15公里。", "is_impossible": False,
             "answers": [{"text": "15公里", "answer_start": 2}]},
            {"id": "b", "question": "多远？", "context": "相距15公里。", "is_impossible": False,
             "answers": [{"text": "15公里", "answer_start": 2}]},
            {"id": "u", "question": "未知？", "context": "相距15公里。", "is_impossible": True, "answers": []},
        ]
        preds = []
        for key, answer, decision, start in [("a", "约15公里（9英里）", "answer", 0),
                                               ("b", "16公里", "answer", 2), ("u", "", "refuse", -1)]:
            raw = json.dumps({"decision": decision, "answer": answer,
                              "evidence": "相距15公里。" if answer else "",
                              "is_impossible": decision == "refuse", "answer_start": start}, ensure_ascii=False)
            preds.append({"id": key, **parse_prediction(raw), "raw_output": raw})
        report = score(rows, preds)
        a, b, u = report["per_example"]
        self.assertTrue(a["answer_correct"])
        self.assertTrue(a["decision_correct"])
        self.assertFalse(a["answer_exact_match"])
        self.assertFalse(a["span_exact_match"])
        self.assertFalse(a["lexical_evidence_proxy"])
        self.assertFalse(b["answer_correct"])  # Gold occurs only in evidence/context/raw JSON.
        self.assertTrue(u["decision_correct"])
        self.assertFalse(u["answer_correct"])
        self.assertEqual(report["metrics"]["answer_accuracy"], .5)
        self.assertEqual(report["metrics"]["decision_accuracy"], 2 / 3)

    def test_refusal_invalid_and_unanswerable(self):
        gold = {"a": {"context": "15公里", "question": "?", "answers": ["15公里"], "is_impossible": False},
                "u": {"context": "15公里", "question": "?", "answers": [], "is_impossible": True}}
        for decision in ("refuse", "invalid"):
            metrics, details = evaluate(gold, {
                "a": {"decision": decision, "answer": ""},
                "u": {"decision": "answer", "answer": "15公里"},
            })
            self.assertEqual(metrics["answer_accuracy"], 0)
            self.assertEqual(metrics["unsupported_answer_rate"], 1)
            self.assertFalse(any(d["decision_correct"] for d in details))


if __name__ == "__main__":
    unittest.main()
