"""List visible validation mistakes so the report can quote real failures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(SRC))

from common import field_prf, normalise_answer  # noqa: E402
from data_utils import load_jsonl  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")
CUT = 30 * 1024


def layout(image: str) -> str:
    return "variant" if (DATA / image).stat().st_size >= CUT else "canonical"


def main() -> None:
    out = {"baseline_qa": [], "stage2_qa": [], "baseline_caption": [], "stage1_caption": [], "stage2_caption": []}
    qa_gold = {row["id"]: row for row in load_jsonl(DATA / "data" / "validation_qa.jsonl")}
    cap_gold = {row["id"]: row for row in load_jsonl(DATA / "data" / "validation_caption.jsonl")}

    def qa_misses(path: Path, key: str) -> None:
        if not path.exists():
            return
        for row in load_jsonl(path):
            gold = qa_gold[row["id"]]
            if normalise_answer(row["prediction"]) != normalise_answer(gold["answer"]):
                out[key].append(
                    {
                        "id": row["id"],
                        "family": gold["family"],
                        "task_type": gold["task_type"],
                        "layout": layout(gold["image"]),
                        "image": gold["image"],
                        "question": gold["question"],
                        "gold": gold["answer"],
                        "prediction": row["prediction"],
                    }
                )

    def cap_misses(path: Path, key: str) -> None:
        if not path.exists():
            return
        for row in load_jsonl(path):
            gold = cap_gold[row["id"]]
            _p, _r, f1 = field_prf(gold["target"], row["prediction"])
            if f1 < 1.0:
                out[key].append(
                    {
                        "id": row["id"],
                        "family": gold["family"],
                        "layout": layout(gold["image"]),
                        "image": gold["image"],
                        "f1": round(f1, 4),
                        "gold": gold["target"],
                        "prediction": row["prediction"],
                    }
                )

    qa_misses(ROOT / "results" / "baseline_qa.jsonl", "baseline_qa")
    qa_misses(ROOT / "results" / "validation_stage2_qa.jsonl", "stage2_qa")
    cap_misses(ROOT / "results" / "baseline_caption.jsonl", "baseline_caption")
    cap_misses(ROOT / "results" / "validation_stage1_caption.jsonl", "stage1_caption")
    cap_misses(ROOT / "results" / "validation_stage2_caption.jsonl", "stage2_caption")
    summary = {key: len(value) for key, value in out.items()}
    print(json.dumps(summary))
    (ROOT / "results" / "error_dump.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
