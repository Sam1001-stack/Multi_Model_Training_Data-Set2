"""Validation metric used to keep a checkpoint. Layout is not a model feature."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(SRC))

from common import field_prf, normalise_answer  # noqa: E402
from data_utils import load_jsonl  # noqa: E402
from predict import predict_rows  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")


def _predict(model, processor, task: str, inputs: str, output: Path, max_new: int) -> None:
    if output.exists():
        output.unlink()
    rows = load_jsonl(DATA / inputs)
    predict_rows(model, processor, rows, DATA, task, max_new, output)


def caption_f1(model, processor, epoch: int, output: Path | None = None) -> float:
    path = output or (ROOT / "results" / f"cpt_epoch{epoch}_caption.jsonl")
    _predict(model, processor, "caption", "data/validation_caption.jsonl", path, 96)
    gold = load_jsonl(DATA / "data" / "validation_caption.jsonl")
    pred = {row["id"]: row["prediction"] for row in load_jsonl(path)}
    scores = [field_prf(row["target"], pred.get(row["id"], ""))[2] for row in gold]
    return sum(scores) / len(scores)


def qa_accuracy(model, processor, epoch: int, output: Path | None = None) -> float:
    path = output or (ROOT / "results" / f"sft_epoch{epoch}_qa.jsonl")
    _predict(model, processor, "qa", "data/validation_qa.jsonl", path, 24)
    gold = load_jsonl(DATA / "data" / "validation_qa.jsonl")
    pred = {row["id"]: row["prediction"] for row in load_jsonl(path)}
    hits = [normalise_answer(pred.get(row["id"], "")) == normalise_answer(row["answer"]) for row in gold]
    return sum(hits) / len(hits)
