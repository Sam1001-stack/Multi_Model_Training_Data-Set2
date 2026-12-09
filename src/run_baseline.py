"""Stage 0. Unmodified base checkpoint, same prompts and decoding as the trained models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_utils import load_jsonl  # noqa: E402
from model_setup import load_processor  # noqa: E402
from predict import load_model, predict_rows  # noqa: E402
from train_loop import prepare_threads, seed_everything  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")


def main() -> None:
    config = json.loads((ROOT / "configs" / "infer.json").read_text(encoding="utf-8"))
    prepare_threads(int(config["num_threads"]))
    seed_everything(int(config["seed"]))
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_model(config["base_model"], None)
    jobs = [
        ("caption", "data/validation_caption.jsonl", ROOT / "results" / "baseline_caption.jsonl", int(config["caption_max_new_tokens"])),
        ("qa", "data/validation_qa.jsonl", ROOT / "results" / "baseline_qa.jsonl", int(config["qa_max_new_tokens"])),
    ]
    for task, inputs, output, max_new in jobs:
        print(f"baseline {task}", flush=True)
        predict_rows(model, processor, load_jsonl(DATA / inputs), DATA, task, max_new, output)


if __name__ == "__main__":
    main()
