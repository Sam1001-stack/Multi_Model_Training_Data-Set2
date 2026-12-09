"""T2. One batch from each stage: the supervised span is the target, and the loss is finite."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from collate import encode_pair  # noqa: E402
from data_utils import SYSTEM_PROMPT, cpt_strings, load_image, load_jsonl, sft_strings  # noqa: E402
from model_setup import attach_lora, load_base, load_processor, trainable_report  # noqa: E402
from train_loop import prepare_threads  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")
CONFIG = json.loads((SRC.parent / "configs" / "cpt.json").read_text(encoding="utf-8"))


def supervised_text(processor, encoded) -> str:
    labels = encoded["labels"][0]
    ids = encoded["input_ids"][0]
    span = ids[labels != -100]
    return processor.tokenizer.decode(span, skip_special_tokens=False)


def assert_finite_loss(model, encoded) -> float:
    batch = {key: value for key, value in encoded.items() if key != "prompt_len" and torch.is_tensor(value)}
    with torch.no_grad():
        loss = model(**batch).loss
    value = float(loss.item())
    if not math.isfinite(value):
        raise AssertionError(f"loss is not finite: {value}")
    return value


def main() -> None:
    prepare_threads(int(CONFIG["num_threads"]))
    processor = load_processor(CONFIG["base_model"], int(CONFIG["min_pixels"]), int(CONFIG["max_pixels"]))
    model = load_base(CONFIG["base_model"])
    print("class", type(model).__name__)
    print("pixels", int(CONFIG["min_pixels"]), int(CONFIG["max_pixels"]))
    model = attach_lora(model, r=int(CONFIG["lora_r"]), alpha=int(CONFIG["lora_alpha"]), dropout=float(CONFIG["lora_dropout"]))
    print("trainable", trainable_report(model))
    model.eval()

    caption = load_jsonl(DATA / "data" / "pretrain_train.jsonl")[80]
    image = load_image(DATA, caption["image"])
    prefix, full = cpt_strings(caption["target"])
    encoded = encode_pair(processor, image, prefix, full)
    text = supervised_text(processor, encoded)
    visible = processor.tokenizer.decode(encoded["input_ids"][0][encoded["labels"][0] != -100], skip_special_tokens=True)
    if visible != caption["target"]:
        raise AssertionError(f"Stage 1 span is not the record:\n{visible}\n!=\n{caption['target']}")
    if "Record:" in text or "?" in visible:
        raise AssertionError(f"Stage 1 span includes the prefix or a question: {text}")
    cpt_loss = assert_finite_loss(model, encoded)
    print(f"stage1 mask passed loss={cpt_loss:.4f} span={visible[:80]}")

    qa = load_jsonl(DATA / "data" / "sft_train.jsonl")[0]
    image = load_image(DATA, qa["image"])
    prefix, full = sft_strings(processor, qa["question"], qa["answer"])
    if SYSTEM_PROMPT not in prefix:
        raise AssertionError("Stage 2 prefix is missing the system line")
    encoded = encode_pair(processor, image, prefix, full)
    text = supervised_text(processor, encoded)
    visible = processor.tokenizer.decode(encoded["input_ids"][0][encoded["labels"][0] != -100], skip_special_tokens=True)
    if visible.strip() != qa["answer"]:
        raise AssertionError(f"Stage 2 span is not the answer:\n{visible!r}\n!=\n{qa['answer']!r}")
    if qa["question"] in text or "Answer with only the final value" in text:
        raise AssertionError(f"Stage 2 span includes the question or the system prompt: {text}")
    sft_loss = assert_finite_loss(model, encoded)
    print(f"stage2 mask passed loss={sft_loss:.4f} span={visible!r} raw={text!r}")
    print("T2 passed")


if __name__ == "__main__":
    main()
