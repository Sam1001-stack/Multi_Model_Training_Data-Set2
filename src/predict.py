"""Deterministic greedy decoding for caption completion and short answers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_utils import cpt_strings, load_image, load_jsonl, sft_strings, write_jsonl  # noqa: E402
from model_setup import load_base, load_processor  # noqa: E402
from train_loop import prepare_threads, seed_everything  # noqa: E402


def load_model(model_id: str, adapter: str | None):
    model = load_base(model_id)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = True
    return model


def clean_prediction(task: str, text: str) -> str:
    """Disclosed normalisation: strip edges, and drop one leading ``Record:`` on captions."""
    text = text.strip()
    if task == "caption" and text.startswith("Record:"):
        text = text[len("Record:") :].strip()
    return text


def generate_one(model, processor, image, prefix: str, max_new_tokens: int) -> str:
    encoded = processor(text=[prefix], images=[image], return_tensors="pt")
    prompt_len = int(encoded["input_ids"].shape[1])
    im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    eot = processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    eos = [token for token in (im_end, eot) if isinstance(token, int) and token >= 0]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=eos,
            pad_token_id=eot,
        )
    new_tokens = generated[0, prompt_len:]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()


def predict_rows(model, processor, rows, data_root: Path, task: str, max_new: int, output: Path) -> list[dict]:
    """Greedy predictions. An existing output file is resumed by id."""
    done = {}
    output = Path(output)
    if output.exists() and output.stat().st_size:
        for row in load_jsonl(output):
            done[row["id"]] = row["prediction"]
    predictions = []
    for index, row in enumerate(rows, start=1):
        if row["id"] in done:
            predictions.append({"id": row["id"], "prediction": done[row["id"]]})
            continue
        image = load_image(data_root, row["image"])
        if task == "caption":
            prefix, _full = cpt_strings("")
        else:
            prefix, _full = sft_strings(processor, row["question"], row.get("answer", ""))
        text = clean_prediction(task, generate_one(model, processor, image, prefix, max_new))
        predictions.append({"id": row["id"], "prediction": text})
        write_jsonl(output, predictions)
        if index % 4 == 0 or index == len(rows):
            print(f"{task} {index}/{len(rows)} {row['id']}: {text[:140]}", flush=True)
    write_jsonl(output, predictions)
    return predictions


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(SRC.parent / "configs" / "infer.json"))
    parser.add_argument("--task", choices=["caption", "qa"], required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    prepare_threads(int(config["num_threads"]))
    seed_everything(int(config["seed"]))
    data_root = Path(config["data_root"])
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_model(config["base_model"], args.adapter or None)
    rows = load_jsonl(args.inputs)
    if args.limit:
        rows = rows[: args.limit]
    max_new = int(config["caption_max_new_tokens"] if args.task == "caption" else config["qa_max_new_tokens"])
    predictions = []
    for index, row in enumerate(rows, start=1):
        image = load_image(data_root, row["image"])
        if args.task == "caption":
            prefix, _full = cpt_strings("")
        else:
            prefix, _full = sft_strings(processor, row["question"], row.get("answer", ""))
        text = clean_prediction(args.task, generate_one(model, processor, image, prefix, max_new))
        predictions.append({"id": row["id"], "prediction": text})
        if index % 8 == 0 or index == len(rows):
            print(f"{index}/{len(rows)} {row['id']}: {text[:120]}")
            write_jsonl(args.output, predictions)
    write_jsonl(args.output, predictions)


if __name__ == "__main__":
    main()
