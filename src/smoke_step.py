"""One training step, used to confirm the stack and measure CPU time."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from collate import encode_pair, supervised_token_count  # noqa: E402
from data_utils import cpt_strings, load_image, load_jsonl  # noqa: E402
from model_setup import load_processor, load_trainable, trainable_report  # noqa: E402
from train_loop import prepare_threads  # noqa: E402


def main() -> None:
    config = json.loads((SRC.parent / "configs" / "cpt.json").read_text(encoding="utf-8"))
    prepare_threads(int(config["num_threads"]))
    data_root = Path(config["data_root"])
    print("loading processor and model", flush=True)
    started = time.time()
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_trainable(
        config["base_model"],
        r=int(config["lora_r"]),
        alpha=int(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
        adapter_path=None,
    )
    print(f"loaded in {time.time() - started:.1f}s", flush=True)
    print(json.dumps(trainable_report(model)), flush=True)
    row = load_jsonl(data_root / config["train_file"])[0]
    image = load_image(data_root, row["image"])
    prefix, full = cpt_strings(row["target"])
    encoded = encode_pair(processor, image, prefix, full)
    labels = encoded["labels"]
    print("seq", int(encoded["input_ids"].shape[1]), "supervised", supervised_token_count(labels), flush=True)
    print("TARGET", row["target"], flush=True)
    print("SUPERVISED", processor.tokenizer.decode(encoded["input_ids"][0][labels[0] != -100]), flush=True)
    batch = {key: value for key, value in encoded.items() if key != "prompt_len" and torch.is_tensor(value)}
    print("batch keys", sorted(batch), flush=True)
    model.train()
    step_started = time.time()
    outputs = model(**batch)
    print(f"forward loss {float(outputs.loss):.4f} in {time.time() - step_started:.1f}s", flush=True)
    back_started = time.time()
    outputs.loss.backward()
    print(f"backward in {time.time() - back_started:.1f}s", flush=True)
    print(f"step total {time.time() - step_started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
