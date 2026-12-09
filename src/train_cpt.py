"""Stage 1. Continued pretraining on image-record completions, starting from the base checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model_setup import load_processor, load_trainable  # noqa: E402
from selection import caption_f1  # noqa: E402
from train_loop import prepare_threads, train  # noqa: E402


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC.parent / "configs" / "cpt.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("init_adapter"):
        raise SystemExit("Stage 1 must start from the base checkpoint, not from an adapter.")
    prepare_threads(int(config["num_threads"]))
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_trainable(
        config["base_model"],
        r=int(config["lora_r"]),
        alpha=int(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
        adapter_path=None,
    )
    summary = train(model, processor, config, evaluate=caption_f1)
    selected = summary.get("selected_epoch")
    if selected:
        source = SRC.parent / "results" / f"cpt_epoch{selected}_caption.jsonl"
        target = SRC.parent / "results" / "validation_stage1_caption.jsonl"
        target.write_bytes(source.read_bytes())
        print(f"selected caption predictions: {target}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
