"""Stage 2. Supervised answers, starting from the Stage 1 adapter.

Pass ``--from-base`` to run the optional direct-SFT ablation instead.
That run writes to ``outputs/direct_sft_adapter`` and does not replace Stage 2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model_setup import load_processor, load_trainable  # noqa: E402
from selection import qa_accuracy  # noqa: E402
from train_loop import prepare_threads, train  # noqa: E402


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else SRC.parent / "configs" / "sft.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    from_base = "--from-base" in sys.argv
    if from_base:
        config["init_adapter"] = None
        config["output_dir"] = "outputs/direct_sft_adapter"
        config["stage"] = "sft"
    elif not config.get("init_adapter"):
        raise SystemExit("Stage 2 must set init_adapter to the Stage 1 checkpoint.")
    prepare_threads(int(config["num_threads"]))
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_trainable(
        config["base_model"],
        r=int(config["lora_r"]),
        alpha=int(config["lora_alpha"]),
        dropout=float(config["lora_dropout"]),
        adapter_path=config.get("init_adapter"),
    )
    summary = train(model, processor, config, evaluate=None if from_base else qa_accuracy)
    selected = summary.get("selected_epoch")
    if selected and not from_base:
        source = SRC.parent / "results" / f"sft_epoch{selected}_qa.jsonl"
        target = SRC.parent / "results" / "validation_stage2_qa.jsonl"
        target.write_bytes(source.read_bytes())
        print(f"selected QA predictions: {target}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
