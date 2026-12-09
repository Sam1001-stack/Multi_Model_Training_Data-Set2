"""Stage 0, Stage 1, and Stage 2 validation, plus both blind files.

Each prediction file is resumed if it already exists. Layout splits use PNG
file size and are stored only in the metrics file. They are not model inputs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "tools"))

from common import field_prf, normalise_answer  # noqa: E402
from data_utils import load_jsonl  # noqa: E402
from model_setup import load_processor  # noqa: E402
from predict import load_model, predict_rows  # noqa: E402
from train_loop import prepare_threads, seed_everything  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")
CUT = 30 * 1024
EVALUATOR = ROOT / "tools" / "public_evaluate.py"


def layout(image: str) -> str:
    size = (DATA / image).stat().st_size
    return "variant" if size >= CUT else "canonical"


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def score_caption(gold_path: Path, pred_path: Path) -> dict:
    gold = load_jsonl(gold_path)
    pred = {row["id"]: row["prediction"] for row in load_jsonl(pred_path)}
    official = json.loads(
        subprocess.run(
            [sys.executable, str(EVALUATOR), "--task", "caption", "--gold", str(gold_path), "--predictions", str(pred_path)],
            cwd=str(DATA),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    buckets = defaultdict(list)
    families = defaultdict(list)
    for row in gold:
        _p, _r, f1 = field_prf(row["target"], pred.get(row["id"], ""))
        kind = layout(row["image"])
        buckets[kind].append(f1)
        families[row["family"]].append(f1)
        families[f"{row['family']}|{kind}"].append(f1)
    official["f1_by_layout"] = {key: mean(value) for key, value in sorted(buckets.items())}
    official["f1_by_family_layout"] = {key: mean(value) for key, value in sorted(families.items())}
    official["n_by_layout"] = {key: len(value) for key, value in sorted(buckets.items())}
    return official


def score_qa(gold_path: Path, pred_path: Path) -> dict:
    gold = load_jsonl(gold_path)
    pred = {row["id"]: row["prediction"] for row in load_jsonl(pred_path)}
    official = json.loads(
        subprocess.run(
            [sys.executable, str(EVALUATOR), "--task", "qa", "--gold", str(gold_path), "--predictions", str(pred_path)],
            cwd=str(DATA),
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    buckets = defaultdict(list)
    families = defaultdict(list)
    tasks = defaultdict(list)
    for row in gold:
        ok = normalise_answer(pred.get(row["id"], "")) == normalise_answer(row["answer"])
        kind = layout(row["image"])
        buckets[kind].append(ok)
        families[row["family"]].append(ok)
        families[f"{row['family']}|{kind}"].append(ok)
        tasks[row["task_type"]].append(ok)
        tasks[f"{row['task_type']}|{kind}"].append(ok)
    official["accuracy_by_layout"] = {key: mean(value) for key, value in sorted(buckets.items())}
    official["accuracy_by_family_layout"] = {key: mean(value) for key, value in sorted(families.items())}
    official["accuracy_by_task_type_layout"] = {key: mean(value) for key, value in sorted(tasks.items())}
    official["n_by_layout"] = {key: len(value) for key, value in sorted(buckets.items())}
    return official


def run_model(config: dict, adapter: str | None, jobs: list[tuple[str, str, str]]) -> None:
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    model = load_model(config["base_model"], adapter)
    data_root = Path(config["data_root"])
    for task, inputs, output in jobs:
        rows = load_jsonl(DATA / inputs)
        max_new = int(config["caption_max_new_tokens"] if task == "caption" else config["qa_max_new_tokens"])
        print(f"predict {task} adapter={adapter or 'base'} n={len(rows)} -> {output}", flush=True)
        predict_rows(model, processor, rows, data_root, task, max_new, ROOT / output)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    config = json.loads((ROOT / "configs" / "infer.json").read_text(encoding="utf-8"))
    prepare_threads(int(config["num_threads"]))
    seed_everything(int(config["seed"]))
    run_model(
        config,
        None,
        [
            ("caption", "data/validation_caption.jsonl", "results/baseline_caption.jsonl"),
            ("qa", "data/validation_qa.jsonl", "results/baseline_qa.jsonl"),
        ],
    )
    run_model(
        config,
        "outputs/stage1_adapter",
        [
            ("caption", "data/validation_caption.jsonl", "results/validation_stage1_caption.jsonl"),
            ("caption", "data/blind_caption_inputs.jsonl", "predictions/blind_stage1_caption.jsonl"),
        ],
    )
    run_model(
        config,
        "outputs/stage2_adapter",
        [
            ("qa", "data/validation_qa.jsonl", "results/validation_stage2_qa.jsonl"),
            ("caption", "data/validation_caption.jsonl", "results/validation_stage2_caption.jsonl"),
            ("qa", "data/blind_qa_inputs.jsonl", "predictions/blind_stage2_qa.jsonl"),
        ],
    )
    metrics = {
        "baseline": {
            "caption": score_caption(DATA / "data/validation_caption.jsonl", ROOT / "results/baseline_caption.jsonl"),
            "qa": score_qa(DATA / "data/validation_qa.jsonl", ROOT / "results/baseline_qa.jsonl"),
        },
        "stage1": {
            "caption": score_caption(DATA / "data/validation_caption.jsonl", ROOT / "results/validation_stage1_caption.jsonl"),
        },
        "stage2": {
            "qa": score_qa(DATA / "data/validation_qa.jsonl", ROOT / "results/validation_stage2_qa.jsonl"),
            "caption": score_caption(DATA / "data/validation_caption.jsonl", ROOT / "results/validation_stage2_caption.jsonl"),
        },
        "optional_direct_sft": None,
    }
    out = ROOT / "results" / "validation_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2)[:4000])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
