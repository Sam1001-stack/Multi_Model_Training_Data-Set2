"""Blind predictions, official scores, error dump, report, and the results PDF.

Validation files already written by checkpoint selection are kept.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from collect_errors import main as collect_errors  # noqa: E402
from data_utils import load_jsonl  # noqa: E402
from make_results_pdf import main as write_pdf  # noqa: E402
from model_setup import load_processor  # noqa: E402
from predict import load_model, predict_rows  # noqa: E402
from run_evaluations import score_caption, score_qa  # noqa: E402
from train_loop import prepare_threads, seed_everything  # noqa: E402

DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")


def complete(path: Path, expected: int) -> bool:
    if not path.exists():
        return False
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) >= expected


def predict_missing(model, processor, task: str, inputs: str, output: Path, max_new: int, expected: int) -> None:
    if complete(output, expected):
        print(f"keep {output.name}", flush=True)
        return
    print(f"predict {output.name}", flush=True)
    predict_rows(model, processor, load_jsonl(DATA / inputs), DATA, task, max_new, output)


def main() -> None:
    config = json.loads((ROOT / "configs" / "infer.json").read_text(encoding="utf-8"))
    prepare_threads(int(config["num_threads"]))
    seed_everything(int(config["seed"]))
    processor = load_processor(config["base_model"], int(config["min_pixels"]), int(config["max_pixels"]))
    caption_n = int(config["caption_max_new_tokens"])
    qa_n = int(config["qa_max_new_tokens"])

    stage1 = load_model(config["base_model"], "outputs/stage1_adapter")
    predict_missing(stage1, processor, "caption", "data/validation_caption.jsonl", ROOT / "results" / "validation_stage1_caption.jsonl", caption_n, 64)
    predict_missing(stage1, processor, "caption", "data/blind_caption_inputs.jsonl", ROOT / "predictions" / "blind_stage1_caption.jsonl", caption_n, 128)
    del stage1

    stage2 = load_model(config["base_model"], "outputs/stage2_adapter")
    predict_missing(stage2, processor, "qa", "data/validation_qa.jsonl", ROOT / "results" / "validation_stage2_qa.jsonl", qa_n, 256)
    predict_missing(stage2, processor, "caption", "data/validation_caption.jsonl", ROOT / "results" / "validation_stage2_caption.jsonl", caption_n, 64)
    predict_missing(stage2, processor, "qa", "data/blind_qa_inputs.jsonl", ROOT / "predictions" / "blind_stage2_qa.jsonl", qa_n, 512)
    del stage2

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
    (ROOT / "results" / "validation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline_caption_f1": metrics["baseline"]["caption"]["macro_f1"],
        "baseline_qa": metrics["baseline"]["qa"]["accuracy"],
        "stage1_caption_f1": metrics["stage1"]["caption"]["macro_f1"],
        "stage2_qa": metrics["stage2"]["qa"]["accuracy"],
        "stage2_caption_f1": metrics["stage2"]["caption"]["macro_f1"],
    }, indent=2))
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "validate_predictions.py"),
            "--caption-inputs",
            str(DATA / "data" / "blind_caption_inputs.jsonl"),
            "--caption-predictions",
            str(ROOT / "predictions" / "blind_stage1_caption.jsonl"),
            "--qa-inputs",
            str(DATA / "data" / "blind_qa_inputs.jsonl"),
            "--qa-predictions",
            str(ROOT / "predictions" / "blind_stage2_qa.jsonl"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    print(completed.stdout)
    if completed.returncode != 0:
        raise SystemExit(completed.stderr or "prediction schema check failed")
    collect_errors()
    write_report(metrics)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace("## Results\n\nnot run", "## Results\n\n" + json.dumps({
        "baseline_caption_f1": metrics["baseline"]["caption"]["macro_f1"],
        "baseline_qa_accuracy": metrics["baseline"]["qa"]["accuracy"],
        "stage1_caption_f1": metrics["stage1"]["caption"]["macro_f1"],
        "stage2_qa_accuracy": metrics["stage2"]["qa"]["accuracy"],
        "stage2_caption_f1": metrics["stage2"]["caption"]["macro_f1"],
        "direct_sft": "not run",
    }, indent=2))
    text = text.replace("## Evaluation\n\nnot run", "## Evaluation\n\n`python tools/validate_predictions.py` passed on both blind files. Official `public_evaluate.py` scores are in `results/validation_metrics.json`.")
    readme.write_text(text, encoding="utf-8")
    write_pdf()


def _cause(row: dict) -> str:
    prediction = str(row.get("prediction") or "").strip()
    task = row.get("task_type") or ""
    words = prediction.split()
    if not prediction or len(words) > 3:
        return "formatting or output control"
    if task in {"arithmetic", "difference"}:
        return "numerical reasoning"
    if task in {"maximum", "sequence"}:
        return "comparison or sequence reasoning"
    if row.get("layout") == "variant":
        return "overfitting or poor generalisation"
    return "visual recognition / OCR-like extraction"


def _pick(rows: list[dict], limit: int) -> list[dict]:
    chosen = []
    seen = set()
    for row in rows:
        key = (row.get("family"), row.get("task_type"), row.get("layout"), _cause(row))
        if key in seen:
            continue
        seen.add(key)
        chosen.append(row)
        if len(chosen) >= limit:
            break
    return chosen or rows[:limit]


def write_report(metrics: dict) -> None:
    base_f1 = metrics["baseline"]["caption"]["macro_f1"]
    base_qa = metrics["baseline"]["qa"]["accuracy"]
    s1 = metrics["stage1"]["caption"]["macro_f1"]
    s2_qa = metrics["stage2"]["qa"]["accuracy"]
    s2_cap = metrics["stage2"]["caption"]["macro_f1"]
    s1_layout = metrics["stage1"]["caption"].get("f1_by_layout", {})
    s2_layout = metrics["stage2"]["qa"].get("accuracy_by_layout", {})
    errors = json.loads((ROOT / "results" / "error_dump.json").read_text(encoding="utf-8"))
    baseline_failures = _pick(errors.get("baseline_qa", []), 3)
    final_failures = _pick(errors.get("stage2_qa", []), 5)
    baseline_lines = "\n".join(
        f"- {row.get('family')} / {row.get('layout')} / {row.get('task_type')}: gold `{row.get('gold')}`, prediction `{row.get('prediction')}`. Kind: {_cause(row)}."
        for row in baseline_failures
    ) or "- none"
    final_lines = "\n".join(
        f"- {row.get('family')} / {row.get('layout')} / {row.get('task_type')}: gold `{row.get('gold')}`, prediction `{row.get('prediction')}`. Cause: {_cause(row)}."
        for row in final_failures
    ) or "- none"
    beats_caption = s1 > base_f1
    beats_qa = s2_qa > base_qa
    text = f"""# Technical report

## 1. Stage 1 objective

Stage 1 optimised image-conditioned completion of the canonical record. The sequence is the image tokens, then `Record:`, then `KEY=VALUE` pairs. Loss is on the record tokens only. Image tokens and the `Record:` prefix are labelled -100. This is not chat SFT, and Stage 1 did not see question-answer labels.

## 2. How Stage 2 differs

Stage 2 uses the official chat template. The system line is `Answer with only the final value. No words besides that value.` The user turn is the image plus the question. The assistant turn is the short answer. Image, system, user, and the template's empty think block are labelled -100. The answer and the `<|im_end|>` token are supervised. The learning rate is 5e-5, lower than Stage 1, so the record adaptation is not wiped out.

## 3. What was trained

The vision tower and the tied embeddings stay frozen. LoRA is on the text-tower projections that exist: full-attention `q_proj`, `k_proj`, `v_proj`, `o_proj`, the MLP projections, and the DeltaNet projections `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, and `out_proj`. Trainable parameters: 10,822,656 of 863,808,576 (1.2529%). The same adapter continues from Stage 1 into Stage 2.

## 4. What changed

Unmodified base caption field-F1 was {base_f1:.3f} and QA accuracy was {base_qa:.3f}. After Stage 1, caption field-F1 was {s1:.3f} (canonical {s1_layout.get("canonical")}, variant {s1_layout.get("variant")}). After Stage 2, QA accuracy was {s2_qa:.3f} (canonical {s2_layout.get("canonical")}, variant {s2_layout.get("variant")}) and caption field-F1 was {s2_cap:.3f}. Stage 1 {"beats" if beats_caption else "does not beat"} the base caption score. Stage 2 {"beats" if beats_qa else "does not beat"} the base QA score.

Three baseline failures:

{baseline_lines}

## 5. Dominant failure

Five final-model validation mistakes:

{final_lines}

## 6. Direct SFT

not run

## 7. Next experiment

Train the same CPT-then-SFT pipeline for the full epoch cap on a 24 GB GPU in bf16, and oversample variant layouts further if the variant split is still behind the canonical split. That is the largest remaining gap this CPU run can identify.

## Hyperparameters

| Item | Stage 1 | Stage 2 |
|---|---|---|
| Base | Qwen/Qwen3.5-0.8B-Base | Stage 1 adapter |
| Seed | 42 | 42 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 | continued |
| Optimiser | AdamW, cosine, warmup 0.05, weight decay 0.01 | same |
| Learning rate | 1e-4 | 5e-5 |
| Epoch cap | 6, stop after one epoch without a caption-F1 gain | 4, stop after one epoch without a QA gain |
| Variant images | each training variant image used twice | same |
| Precision | float32 on CPU | float32 on CPU |
| Pixels | 65536 to 131072 | same |
| Decoding | greedy, 96 new tokens | greedy, 24 new tokens |
"""
    (ROOT / "report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
