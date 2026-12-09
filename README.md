# Multimodal Qwen training challenge

Candidate submission for the IKIM student-research task. It adapts `Qwen/Qwen3.5-0.8B-Base` in two separate stages on synthetic charts, tables, forms, and flow diagrams, then scores the result with the challenge tools.

Stage 1 teaches the model to read a figure and write a canonical record (`TYPE=BAR; NAME=17; ...`). Stage 2 starts from that checkpoint and teaches it to answer a short question about the same figure. The two stages use different data and different loss masks. Question-answer labels are never used in Stage 1.

The vision tower and the tied token embeddings stay frozen. A LoRA on the text tower is the only trained part. Direct supervised training from the base model, skipping Stage 1, was not run.

## What the repository contains

| Path | Role |
|---|---|
| `src/train_cpt.py` | Stage 1 continued pretraining |
| `src/train_sft.py` | Stage 2 supervised answers, loaded from the Stage 1 adapter |
| `src/predict.py` | Greedy decoding for records and short answers |
| `src/run_baseline.py` | Unmodified base model on the visible validation sets |
| `src/run_final.py` | Blind files, official scores, `report.md`, and the results PDF |
| `src/check_data.py` | Manifest hashes, counts, and the layout-size check |
| `tests/test_loss_mask.py` | One-batch check that the supervised tokens are the record or the answer |
| `configs/` | Stage 1, Stage 2, and inference settings |
| `tools/` | Unchanged challenge scorer: `common.py`, `public_evaluate.py`, `validate_predictions.py` |
| `results/` | Validation predictions, `validation_metrics.json`, and `IKIM_Qwen35_results.pdf` |
| `results/screenshots/` | Screenshots of the measured scores and the results PDF |
| `predictions/` | Blind caption and QA files |
| `report.md` | Three-page write-up, written when scoring finishes |

The challenge images and labels are not in this repository. Point `data_root` in the config files at the candidate package. Blind labels are not included there either.

## Training setup

Stage 1 is not a chat turn. The sequence is the image, then `Record:`, then the record. Image tokens and `Record:` are labelled -100. Only the record tokens are in the loss.

Stage 2 uses the official Qwen chat template. The system line, identical at training and inference, is: `Answer with only the final value. No words besides that value.` The user turn is the image plus the question as written in the data. The loss is on the answer and the `<|im_end|>` token. The system line, the image, the question, and the template's empty think block are labelled -100.

| | Stage 1 | Stage 2 |
|---|---|---|
| Start | `Qwen/Qwen3.5-0.8B-Base` | Stage 1 adapter |
| Data | `pretrain_train.jsonl` only | `sft_train.jsonl` only |
| LoRA | r=16, alpha=32, dropout=0.05 | same adapter, not reinitialised |
| Optimiser | AdamW, cosine, warmup 0.05, weight decay 0.01 | same |
| Learning rate | 1e-4 | 5e-5 |
| Selection | best validation caption field-F1 | best validation QA exact match |
| Epoch cap | 6, stop after one epoch with no gain | 4, stop after one epoch with no gain |
| Seed | 42 | 42 |

Trainable parameters: 10,822,656 of 863,808,576 (1.2529%). Targets are the text-tower projections that exist on this checkpoint: full-attention `q_proj`, `k_proj`, `v_proj`, `o_proj`, the MLP projections, and the DeltaNet projections `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, and `out_proj`.

Each variant-layout training image is used twice. Canonical images are used once. Variant means a PNG of 30 KB or larger (horizontal bars, zebra tables, card forms, vertical flows). That file-size rule is used only to build the repeat and to split validation tables. It is not an input to the model.

Image tokens are capped with `min_pixels=65536` and `max_pixels=131072`. Decoding is greedy (`do_sample=False`, one beam). Captions allow 96 new tokens. Answers allow 24. Saved text is stripped, and a caption may have one leading `Record:` removed. Nothing else is rewritten, and blind lines are not edited by hand.

This run is float32 on CPU. The only GPU on the machine is a GeForce MX130 with 2 GB and a CUDA 11.7 driver, which cannot train the model. The CPU has no bf16 units.

## Reproduce

From the repository root, with the package versions in `requirements.txt`:

```powershell
python src\check_data.py
python tests\test_loss_mask.py
python src\run_baseline.py
python src\train_cpt.py
python src\train_sft.py
python src\run_final.py
```

The run on this machine uses `C:\Users\user\qwen35-venv\Scripts\python.exe`.

Score the visible sets with the copied tools:

```powershell
python tools\public_evaluate.py --task caption --gold <data>\data\validation_caption.jsonl --predictions results\validation_stage1_caption.jsonl
python tools\public_evaluate.py --task qa --gold <data>\data\validation_qa.jsonl --predictions results\validation_stage2_qa.jsonl
python tools\validate_predictions.py --caption-inputs <data>\data\blind_caption_inputs.jsonl --caption-predictions predictions\blind_stage1_caption.jsonl --qa-inputs <data>\data\blind_qa_inputs.jsonl --qa-predictions predictions\blind_stage2_qa.jsonl
```

## Tests

`python src\check_data.py` passed. All six manifest sha256 values matched. Row counts matched (320, 1280, 64, 256, 128, 512). Train, validation, and blind images do not overlap (512 unique images). One canonical and one variant image in each family fell on the expected side of the 30 KB cut.

`python tests\test_loss_mask.py` passed before this training run. The class is `Qwen3_5ForConditionalGeneration`. The Stage 1 supervised span was the record and did not contain `Record:`. The Stage 2 supervised span was `75<|im_end|>` and did not contain the question or the system line. Losses were finite: 0.4286 and 0.1882.

## Results

{
  "baseline_caption_f1": 0.0,
  "baseline_qa_accuracy": 0.0859375,
  "stage1_caption_f1": 0.9726947577276525,
  "stage2_qa_accuracy": 0.9609375,
  "stage2_caption_f1": 0.9791301169590644,
  "direct_sft": "not run"
}

### Result screenshots

Measured headline scores from `results/validation_metrics.json`:

![Measured validation metrics](results/screenshots/results_metrics_summary.png)

Results PDF page 1 (`results/IKIM_Qwen35_results.pdf`):

![Results PDF page 1](results/screenshots/results_pdf_page1.png)

Results PDF page 2:

![Results PDF page 2](results/screenshots/results_pdf_page2.png)

## Evaluation

`python tools/validate_predictions.py` passed on both blind files. Official `public_evaluate.py` scores are in `results/validation_metrics.json`.

## AI tools

Cursor, using Grok 4.7, wrote the training, evaluation, and report code in this repository. Training and scoring run locally on `Qwen/Qwen3.5-0.8B-Base` and the adapters produced here. No other model, OCR engine, or hand edit is part of the prediction path.
