# Technical report

## 1. Stage 1 objective

Stage 1 optimised image-conditioned completion of the canonical record. The sequence is the image tokens, then `Record:`, then `KEY=VALUE` pairs. Loss is on the record tokens only. Image tokens and the `Record:` prefix are labelled -100. This is not chat SFT, and Stage 1 did not see question-answer labels.

## 2. How Stage 2 differs

Stage 2 uses the official chat template. The system line is `Answer with only the final value. No words besides that value.` The user turn is the image plus the question. The assistant turn is the short answer. Image, system, user, and the template's empty think block are labelled -100. The answer and the `<|im_end|>` token are supervised. The learning rate is 5e-5, lower than Stage 1, so the record adaptation is not wiped out.

## 3. What was trained

The vision tower and the tied embeddings stay frozen. LoRA is on the text-tower projections that exist: full-attention `q_proj`, `k_proj`, `v_proj`, `o_proj`, the MLP projections, and the DeltaNet projections `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, and `out_proj`. Trainable parameters: 10,822,656 of 863,808,576 (1.2529%). The same adapter continues from Stage 1 into Stage 2.

## 4. What changed

Unmodified base caption field-F1 was 0.000 and QA accuracy was 0.086. After Stage 1, caption field-F1 was 0.973 (canonical 0.9753108465608465, variant 0.9648464912280702). After Stage 2, QA accuracy was 0.961 (canonical 0.9635416666666666, variant 0.953125) and caption field-F1 was 0.979. Stage 1 beats the base caption score. Stage 2 beats the base QA score.

Three baseline failures:

- chart / canonical / maximum: gold `RAVEN`, prediction `Raven
</think>`. Kind: comparison or sequence reasoning.
- chart / canonical / difference: gold `40`, prediction `83 - 43 = 40`. Kind: formatting or output control.
- chart / canonical / arithmetic: gold `129`, prediction `83 + 46 = 129`. Kind: formatting or output control.

## 5. Dominant failure

Five final-model validation mistakes:

- table / canonical / difference: gold `33`, prediction `61`. Cause: numerical reasoning.
- table / canonical / maximum: gold `EMBER`, prediction `CEDAR`. Cause: comparison or sequence reasoning.
- table / canonical / arithmetic: gold `136`, prediction `106`. Cause: numerical reasoning.
- table / variant / difference: gold `40`, prediction `44`. Cause: numerical reasoning.
- table / variant / arithmetic: gold `162`, prediction `152`. Cause: numerical reasoning.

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
