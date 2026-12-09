"""Dataset readers and the two prompt formats used by the challenge."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_image(data_root: Path, relative: str) -> Image.Image:
    return Image.open(data_root / relative).convert("RGB")


SYSTEM_PROMPT = "Answer with only the final value. No words besides that value."
VARIANT_BYTES = 30 * 1024


def cpt_strings(target: str) -> tuple[str, str]:
    """Stage 1 completion. This is not a chat turn.

    Image tokens and the ``Record:`` prefix are the masked context. Only the
    canonical record is supervised.
    """
    prefix = "<|vision_start|><|image_pad|><|vision_end|>\nRecord:\n"
    return prefix, prefix + target


def sft_strings(processor, question: str, answer: str) -> tuple[str, str]:
    """Stage 2, official chat template, same text at train and inference.

    The system line, image, question, and the template's empty think block are
    the prefix. The supervised span is the answer plus the end-of-turn token.
    """
    user = [{"type": "image"}, {"type": "text", "text": question}]
    base = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    tokenizer = processor.tokenizer
    prefix = tokenizer.apply_chat_template(
        base,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = tokenizer.apply_chat_template(
        base + [{"role": "assistant", "content": answer}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not full.startswith(prefix):
        raise RuntimeError("The generation prompt is not a prefix of the supervised chat string.")
    return prefix, full


def repeat_variants(rows: list[dict], data_root: Path) -> list[dict]:
    """Use each variant-layout training image twice. Canonical images stay once."""
    extra = [row for row in rows if (data_root / row["image"]).stat().st_size >= VARIANT_BYTES]
    return list(rows) + extra
