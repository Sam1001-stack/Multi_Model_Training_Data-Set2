"""T1. Manifest hashes, split counts, image overlap, and the 30 KB layout cut."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")
CUT = 30 * 1024


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    manifest = json.loads((DATA / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    hash_ok = True
    for name, expected in manifest["sha256"].items():
        digest = hashlib.sha256((DATA / "data" / name).read_bytes()).hexdigest()
        match = digest == expected
        hash_ok = hash_ok and match
        print(f"sha256 {name}: {'match' if match else 'MISMATCH'}")
    if not hash_ok:
        raise SystemExit(1)

    splits = {
        "pretrain_train.jsonl": load_jsonl(DATA / "data" / "pretrain_train.jsonl"),
        "sft_train.jsonl": load_jsonl(DATA / "data" / "sft_train.jsonl"),
        "validation_caption.jsonl": load_jsonl(DATA / "data" / "validation_caption.jsonl"),
        "validation_qa.jsonl": load_jsonl(DATA / "data" / "validation_qa.jsonl"),
        "blind_caption_inputs.jsonl": load_jsonl(DATA / "data" / "blind_caption_inputs.jsonl"),
        "blind_qa_inputs.jsonl": load_jsonl(DATA / "data" / "blind_qa_inputs.jsonl"),
    }
    for name, rows in splits.items():
        print(f"count {name}: {len(rows)} expected {manifest['counts'][name.replace('.jsonl', '')]}")
        if len(rows) != manifest["counts"][name.replace(".jsonl", "")]:
            raise SystemExit(f"count mismatch: {name}")

    train_images = {row["image"] for row in splits["pretrain_train.jsonl"]}
    sft_images = {row["image"] for row in splits["sft_train.jsonl"]}
    val_images = {row["image"] for row in splits["validation_caption.jsonl"]}
    blind_images = {row["image"] for row in splits["blind_caption_inputs.jsonl"]}
    if train_images != sft_images:
        raise SystemExit("CPT and SFT images differ")
    if train_images & val_images or train_images & blind_images or val_images & blind_images:
        raise SystemExit("image overlap across splits")
    unique = len(train_images | val_images | blind_images)
    print(f"unique images: {unique}")
    if unique != 512:
        raise SystemExit("expected 512 unique images")

    qa_per = Counter(row["image"] for row in splits["sft_train.jsonl"])
    val_qa_per = Counter(row["image"] for row in splits["validation_qa.jsonl"])
    blind_qa_per = Counter(row["image"] for row in splits["blind_qa_inputs.jsonl"])
    if set(qa_per.values()) != {4} or set(val_qa_per.values()) != {4} or set(blind_qa_per.values()) != {4}:
        raise SystemExit("expected exactly four QA items per image")

    for name in ("pretrain_train.jsonl", "validation_caption.jsonl"):
        families = Counter(row["family"] for row in splits[name])
        print(f"families {name}: {dict(families)}")

    samples = {
        "chart_canonical": DATA / "data/images/train/img_000001.png",
        "chart_variant": DATA / "data/images/train/img_000073.png",
        "table_canonical": DATA / "data/images/train/img_000081.png",
        "table_variant": DATA / "data/images/train/img_000153.png",
        "form_canonical": DATA / "data/images/train/img_000161.png",
        "form_variant": DATA / "data/images/train/img_000233.png",
        "flow_canonical": DATA / "data/images/train/img_000241.png",
        "flow_variant": DATA / "data/images/train/img_000313.png",
    }
    for label, path in samples.items():
        size = path.stat().st_size
        kind = "variant" if size >= CUT else "canonical"
        expect = "variant" if label.endswith("variant") else "canonical"
        print(f"layout {label}: {size} bytes -> {kind}")
        if kind != expect:
            raise SystemExit(f"30 KB cut failed for {label}")
    print("T1 passed")


if __name__ == "__main__":
    sys.exit(main())
