"""Tokenise one image-text example and mask every token that is not a target."""

from __future__ import annotations

import torch
from PIL import Image


def encode_pair(processor, image: Image.Image, prefix: str, full: str) -> dict[str, torch.Tensor]:
    """Return model inputs whose labels are -100 on the prefix (and image tokens)."""
    prompt = processor(text=[prefix], images=[image], return_tensors="pt")
    encoded = processor(text=[full], images=[image], return_tensors="pt")
    prompt_ids = prompt["input_ids"][0]
    input_ids = encoded["input_ids"][0]
    prompt_len = int(prompt_ids.shape[0])
    if prompt_len >= int(input_ids.shape[0]):
        raise RuntimeError("The completion is empty after tokenisation.")
    if not torch.equal(input_ids[:prompt_len], prompt_ids):
        raise RuntimeError("The prompt is not a token prefix of the full example. Loss masking would be misaligned.")
    labels = input_ids.clone()
    labels[:prompt_len] = -100
    encoded["labels"] = labels.unsqueeze(0)
    encoded["prompt_len"] = torch.tensor([prompt_len])
    return encoded


def supervised_token_count(labels: torch.Tensor) -> int:
    return int((labels != -100).sum().item())
