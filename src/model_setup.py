"""Load Qwen3.5, attach a language-model LoRA, and keep the vision tower frozen."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def load_processor(model_id: str, min_pixels: int, max_pixels: int):
    return AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        use_fast=False,
    )


def load_base(model_id: str) -> torch.nn.Module:
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.float()
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model


def find_visual(model: torch.nn.Module) -> tuple[str, torch.nn.Module]:
    candidates = []
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in {"visual", "vision_model", "vision_tower"}:
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError("Could not find the vision tower on this checkpoint.")
    candidates.sort(key=lambda item: len(item[0]))
    return candidates[0]


def language_linear_names(model: torch.nn.Module) -> list[str]:
    """Full module names of language-model linears. The vision tower and the tied head stay out."""
    names = []
    for name, module in model.named_modules():
        if "visual" in name or "vision" in name:
            continue
        if name.endswith("lm_head") or name.endswith("embed_tokens"):
            continue
        if isinstance(module, torch.nn.Linear):
            names.append(name)
    if not names:
        raise RuntimeError("No language-model linear layers were found to adapt.")
    return names


def _detach_output(output):
    if torch.is_tensor(output):
        return output.detach()
    if isinstance(output, tuple):
        return tuple(_detach_output(item) for item in output)
    if isinstance(output, list):
        return [_detach_output(item) for item in output]
    # Model output objects keep tensor fields. Detach those so the vision
    # backward is skipped, while the language model still conditions on the image.
    if hasattr(output, "keys"):
        for key in list(output.keys()):
            value = output[key]
            if torch.is_tensor(value):
                output[key] = value.detach()
        return output
    for attr in ("last_hidden_state", "pooler_output", "hidden_states"):
        if hasattr(output, attr) and torch.is_tensor(getattr(output, attr)):
            setattr(output, attr, getattr(output, attr).detach())
    return output


def freeze_vision_and_detach(model: torch.nn.Module) -> str:
    name, visual = find_visual(model)
    for parameter in visual.parameters():
        parameter.requires_grad = False
    visual.eval()
    visual.register_forward_hook(lambda _module, _inputs, output: _detach_output(output))
    return name


def attach_lora(model: torch.nn.Module, r: int, alpha: int, dropout: float) -> torch.nn.Module:
    names = language_linear_names(model)
    pattern = "(" + "|".join(re.escape(name) for name in names) + ")"
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=pattern,
    )
    peft_model = get_peft_model(model, config)
    freeze_vision_and_detach(peft_model.get_base_model())
    peft_model.print_trainable_parameters()
    return peft_model


def load_trainable(model_id: str, r: int, alpha: int, dropout: float, adapter_path: str | None):
    """Stage 1 starts from the base weights. Stage 2 continues the Stage 1 adapter."""
    base = load_base(model_id)
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        freeze_vision_and_detach(model.get_base_model())
        model.print_trainable_parameters()
        return model
    return attach_lora(base, r=r, alpha=alpha, dropout=dropout)


def save_adapter(model, processor, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    processor.save_pretrained(output)


def trainable_report(model: torch.nn.Module) -> dict:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100.0 * trainable / total, 4) if total else 0.0,
    }
