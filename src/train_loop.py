"""Shared causal-LM loop. The caller decides the text and which tokens are supervised."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from collate import encode_pair, supervised_token_count
from data_utils import cpt_strings, load_image, load_jsonl, repeat_variants, sft_strings
from model_setup import save_adapter, trainable_report


def prepare_threads(num_threads: int) -> None:
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    # Keep the laptop awake for the duration of this process only.
    try:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def example_text(stage: str, row: dict, processor) -> tuple[str, str]:
    if stage == "cpt":
        return cpt_strings(row["target"])
    if stage == "sft":
        return sft_strings(processor, row["question"], row["answer"])
    raise ValueError(f"Unknown stage: {stage}")


def learning_rate(step: int, total: int, base: float, warmup_ratio: float) -> float:
    import math

    warm = max(1, int(total * warmup_ratio))
    if step < warm:
        return base * float(step + 1) / float(warm)
    progress = (step - warm) / float(max(1, total - warm))
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def snapshot_trainable(model) -> dict:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def restore_trainable(model, state: dict) -> None:
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in state.items():
            named[name].copy_(tensor)


def _visual_eval(model) -> None:
    for name, module in model.named_modules():
        if name.split(".")[-1] == "visual":
            module.eval()


def describe_mask(processor, encoded, output_path: Path) -> dict:
    labels = encoded["labels"][0]
    ids = encoded["input_ids"][0]
    prompt_len = int(encoded["prompt_len"].item())
    supervised = ids[labels != -100]
    masked = ids[:prompt_len]
    info = {
        "sequence_length": int(ids.shape[0]),
        "prompt_tokens": prompt_len,
        "supervised_tokens": supervised_token_count(labels),
        "masked_preview": processor.tokenizer.decode(masked, skip_special_tokens=False)[:400],
        "supervised_preview": processor.tokenizer.decode(supervised, skip_special_tokens=False)[:400],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def train(model, processor, config: dict, evaluate=None) -> dict:
    """Train one stage. ``evaluate(model, epoch)`` returns the selection metric."""
    stage = config["stage"]
    data_root = Path(config["data_root"])
    rows = load_jsonl(data_root / config["train_file"])
    if config.get("repeat_variants"):
        before = len(rows)
        rows = repeat_variants(rows, data_root)
        print(f"variant repeat: {before} rows -> {len(rows)} rows", flush=True)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(config["seed"]))
    report = trainable_report(model)
    (output_dir / "trainable.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    base_lr = float(config["learning_rate"])
    optimizer = torch.optim.AdamW(parameters, lr=base_lr, weight_decay=float(config["weight_decay"]))
    epochs = int(config["epochs"])
    total_steps = epochs * len(rows)
    warmup_ratio = float(config.get("warmup_ratio", 0.0))
    log_path = output_dir / "train_log.jsonl"
    log_every = int(config["log_every"])
    grad_clip = float(config["grad_clip"])
    patience = int(config.get("patience", 1))
    start_epoch = int(config.get("start_epoch", 0))
    step = start_epoch * len(rows)
    started = time.time()
    best_metric = config.get("best_metric")
    best_epoch = config.get("best_epoch")
    best_state = snapshot_trainable(model) if start_epoch else None
    stale = 0
    epochs_ran = start_epoch
    model.train()
    _visual_eval(model)
    if start_epoch:
        print(
            f"resuming at epoch {start_epoch + 1}/{epochs} from step {step}, "
            f"best epoch {best_epoch} metric {best_metric}",
            flush=True,
        )

    for epoch in range(start_epoch, epochs):
        order = list(range(len(rows)))
        random.Random(int(config["seed"]) + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_started = time.time()
        for index, row_index in enumerate(order, start=1):
            row = rows[row_index]
            image = load_image(data_root, row["image"])
            prefix, full = example_text(stage, row, processor)
            encoded = encode_pair(processor, image, prefix, full)
            if step == 0:
                mask_info = describe_mask(processor, encoded, output_dir / "loss_mask_example.json")
                print(
                    f"mask check: seq={mask_info['sequence_length']} "
                    f"supervised={mask_info['supervised_tokens']} "
                    f"preview={mask_info['supervised_preview']!r}",
                    flush=True,
                )
            batch = {
                key: value
                for key, value in encoded.items()
                if key not in {"prompt_len"} and torch.is_tensor(value)
            }
            lr = learning_rate(step, total_steps, base_lr, warmup_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
            optimizer.step()
            step += 1
            value = float(loss.detach().item())
            epoch_loss += value
            if step % log_every == 0 or index == len(order):
                record = {
                    "stage": stage,
                    "epoch": epoch + 1,
                    "step": step,
                    "epoch_index": index,
                    "epoch_size": len(order),
                    "loss": round(value, 6),
                    "epoch_mean_loss": round(epoch_loss / index, 6),
                    "lr": round(lr, 8),
                    "seconds": round(time.time() - started, 1),
                    "seconds_per_step": round((time.time() - started) / step, 2),
                }
                print(
                    f"epoch {epoch + 1}/{epochs} step {index}/{len(order)} "
                    f"loss {value:.4f} mean {record['epoch_mean_loss']:.4f} "
                    f"({record['seconds_per_step']:.1f}s/step)",
                    flush=True,
                )
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            del outputs, loss, batch, encoded, image
        epochs_ran = epoch + 1
        mean_loss = epoch_loss / max(1, len(order))
        print(f"epoch {epochs_ran} train loss {mean_loss:.4f} in {(time.time() - epoch_started) / 60:.1f} min", flush=True)
        metric = None
        if evaluate is not None:
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True
            metric = float(evaluate(model, processor, epochs_ran))
            if hasattr(model, "config"):
                model.config.use_cache = False
            model.train()
            _visual_eval(model)
            print(f"epoch {epochs_ran} validation metric {metric:.4f}", flush=True)
        improved = best_metric is None or (metric is not None and metric > best_metric)
        if metric is None or improved:
            best_metric = metric
            best_epoch = epochs_ran
            best_state = snapshot_trainable(model)
            stale = 0
            save_adapter(model, processor, output_dir)
        else:
            stale += 1
            if stale >= patience:
                print(f"validation did not improve for {stale} epoch; keeping epoch {best_epoch}", flush=True)
                break

    if best_state is not None:
        restore_trainable(model, best_state)
        save_adapter(model, processor, output_dir)
    summary = {
        "stage": stage,
        "epochs_configured": epochs,
        "start_epoch": start_epoch + 1,
        "epochs_ran": epochs_ran,
        "selected_epoch": best_epoch,
        "selection_metric": best_metric,
        "steps": step,
        "examples_per_epoch": len(rows),
        "minutes": round((time.time() - started) / 60.0, 2),
        "learning_rate": base_lr,
        "weight_decay": float(config["weight_decay"]),
        "warmup_ratio": warmup_ratio,
        "schedule": "cosine",
        "repeat_variants": bool(config.get("repeat_variants")),
        **report,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
