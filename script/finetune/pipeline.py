"""Full-parameter fine-tuning, validation selection and offline prediction."""

import math
import time

import numpy as np
import torch
import yaml

from ..common import atomic, save_json
from ..early_stopping import EarlyStopping
from ..evaluation import evaluate_predictions
from ..tasks import groups
from ..training import load_checkpoint, previous_losses, require_finite, save_checkpoint
from .qwen3 import NextTrack, pretrained, restore

METHOD = "qwen3_full"


def optimizer_for(model, cfg):
    kwargs = dict(lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(model.parameters(), relative_step=False, scale_parameter=False, **kwargs)
    return torch.optim.AdamW(model.parameters(), foreach=False, **kwargs)


def train_epoch(task, optimizer, positions, cfg, epoch, dtype):
    task.model.train()
    device = task.model.device
    size = cfg["batch_size"]
    update_size = size * cfg["gradient_accumulation_steps"]
    total = 0.0
    for step, window in enumerate(groups(positions, update_size), 1):
        optimizer.zero_grad(set_to_none=True)
        for batch in groups(window, size):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                loss = task.loss(batch)
            value = loss.item()
            require_finite(value, "training loss", METHOD, epoch, step, cfg, dtype)
            total += value * len(batch)
            # Every example has the same number of target tokens. Normalize
            # by the actual window size, including a partial final update.
            (loss * (len(batch) / len(window))).backward()
        norm = torch.nn.utils.clip_grad_norm_(task.model.parameters(), cfg["clip_grad_norm"])
        require_finite(norm, "gradient norm", METHOD, epoch, step, cfg, dtype)
        optimizer.step()
        if step % 100 == 0:
            n = min(step * update_size, len(positions))
            print(f"epoch={epoch} train={n}/{len(positions)} loss={total / n:.6f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return total / len(positions)


@torch.inference_mode()
def validate(task, positions, cfg, epoch):
    task.model.eval()
    total = 0.0
    for step, batch in enumerate(groups(positions, cfg["batch_size"]), 1):
        value = task.loss(batch).item()
        require_finite(value, "validation loss", METHOD, epoch, step, cfg, torch.float32)
        total += value * len(batch)
        if step % 5000 == 0:
            n = min(step * cfg["batch_size"], len(positions))
            print(f"epoch={epoch} validation={n}/{len(positions)} loss={total / n:.6f}", flush=True)
    return total / len(positions)


def train(folder, identity, cfg, split, catalog, device, dtype):
    best, last = folder / "best.pt", folder / "last.pt"
    summary = folder / "training.json"
    stopping = EarlyStopping(cfg["epochs"], cfg["patience"])
    if best.exists() != last.exists():
        raise ValueError(f"Incomplete checkpoints in {folder}. Use a new --name.")
    torch.manual_seed(cfg["seed"])
    epoch = best_epoch = 0
    best_loss = math.inf
    if last.exists():
        saved = load_checkpoint(last, identity, mmap=device.type == "cuda")
        epoch, best_epoch, best_loss = saved["epoch"], saved["best_epoch"], saved["best_loss"]
        if epoch > stopping.max_epochs:
            raise ValueError("Checkpoint exceeds the requested epoch count. Use a new --name.")
        if epoch == stopping.max_epochs or stopping.reached(epoch, best_epoch):
            return {"epochs": epoch, "best_epoch": best_epoch, "best_loss": best_loss}
        model = restore(saved)
    else:
        saved = None
        model = pretrained(cfg, catalog)

    model.requires_grad_(True).to(device)
    if cfg["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    task = NextTrack(model, split, catalog)
    optimizer = optimizer_for(model, cfg)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        # AdamW leaves step counters on the CPU even for CUDA parameters.
        # Release the mapping of last.pt before replacing it on Windows.
        if device.type == "cuda":
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value) and value.device.type == "cpu":
                        state[key] = value.clone()
        del saved
    history = previous_losses(summary, identity, epoch)
    training = split.targets("train")
    validation = split.targets("validation")
    print(f"{METHOD} device={device} dtype={dtype} parameters={model.num_parameters():,}", flush=True)
    for epoch in range(epoch + 1, stopping.max_epochs + 1):
        start = time.monotonic()
        seed = cfg["seed"] + epoch
        torch.manual_seed(seed)
        order = np.random.default_rng(seed).permutation(training)
        loss = train_epoch(task, optimizer, order, cfg, epoch, dtype)
        val = validate(task, validation, cfg, epoch)
        if val < best_loss:
            best_epoch, best_loss = epoch, val
        state = {"identity": identity, "epoch": epoch, "best_epoch": best_epoch,
                 "best_loss": best_loss, "qwen3_config": model.config.to_dict(),
                 "model": model.state_dict()}
        if epoch == best_epoch:
            save_checkpoint(best, state)
        save_checkpoint(last, {**state, "optimizer": optimizer.state_dict()})
        history.append({"epoch": epoch, "train_loss": loss, "validation_loss": val})
        stats = {"epochs": epoch, "validation_loss": val, "best_loss": best_loss,
                 "best_epoch": best_epoch, **stopping.status(epoch, best_epoch)}
        save_json(summary, {**stats, "identity": identity, "history": history})
        stopping.report(epoch, best_epoch, val, time.monotonic() - start)
        if stopping.reached(epoch, best_epoch):
            break
    return stats


def execute(command, folder, snapshot, data, device, dtype):
    split, catalog, inputs = data
    cfg = {**snapshot["experiment"], **snapshot["qwen3"]}
    adjustable = {"epochs", "patience", "device", "ks", "beam_size", "prediction_batch_size"}
    identity = {"method": METHOD, **inputs, "validation_targets": "all_session_next_tracks_v1",
                "training": {k: v for k, v in cfg.items() if k not in adjustable}}

    def rank(positions):
        saved = load_checkpoint(folder / "best.pt", identity, mmap=True)
        model = restore(saved).to(device)
        task = NextTrack(model, split, catalog)
        return task.rank(positions, cfg["beam_size"], max(cfg["ks"]), cfg["prediction_batch_size"])

    if command in ("run", "train"):
        report = train(folder, identity, cfg, split, catalog, device, dtype)
        with atomic(folder / "config.yaml") as stream:
            yaml.safe_dump(snapshot, stream, allow_unicode=True, sort_keys=False)
        if command == "train":
            return report
    return evaluate_predictions(folder, identity, cfg, split, rank, snapshot["min_history"],
                                predict_only=command == "predict")
