"""Select the lowest validation loss and resume at epoch boundaries."""

import json
import math
import random
import time

import torch
from torch.nn.utils import clip_grad_norm_

from .common import atomic, save_json
from .early_stopping import EarlyStopping
from .tasks import Task


def save_checkpoint(path, state):
    with atomic(path, binary=True) as stream:
        torch.save(state, stream)


def load_checkpoint(path, identity, *, mmap=False):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    if state["identity"].get("validation_targets") != identity.get("validation_targets"):
        raise ValueError(f"Different validation targets in {path}. "
                         "Train on all eligible next tracks with a new --name.")
    if state["identity"] != identity:
        raise ValueError(f"Different split, catalogue or model settings in {path}. "
                         "Use a new run with --name.")
    return state


def training_dtype(method, cfg, device):
    """Keep validation in FP32. Only use reduced precision for training."""
    if device.type != "cuda":
        return torch.float32
    if method == "tiger":
        precision = cfg["precision"]
        if precision == "fp32":
            return torch.float32
        if precision == "fp16":
            return torch.float16
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bf16. Use tiger.precision: fp32")
    elif method != "p5":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32


def require_finite(value, stage, method, epoch, batch, cfg, dtype):
    if not math.isfinite(float(value)):
        raise FloatingPointError(
            f"Non-finite {stage} ({method}, epoch={epoch}, batch={batch}, "
            f"lr={cfg['learning_rate']}, dtype={dtype}, value={float(value)}). "
            "The current epoch was not saved. Check the learning rate and precision."
        )


def previous_losses(path, identity, epoch):
    """Keep the recorded epochs when resuming, including a legacy summary."""
    if not epoch or not path.exists():
        return []
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["identity"] != identity or saved["epochs"] > epoch:
        return []
    if "history" in saved:
        return saved["history"]
    values = {saved["best_epoch"]: saved["best_loss"], saved["epochs"]: saved["validation_loss"]}
    return [{"epoch": n, "validation_loss": value} for n, value in values.items()]


def train(folder, identity, method, cfg, split, catalog, device, *, colab=False):
    latest = folder / "last.pt"
    best = folder / "best.pt"
    stopping = EarlyStopping(cfg["epochs"], cfg["patience"])
    epoch = best_epoch = 0
    best_loss = math.inf
    saved = None
    if latest.exists():
        saved = load_checkpoint(latest, identity)
        epoch, best_epoch, best_loss = saved["epoch"], saved["best_epoch"], saved["best_loss"]
        if not best.exists():
            raise ValueError(f"Missing best checkpoint for {latest}")
        if epoch >= stopping.max_epochs or stopping.reached(epoch, best_epoch):
            return {"epochs": epoch, "best_epoch": best_epoch, "best_loss": best_loss}
    elif best.exists():
        raise ValueError(f"Missing resume checkpoint {latest}. Use --name for a new run.")
    summary = folder / "training.json"
    history = previous_losses(summary, identity, epoch)
    torch.manual_seed(cfg["seed"])
    task = Task(method, cfg, split, catalog, device, saved.get("p5_config") if saved else None,
                colab=colab)
    task.prepare_training()
    model = task.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    dtype = training_dtype(method, cfg, device)
    amp = dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    print(f"{method} device={device} dtype={dtype} lr={cfg['learning_rate']}", flush=True)
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        del saved
    for epoch in range(epoch + 1, stopping.max_epochs + 1):
        start = time.monotonic()
        seed = cfg["seed"] + epoch
        torch.manual_seed(seed)
        # The original TIGER sampler counted the first epoch as zero.
        rng = random.Random(seed - 1 if method == "tiger" else seed)
        model.train()
        hidden = None
        train_total = 0.0
        for step, batch in enumerate(task.batches(True, rng), start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                loss, hidden = task.loss(batch, True, rng, hidden)
            value = loss.item()
            require_finite(value, "training loss", method, epoch, step, cfg, dtype)
            train_total += value * len(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
            # GradScaler skips overflowing FP16 updates itself. Unscaled updates
            # must be stopped before they can corrupt parameters and Adam state.
            if not scaler.is_enabled():
                require_finite(norm, "gradient norm", method, epoch, step, cfg, dtype)
            scaler.step(optimizer)
            scaler.update()

        training_seconds = time.monotonic() - start
        model.eval()
        total = 0.0
        with torch.inference_mode():
            for step, batch in enumerate(task.batches(False, rng), start=1):
                loss, _ = task.loss(batch, False, rng, None)
                value = loss.item()
                require_finite(value, "validation loss", method, epoch, step, cfg, torch.float32)
                total += value * len(batch)
        validation = total / len(task.validation)
        validation_seconds = time.monotonic() - start - training_seconds
        if method == "tiger":
            print(f"Epoch {epoch}  train_seconds={training_seconds:.1f}  "
                  f"validation_seconds={validation_seconds:.1f}", flush=True)
        require_finite(validation, "validation loss", method, epoch, step, cfg, torch.float32)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
        stats = {"epochs": epoch, "validation_loss": validation, "best_loss": best_loss,
                 "best_epoch": best_epoch, **stopping.status(epoch, best_epoch)}
        state = {"identity": identity, "epoch": epoch, "best_epoch": best_epoch,
                 "best_loss": best_loss, "model": model.state_dict()}
        if method == "p5":
            state["p5_config"] = model.configuration()
        if epoch == best_epoch:
            save_checkpoint(best, state)
        save_checkpoint(latest, {**state, "optimizer": optimizer.state_dict(),
                                 "scaler": scaler.state_dict()})
        history.append({"epoch": epoch, "train_loss": train_total / len(task.train),
                        "validation_loss": validation})
        save_json(summary, {**stats, "identity": identity, "history": history})
        stopping.report(epoch, best_epoch, validation, time.monotonic() - start)
        if stopping.reached(epoch, best_epoch):
            break
    return stats
