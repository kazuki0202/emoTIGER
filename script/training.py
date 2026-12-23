"""Select the lowest validation loss and resume at epoch boundaries."""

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


def load_checkpoint(path, identity):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError(f"Different split, catalogue or model settings in {path}. "
                         "Use a new run with --name.")
    return state


def train(folder, identity, method, cfg, split, catalog, device):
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
    torch.manual_seed(cfg["seed"])
    task = Task(method, cfg, split, catalog, device, saved.get("p5_config") if saved else None)
    task.prepare_training()
    model = task.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if method == "p5" else torch.float16
    amp = cuda and (dtype == torch.float16 or torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        del saved
    for epoch in range(epoch + 1, stopping.max_epochs + 1):
        start = time.monotonic()
        seed = cfg["seed"] + epoch
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model.train()
        hidden = None
        for batch in task.batches(True, rng):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=amp):
                loss, hidden = task.loss(batch, True, rng, hidden)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
            scaler.step(optimizer)
            scaler.update()

        model.eval()
        total = 0.0
        with torch.inference_mode():
            for batch in task.batches(False, rng):
                loss, _ = task.loss(batch, False, rng, None)
                total += loss.item() * len(batch)
        validation = total / len(task.validation)
        if not math.isfinite(validation):
            raise ValueError("Non-finite validation loss")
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
        save_json(folder / "training.json", {**stats, "identity": identity})
        stopping.report(epoch, best_epoch, validation, time.monotonic() - start)
        if stopping.reached(epoch, best_epoch):
            break
    return stats
