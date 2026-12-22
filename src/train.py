"""Epoch-boundary resume, including scheduler, optimizer and AMP state."""

import gc
import math

import torch
from torch import nn
from tqdm.auto import tqdm

from .dataset import loader
from .models import build, train_mode
from .utils import load_pt, save_json, save_pt, seed_all


def epoch(net, batches, device, loss_fn, optimizer=None, scaler=None):
    train = optimizer is not None
    total = 0.0
    for x, y in tqdm(
        batches, desc="Train" if train else "Validate", leave=False, disable=len(batches) < 10
    ):
        x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with (
            torch.set_grad_enabled(train),
            torch.autocast(device.type, enabled=device.type == "cuda"),
        ):
            logits = net(x).flatten()
            loss = loss_fn(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total += float(loss.detach()) * len(y)
    return total / len(batches.dataset)


def fit(stage, df, cfg, out, device):
    last = out / f"checkpoints/{stage}.last.pt"
    best = out / f"checkpoints/{stage}.best.pt"
    history_file = out / f"logs/{stage}.json"
    state = load_pt(last) if last.exists() else None
    if state:
        if state["run"] != out.name or state["stage"] != stage:
            raise ValueError("Incompatible checkpoint")
        if not best.exists():
            raise ValueError("Best checkpoint missing. Restore the matching run.")
        if state["done"]:
            save_json(history_file, state["history"])
            return state["history"]
    batch = state["batch"] if state else cfg["batch"]
    while True:
        try:
            return _fit(stage, df, {**cfg, "batch": batch}, out, device, last, best, history_file)
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or batch <= 1:
                raise
        batch = max(1, batch // 2)
        print("Retrying from the last complete epoch, batch size", batch)
        gc.collect()
        torch.cuda.empty_cache()


def _fit(stage, df, cfg, out, device, last, best, history_file):
    seed_all(cfg["seed"])
    net = build(stage, pretrained=stage == "frozen" and not last.exists())
    if stage == "finetune" and not last.exists():
        parent = load_pt(out / "checkpoints/frozen.best.pt")
        if parent["run"] != out.name:
            raise ValueError("Mismatched transfer checkpoint")
        net.load_state_dict(parent["model"])
    net.to(device)
    train = df[df.split == "train"]
    val = df[df.split == "val"]
    pos = float(train.label.sum())
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([(len(train) - pos) / pos], device=device)
    )
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=cfg["lr"][stage],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=1, factor=0.4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    minimum = math.inf
    stale = 0
    if last.exists():
        state = load_pt(last)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if device.type == "cuda" and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        history, minimum, stale = state["history"], state["minimum"], state["stale"]
    train_batches = loader(train, cfg, True)
    val_batches = loader(val, cfg)
    for i in range(len(history), cfg["epochs"][stage]):
        seed_all(cfg["seed"] + i)
        train_mode(net, stage)
        tr = epoch(net, train_batches, device, criterion, optimizer, scaler)
        net.eval()
        vl = epoch(net, val_batches, device, criterion)
        history.append(
            dict(
                epoch=i + 1,
                train=tr,
                val=vl,
                lr=optimizer.param_groups[0]["lr"],
                batch=cfg["batch"],
            )
        )
        scheduler.step(vl)
        meta = dict(
            stage=stage, run=out.name, model=net.state_dict(), epoch=i + 1, fixture=cfg["smoke"]
        )
        if vl < minimum:
            minimum, stale = vl, 0
            save_pt(best, meta)
        else:
            stale += 1
        done = stale >= cfg["patience"] or i + 1 == cfg["epochs"][stage]
        save_pt(
            last,
            dict(
                **meta,
                history=history,
                minimum=minimum,
                stale=stale,
                done=done,
                batch=cfg["batch"],
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
            ),
        )
        save_json(history_file, history)
        print(stage, i + 1, "completed" if cfg["smoke"] else f"train={tr:.4f} validation={vl:.4f}")
        if done:
            break
    return history
