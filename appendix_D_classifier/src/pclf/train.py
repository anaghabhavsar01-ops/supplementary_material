import copy
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from .model import BertClassifier, make_loader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_proba(model, loader, device):
    """Return softmax probabilities [n, 2] and labels in loader order."""
    model.eval()
    probs, labels = [], []
    for ids, mask, y in loader:
        logits = model(ids.to(device), mask.to(device))
        probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def _epoch(model, loader, opt, sched, device, cfg, scaler):
    model.train()
    crit = nn.CrossEntropyLoss()
    total = 0.0
    use_amp = cfg.use_amp and device.type == "cuda"
    for ids, mask, y in loader:
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        opt.zero_grad()
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(ids, mask), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            loss = crit(model(ids, mask), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
        sched.step()
        total += loss.item()
    return total / len(loader)


def train_model(train_texts, train_labels, val_texts, val_labels, tokenizer, cfg, seed, device,
                tag="", verbose=True):
    """Train one model; keep the epoch with the highest validation accuracy (as the original did).
    Returns (model_with_best_weights, history dict)."""
    set_seed(seed)
    model = BertClassifier(cfg.model_name, 2, cfg.dropout).to(device)
    tl = make_loader(train_texts, train_labels, tokenizer, cfg.batch_size, cfg.max_seq_len, True, seed)
    vl = make_loader(val_texts, val_labels, tokenizer, cfg.batch_size, cfg.max_seq_len, False)
    opt = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = len(tl) * cfg.epochs
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda") if (cfg.use_amp and device.type == "cuda") else None

    best_acc, best_state, no_imp, best_epoch = 0.0, None, 0, 0
    log = []
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        loss = _epoch(model, tl, opt, sched, device, cfg, scaler)
        p, y = predict_proba(model, vl, device)
        pred = p.argmax(1)
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, average="macro", zero_division=0)
        log.append({"epoch": epoch, "train_loss": loss, "val_acc": acc, "val_f1": f1})
        if verbose:
            print(f"  [{tag}] epoch {epoch:02d}/{cfg.epochs} loss={loss:.4f} val_acc={acc:.4f} val_f1={f1:.4f}")
        if acc > best_acc:
            best_acc, best_epoch, no_imp = acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if no_imp >= cfg.patience:
                if verbose:
                    print(f"  [{tag}] early stop at epoch {epoch}")
                break
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"epochs_run": len(log), "best_epoch": best_epoch, "best_val_acc": best_acc,
                   "seconds": time.time() - t0, "log": log}
