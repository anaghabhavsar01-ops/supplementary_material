import copy
import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import get_cosine_schedule_with_warmup

from . import config as C
from .data import HeadlineDataset
from .model import BertClassifier


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    criterion, total_loss = (nn.CrossEntropyLoss(), 0.0)
    for batch in loader:
        ids, mask = (batch['input_ids'].to(device), batch['attention_mask'].to(device))
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        loss = criterion(model(ids, mask), labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), C.MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = ([], [])
    with torch.no_grad():
        for batch in loader:
            ids, mask = (batch['input_ids'].to(device), batch['attention_mask'].to(device))
            preds = model(ids, mask).argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['label'].numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return (acc, f1, np.array(all_preds), np.array(all_labels))


def train_fold(dataset, train_idx, val_idx, device, fold_num, tag, weights_dir):
    fold_path = os.path.join(weights_dir, f'fold_{fold_num:02d}_model.pt')
    result_path = os.path.join(weights_dir, f'fold_{fold_num:02d}_result.json')
    # a fold that is already finished is loaded back (useful when a session drops)
    if os.path.exists(fold_path) and os.path.exists(result_path):
        with open(result_path) as f:
            r = json.load(f)
        print(f'    [{tag}] Fold {fold_num:02d} already done  acc={r["val_acc"]:.4f}  f1={r["val_f1"]:.4f}')
        state = torch.load(fold_path, map_location='cpu')
        return (r['val_acc'], r['val_f1'], np.array(r['val_preds']), np.array(r['val_true']), state, r['record'])

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=C.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=C.BATCH_SIZE, shuffle=False)
    model = BertClassifier(num_classes=2, dropout_rate=C.DROPOUT_RATE).to(device)
    optimizer = AdamW(model.parameters(), lr=C.LEARNING_RATE, weight_decay=C.WEIGHT_DECAY)
    total_steps = len(train_loader) * C.EPOCHS
    warmup_steps = math.ceil(C.WARMUP_RATIO * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    best_val_acc, no_improve, best_state = (0.0, 0, None)
    epoch_log = []
    t0 = time.time()
    for epoch in range(1, C.EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device)
        epoch_log.append({'epoch': epoch, 'train_loss': round(train_loss, 6), 'val_acc': round(val_acc, 4), 'val_f1': round(val_f1, 4)})
        print(f'    [{tag}] Fold {fold_num:02d}  Epoch {epoch:02d}/{C.EPOCHS}  loss={train_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}')
        if val_acc > best_val_acc:
            # keep the best fold weights, not just the last epoch
            best_val_acc, no_improve = (val_acc, 0)
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_improve += 1
            if no_improve >= C.PATIENCE:
                print(f'    [{tag}] Fold {fold_num:02d}  Early stop at epoch {epoch}')
                break
    elapsed = time.time() - t0
    torch.save(best_state, fold_path)
    model.load_state_dict(best_state)
    val_acc, val_f1, val_preds, val_true = evaluate(model, val_loader, device)
    train_acc, train_f1, _, _ = evaluate(model, train_loader, device)
    cm = confusion_matrix(val_true, val_preds, labels=[0, 1])
    fold_record = {'fold': fold_num, 'train_samples': len(train_idx), 'val_samples': len(val_idx), 'best_epoch': epoch_log[np.argmax([e['val_acc'] for e in epoch_log])]['epoch'], 'total_epochs': len(epoch_log), 'elapsed_sec': round(elapsed, 1), 'train_acc': round(train_acc, 4), 'train_f1': round(train_f1, 4), 'val_acc': round(val_acc, 4), 'val_f1': round(val_f1, 4), 'confusion_matrix': cm.tolist(), 'weights_path': fold_path, 'epoch_log': epoch_log}
    print(f'    [{tag}] Fold {fold_num:02d} DONE  acc={val_acc:.4f}  f1={val_f1:.4f}  ({elapsed:.0f}s)  weights → {fold_path}\n')
    with open(result_path, 'w') as f:
        json.dump({'val_acc': float(val_acc), 'val_f1': float(val_f1), 'val_preds': [int(x) for x in val_preds],
                   'val_true': [int(x) for x in val_true], 'record': fold_record}, f)
    return (val_acc, val_f1, val_preds, val_true, best_state, fold_record)


def run_kfold(texts, labels, tokenizer, device, tag='Combined', out_dir=None):
    out_dir = str(out_dir or C.OUTPUT_DIR)
    dataset = HeadlineDataset(texts, labels, tokenizer, C.MAX_SEQ_LEN)
    labels_arr = np.array(labels)
    tag_slug = tag.lower().replace(' ', '_')
    weights_dir = os.path.join(out_dir, f'weights_{tag_slug}')
    os.makedirs(weights_dir, exist_ok=True)
    # stratified folds keep central/peripheral balance in each split
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=42)
    fold_accs, fold_f1s, all_preds, all_true = ([], [], [], [])
    best_acc, best_state = (0.0, None)
    fold_records = []
    print(f"\n{'=' * 60}")
    print(f'  {tag}  —  {C.N_FOLDS}-fold cross-validation  ({len(texts)} samples)')
    print(f"{'=' * 60}")
    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels_arr), 1):
        acc, f1, preds, true, state, record = train_fold(dataset, train_idx, val_idx, device, fold, tag, weights_dir)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        all_preds.extend(preds)
        all_true.extend(true)
        fold_records.append(record)
        if acc > best_acc:
            best_acc, best_state = (acc, state)
    mean_acc, std_acc = (np.mean(fold_accs), np.std(fold_accs))
    mean_f1, std_f1 = (np.mean(fold_f1s), np.std(fold_f1s))
    print(f'\n  {tag} CV Results:  Acc={mean_acc:.4f}±{std_acc:.4f}  F1={mean_f1:.4f}±{std_f1:.4f}')
    report = classification_report(all_true, all_preds, target_names=C.CLASS_NAMES, digits=4, zero_division=0)
    print(f'\n  {tag} — Aggregated Classification Report:\n{report}')
    cm = confusion_matrix(all_true, all_preds, labels=[0, 1])
    plot_confusion_matrix(cm, C.CLASS_NAMES, title=f'{tag} — {C.N_FOLDS}-Fold CV  (acc={mean_acc:.4f}±{std_acc:.4f})', save_path=os.path.join(out_dir, f'cm_{tag_slug}.png'))
    log = {'model_tag': tag, 'n_folds': C.N_FOLDS, 'n_samples': len(texts), 'hyperparameters': {'epochs': C.EPOCHS, 'batch_size': C.BATCH_SIZE, 'lr': C.LEARNING_RATE, 'weight_decay': C.WEIGHT_DECAY, 'dropout': C.DROPOUT_RATE, 'max_grad_norm': C.MAX_GRAD_NORM, 'warmup_ratio': C.WARMUP_RATIO, 'patience': C.PATIENCE, 'max_seq_len': C.MAX_SEQ_LEN}, 'cv_summary': {'mean_acc': round(mean_acc, 4), 'std_acc': round(std_acc, 4), 'mean_f1': round(mean_f1, 4), 'std_f1': round(std_f1, 4)}, 'aggregated_confusion_matrix': cm.tolist(), 'aggregated_classification_report': report, 'folds': fold_records}
    log_path = os.path.join(out_dir, f'training_log_{tag_slug}.json')
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'    Training log saved → {log_path}')
    return {'fold_accs': fold_accs, 'fold_f1s': fold_f1s, 'mean_acc': mean_acc, 'std_acc': std_acc, 'mean_f1': mean_f1, 'std_f1': std_f1, 'best_state': best_state, 'weights_dir': weights_dir}


def plot_confusion_matrix(cm, class_names, title, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'    Saved → {save_path}')


def comparison_plot(combined_res, health_res, tech_res, baseline_res, out_dir=None):
    names = ['Random\nBaseline', 'Combined\n(H+T)', 'Health\nOnly', 'Tech\nOnly']
    accs = [baseline_res['mean_acc'], combined_res['mean_acc'], health_res['mean_acc'], tech_res['mean_acc']]
    errs = [baseline_res['std_acc'], combined_res['std_acc'], health_res['std_acc'], tech_res['std_acc']]
    f1s = [baseline_res['mean_f1'], combined_res['mean_f1'], health_res['mean_f1'], tech_res['mean_f1']]
    f1e = [baseline_res['std_f1'], combined_res['std_f1'], health_res['std_f1'], tech_res['std_f1']]
    x, w = (np.arange(len(names)), 0.35)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, accs, w, yerr=errs, label='Accuracy', capsize=6, color='#64B5F6', edgecolor='black')
    ax.bar(x + w / 2, f1s, w, yerr=f1e, label='Macro F1', capsize=6, color='#FFB74D', edgecolor='black')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — 10-Fold CV')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(str(out_dir or C.OUTPUT_DIR), 'model_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f'\n    Saved comparison plot → {path}')


def save_best_model(state, tokenizer, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, 'model.pt'))
    tokenizer.save_pretrained(save_dir)
    print(f'    Overall best model saved → {save_dir}/')
