import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from . import config as C

# Gemini baselines (Table 10): mean over five runs and the SDs given in Appendix D
LLM_BASELINES = {
    'Zero-shot Gemini': {'acc': 0.6655, 'acc_std': 0.0165, 'f1': 0.6526, 'f1_std': 0.015},
    'Few-shot Gemini': {'acc': 0.6770, 'acc_std': 0.0131, 'f1': 0.6620, 'f1_std': 0.012},
}


def random_baseline(labels, n_iter=C.RANDOM_ITERS, out_dir=None):
    labels_arr = np.array(labels)
    unique, counts = np.unique(labels_arr, return_counts=True)
    prior = counts / counts.sum()
    rng = np.random.default_rng(seed=42)
    accs, f1s = ([], [])
    # random guesses are matched to the dataset class ratio
    for _ in range(n_iter):
        preds = rng.choice(unique, size=len(labels_arr), p=prior)
        accs.append(accuracy_score(labels_arr, preds))
        f1s.append(f1_score(labels_arr, preds, average='macro', zero_division=0))
    mean_acc, std_acc = (np.mean(accs), np.std(accs))
    mean_f1, std_f1 = (np.mean(f1s), np.std(f1s))
    print(f"\n{'=' * 60}\n  Random Baseline ({n_iter} iterations)\n{'=' * 60}")
    print(f'    Accuracy : {mean_acc:.4f} ± {std_acc:.4f}')
    print(f'    Macro F1 : {mean_f1:.4f} ± {std_f1:.4f}')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(['Random'], [mean_acc], yerr=[std_acc], capsize=8, color='#7986CB', edgecolor='black')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Random Baseline — Accuracy')
    axes[0].set_ylim(0, 1)
    axes[1].bar(['Random'], [mean_f1], yerr=[std_f1], capsize=8, color='#EF9A9A', edgecolor='black')
    axes[1].set_ylabel('Macro F1')
    axes[1].set_title('Random Baseline — Macro F1')
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    path = os.path.join(out_dir or C.OUTPUT_DIR, 'random_baseline.png')
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f'    Saved → {path}')
    return {'mean_acc': mean_acc, 'std_acc': std_acc, 'mean_f1': mean_f1, 'std_f1': std_f1}


def test_baselines(labels, n_iter=100):
    labels = np.array(labels)
    n_samples = len(labels)
    unique, counts = np.unique(labels, return_counts=True)
    prior = counts / counts.sum()
    rng = np.random.default_rng(seed=42)
    # simple baselines to check if BERT is actually doing better
    u_acc, u_f1 = ([], [])
    for _ in range(n_iter):
        p = rng.choice([0, 1], size=n_samples, p=[0.5, 0.5])
        u_acc.append(accuracy_score(labels, p))
        u_f1.append(f1_score(labels, p, average='macro', zero_division=0))
    s_acc, s_f1 = ([], [])
    for _ in range(n_iter):
        p = rng.choice(unique, size=n_samples, p=prior)
        s_acc.append(accuracy_score(labels, p))
        s_f1.append(f1_score(labels, p, average='macro', zero_division=0))
    maj_p = np.ones(n_samples, dtype=int)
    maj_acc = accuracy_score(labels, maj_p)
    maj_f1 = f1_score(labels, maj_p, average='macro', zero_division=0)
    return {'Uniform Random': {'acc': np.mean(u_acc), 'acc_std': np.std(u_acc), 'f1': np.mean(u_f1), 'f1_std': np.std(u_f1)},
            'Stratified Random': {'acc': np.mean(s_acc), 'acc_std': np.std(s_acc), 'f1': np.mean(s_f1), 'f1_std': np.std(s_f1)},
            'Majority (Periph)': {'acc': maj_acc, 'acc_std': 0.0, 'f1': maj_f1, 'f1_std': 0.0}}
