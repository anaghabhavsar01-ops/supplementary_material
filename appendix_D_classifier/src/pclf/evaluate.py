import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, roc_auc_score, roc_curve)

from . import config as C
from .baselines import LLM_BASELINES
from .model import BertClassifier

BLUE, ORANGE, GREY = '#0072B2', '#D55E00', '#7f7f7f'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})


def get_predictions(model, loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            out = model(ids, mask)
            preds.extend(out.argmax(dim=-1).cpu().numpy())
    return np.array(preds)


def get_probabilities(model, loader, device):
    # softmax scores [P(central), P(peripheral)] for every test statement
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            out = model(ids, mask)
            probs.append(torch.softmax(out, dim=-1).cpu().numpy())
    return np.concatenate(probs)


def fold_probabilities(weights_dir, loader, device, n_folds=None):
    # test scores of every saved CV fold model
    all_probs = []
    for fold in range(1, (n_folds or C.N_FOLDS) + 1):
        model = BertClassifier().to(device)
        weight_path = os.path.join(weights_dir, f'fold_{fold:02d}_model.pt')
        model.load_state_dict(torch.load(weight_path, map_location=device))
        all_probs.append(get_probabilities(model, loader, device))
    return all_probs


def route_by_topic(probs_health, probs_tech, topics):
    is_health = np.array([t == 'health' for t in topics])[:, None]
    return np.where(is_health, probs_health, probs_tech)


def mean_sd(values):
    return float(np.mean(values)), float(np.std(values))


def fold_scores(y, probs):
    y = np.asarray(y)
    pred = probs.argmax(1)
    both = np.stack([(y == 0), (y == 1)], 1).astype(int).ravel()
    return {'acc': accuracy_score(y, pred),
            'f1': f1_score(y, pred, average='macro', zero_division=0),
            'ap_central': average_precision_score(y == 0, probs[:, 0]),
            'ap_peripheral': average_precision_score(y == 1, probs[:, 1]),
            'ap_micro': average_precision_score(both, probs.ravel()),
            'roc_auc': roc_auc_score(y, probs[:, 1])}


def summarise(y, probs_list):
    rows = [fold_scores(y, p) for p in probs_list]
    return {k: mean_sd([r[k] for r in rows]) for k in rows[0]}


def save_probs(path, y, probs_list):
    np.savez(path, y=np.asarray(y), **{f'f{i:02d}': p for i, p in enumerate(probs_list, 1)})


def load_probs(path):
    z = np.load(path)
    P = [z[k] for k in sorted(k for k in z.files if k.startswith('f'))]
    return z['y'].astype(int), P


# ------------------------------------------------------------------ figures
def bars(path, title, labels, a, f, a_sd, f_sd, size):
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(labels))
    w = 0.38
    for off, v, sd, c, nm in [(-w / 2, a, a_sd, BLUE, 'Accuracy'), (w / 2, f, f_sd, ORANGE, 'Macro F1')]:
        ax.bar(x + off, v, w, color=c, label=nm, yerr=sd, capsize=3,
               error_kw={'elinewidth': 1.2, 'capthick': 1.2, 'ecolor': 'black'})
        for xi, vi, si in zip(x + off, v, sd if sd else [0] * len(v)):
            ax.text(xi, vi + (si or 0) + 0.012, '%.2f' % vi, ha='center', va='bottom', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.set_title(title, fontsize=12)
    ax.yaxis.grid(True, color='#eeeeee')
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper left', ncol=2, handlelength=2.5, columnspacing=3)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def band(ax, gx, curves, label, color):
    arr = np.array(curves)
    m, s = arr.mean(0), arr.std(0)
    ax.plot(gx, m, color=color, lw=2.2, label=label)
    ax.fill_between(gx, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.18, lw=0)


def pr_on_grid(ytrue, score, grid):
    pr, rc, _ = precision_recall_curve(ytrue, score)
    # precision attainable at recall >= r
    return np.array([pr[rc >= r].max() if (rc >= r).any() else 0.0 for r in grid])


def load_routed_points(path):
    if path is None or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def make_figures(npz_path, out_dir=None, routed_probs=None, routed_points=None):
    """Writes the six classifier figures of Appendix D from the saved test scores of the ten fold models.
    Topic-routed curves come from routed_probs (list of ten score arrays) or, if those are not available,
    from the curve points stored in routed_points (topic_routed_curves.json)."""
    out_dir = str(out_dir or C.FIG_DIR)
    os.makedirs(out_dir, exist_ok=True)
    y, P = load_probs(npz_path)
    assert len(P) == C.N_FOLDS and all(p.shape == (len(y), 2) for p in P)
    pred = [p.argmax(1) for p in P]
    acc = mean_sd([accuracy_score(y, q) for q in pred])
    f1m = mean_sd([f1_score(y, q, average='macro') for q in pred])
    print('BERT accuracy %.4f ± %.4f   macro F1 %.4f ± %.4f' % (*acc, *f1m))

    # Figure 12: Gemini baselines (Table 10) next to the fine-tuned model
    zs, fs = LLM_BASELINES['Zero-shot Gemini'], LLM_BASELINES['Few-shot Gemini']
    bars(os.path.join(out_dir, 'LLMvsBert_Baselines.png'), 'LLM baselines vs. fine-tuned BERT (mean +/- SD)',
         ['Zero-shot Gemini', 'Few-shot Gemini', 'Fine-tuned BERT\n(10-fold mean)'],
         [zs['acc'], fs['acc'], acc[0]], [zs['f1'], fs['f1'], f1m[0]],
         [zs['acc_std'], fs['acc_std'], acc[1]], [zs['f1_std'], fs['f1_std'], f1m[1]], (6.27, 3.67))

    # Figure 13: statistical baselines (Table 11) next to the fine-tuned model
    from .baselines import test_baselines
    b = test_baselines(y)
    names = ['Uniform Random', 'Stratified Random', 'Majority (Periph)']
    bars(os.path.join(out_dir, 'Baseline_Performances.png'), 'Statistical baselines vs. fine-tuned BERT',
         ['Uniform\nrandom', 'Stratified\nrandom', 'Majority\n(peripheral)', 'Fine-tuned BERT\n(10-fold mean)'],
         [round(b[n]['acc'], 2) for n in names] + [acc[0]], [round(b[n]['f1'], 2) for n in names] + [f1m[0]],
         None, None, (6.87, 3.67))

    # Figure 14: curves, mean over the fold models with a +/-1 SD band
    grid = np.linspace(0, 1, 501)
    pts = routed_points['curves'] if routed_points else None
    metric = routed_points['metric'] if routed_points else None
    n = len(y)
    n_c = int((y == 0).sum())
    n_p = n - n_c
    both = np.stack([(y == 0), (y == 1)], 1).astype(int).ravel()

    def routed(ax, key, curve_fn, score_fn, ap_fn):
        if routed_probs is not None:
            aps = [ap_fn(p) for p in routed_probs]
            m, s = mean_sd(aps)
            band(ax, grid, [curve_fn(p) for p in routed_probs],
                 'Topic-routed models, mean over 10 folds (AP = %.3f \u00b1 %.3f)' % (m, s), ORANGE)
        elif pts is not None:
            t = np.array(pts[key])
            ax.plot(t[:, 0], t[:, 1], color=ORANGE, lw=2.0,
                    label='Topic-routed models, single run (AP = %.3f)' % metric[key])

    def pr_figure(fn, key, title, ytrue, score_fn, prevalence, ap_fn):
        aps = [ap_fn(p) for p in P]
        ap_m, ap_s = mean_sd(aps)
        fig, ax = plt.subplots(figsize=(6.6, 5.1))
        curve = lambda p: pr_on_grid(ytrue, score_fn(p), grid)
        band(ax, grid, [curve(p) for p in P],
             'Combined model, mean over 10 folds (AP = %.3f \u00b1 %.3f)' % (ap_m, ap_s), BLUE)
        routed(ax, key, curve, score_fn, ap_fn)
        ax.axhline(prevalence, color=GREY, ls='--', lw=2, label='Random baseline (AP = %.3f)' % prevalence)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.grid(True, color='#e6e6e6')
        ax.set_xlabel('Recall (Sensitivity)')
        ax.set_ylabel('Precision (Positive Predictive Value)')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='lower left', fontsize=9, frameon=True)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fn), dpi=200)
        plt.close(fig)
        print('%s  AP %.4f ± %.4f' % (fn, ap_m, ap_s))

    pr_figure('auprc_curve_central.png', 'auprc_curve_central', 'Precision-Recall Curve (Target: Central Route)',
              (y == 0).astype(int), lambda p: p[:, 0], n_c / n, lambda p: average_precision_score(y == 0, p[:, 0]))
    pr_figure('auprc_curve_peripheral.png', 'auprc_curve_peripheral', 'Precision-Recall Curve (Target: Peripheral Route)',
              (y == 1).astype(int), lambda p: p[:, 1], n_p / n, lambda p: average_precision_score(y == 1, p[:, 1]))
    pr_figure('auprc_curve_micro.png', 'auprc_curve_micro', 'Micro-Averaged Precision-Recall Curve',
              both, lambda p: p.ravel(), 0.5, lambda p: average_precision_score(both, p.ravel()))

    # ROC curve (positive class = peripheral)
    def roc_on_grid(p):
        f, t, _ = roc_curve(y, p[:, 1])
        return np.interp(grid, f, t)

    aucs = [roc_auc_score(y, p[:, 1]) for p in P]
    am, asd = mean_sd(aucs)
    fig, ax = plt.subplots(figsize=(6, 6))
    band(ax, grid, [roc_on_grid(p) for p in P],
         'Combined model, mean over 10 folds (AUC = %.3f \u00b1 %.3f)' % (am, asd), BLUE)
    if routed_probs is not None:
        m, s = mean_sd([roc_auc_score(y, p[:, 1]) for p in routed_probs])
        band(ax, grid, [roc_on_grid(p) for p in routed_probs],
             'Topic-routed models, mean over 10 folds (AUC = %.3f \u00b1 %.3f)' % (m, s), ORANGE)
    elif pts is not None:
        t = np.array(pts['ROC_Curve'])
        ax.plot(t[:, 0], t[:, 1], color=ORANGE, lw=2.0,
                label='Topic-routed models, single run (AUC = %.3f)' % metric['ROC_Curve'])
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=2, label='Random baseline (AUC = 0.500)')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, color='#e6e6e6')
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity)')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontweight='bold')
    ax.legend(loc='lower right', fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'ROC_Curve.png'), dpi=200)
    plt.close(fig)
    print('ROC_Curve.png  AUC %.4f ± %.4f' % (am, asd))
    print('saved 6 figures in', out_dir)
