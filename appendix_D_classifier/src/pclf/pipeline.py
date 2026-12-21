import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from . import config as C
from .baselines import random_baseline, test_baselines
from .data import TestDataset, load_test, load_train, split_topics
from .evaluate import fold_probabilities, route_by_topic, save_probs, summarise
from .model import get_device
from .train import comparison_plot, run_kfold, save_best_model


def _logged(out_dir, slug):
    path = os.path.join(out_dir, f'training_log_{slug}.json')
    if os.path.exists(path):
        with open(path) as f:
            c = json.load(f)['cv_summary']
        print(f'  Skipping {slug} model (already trained). Loaded from log.')
        return {'mean_acc': c['mean_acc'], 'std_acc': c['std_acc'], 'mean_f1': c['mean_f1'], 'std_f1': c['std_f1']}
    return None


def train_models(out_dir=None):
    """10-fold CV of the Combined, Health and Technology models on the synthetic statements."""
    out_dir = str(out_dir or C.OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f'Using device: {device}')
    df = load_train()
    all_texts, all_labels = (df[C.TEXT_COL].tolist(), df['label'].tolist())
    health_df, tech_df = split_topics(df)
    print(f'\nDataset: {len(df)} total  |  Health: {len(health_df)}  |  Tech: {len(tech_df)}')
    print(f'Label distribution: {dict(pd.Series(all_labels).value_counts().sort_index())}')
    tokenizer = BertTokenizer.from_pretrained(C.BASE_MODEL)
    baseline_res = random_baseline(all_labels, out_dir=out_dir)

    combined_res = _logged(out_dir, 'combined')
    if combined_res is None:
        # this is the main model: health and tech trained together
        combined_res = run_kfold(all_texts, all_labels, tokenizer, device, tag='Combined', out_dir=out_dir)
        save_best_model(combined_res['best_state'], tokenizer, os.path.join(out_dir, 'two_class_model_combined'))
    health_res = _logged(out_dir, 'health')
    if health_res is None:
        # topic-only models are kept for comparison with the combined model
        health_res = run_kfold(health_df[C.TEXT_COL].tolist(), health_df['label'].tolist(), tokenizer, device, tag='Health', out_dir=out_dir)
        save_best_model(health_res['best_state'], tokenizer, os.path.join(out_dir, 'two_class_model_health'))
    tech_res = _logged(out_dir, 'tech')
    if tech_res is None:
        tech_res = run_kfold(tech_df[C.TEXT_COL].tolist(), tech_df['label'].tolist(), tokenizer, device, tag='Tech', out_dir=out_dir)
        save_best_model(tech_res['best_state'], tokenizer, os.path.join(out_dir, 'two_class_model_tech'))

    comparison_plot(combined_res, health_res, tech_res, baseline_res, out_dir)
    print(f"\n{'=' * 60}\n  FINAL SUMMARY\n{'=' * 60}")
    summary = [('Random Baseline', baseline_res), ('Combined (H+T)', combined_res), ('Health Only', health_res), ('Tech Only', tech_res)]
    print(f"  {'Model':<20s}  {'Accuracy':>16s}  {'Macro F1':>16s}")
    print(f"  {'-' * 20}  {'-' * 16}  {'-' * 16}")
    for name, r in summary:
        print(f"  {name:<20s}  {r['mean_acc']:.4f} ± {r['std_acc']:.4f}  {r['mean_f1']:.4f} ± {r['std_f1']:.4f}")
    summary_path = os.path.join(out_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"{'Model':<20s}  {'Accuracy':>16s}  {'Macro F1':>16s}\n")
        f.write(f"{'-' * 20}  {'-' * 16}  {'-' * 16}\n")
        for name, r in summary:
            f.write(f"{name:<20s}  {r['mean_acc']:.4f} ± {r['std_acc']:.4f}  {r['mean_f1']:.4f} ± {r['std_f1']:.4f}\n")
    print(f'\n  Summary saved → {summary_path}')
    print('  All outputs in → ' + out_dir)


def test_models(weights_root=None, out_dir=None):
    """Scores the saved fold models on the TruthSeeker test statements (mean and SD over the ten folds)."""
    weights_root = str(weights_root or C.OUTPUT_DIR)
    out_dir = str(out_dir or C.TEST_OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()
    print(f'Using device: {device}')
    texts, topics, labels, ids = load_test()
    n_samples = len(labels)
    print(f'\nLoaded Test Set: {n_samples} samples')
    unique, counts = np.unique(labels, return_counts=True)
    prior = counts / counts.sum()
    print(f'Distribution: central={counts[0]} ({prior[0]:.1%}), peripheral={counts[1]} ({prior[1]:.1%})')
    results = test_baselines(labels)

    tokenizer = BertTokenizer.from_pretrained(C.BASE_MODEL)
    test_loader = DataLoader(TestDataset(texts, tokenizer), batch_size=16, shuffle=False)
    print('\nEvaluating Combined Model across 10 folds...')
    # average the test score across all saved CV folds
    combined = fold_probabilities(os.path.join(weights_root, 'weights_combined'), test_loader, device)
    print('Evaluating Separate Models (Health/Tech) across 10 folds...')
    health = fold_probabilities(os.path.join(weights_root, 'weights_health'), test_loader, device)
    tech = fold_probabilities(os.path.join(weights_root, 'weights_tech'), test_loader, device)
    # route by the known topic for this comparison
    routed = [route_by_topic(h, t, topics) for h, t in zip(health, tech)]

    for name, plist in [('Combined (H+T)', combined), ('Separate (H/T routed)', routed)]:
        accs = [accuracy_score(labels, p.argmax(1)) for p in plist]
        f1s = [f1_score(labels, p.argmax(1), average='macro', zero_division=0) for p in plist]
        results[name] = {'acc': np.mean(accs), 'acc_std': np.std(accs), 'f1': np.mean(f1s), 'f1_std': np.std(f1s)}

    print(f"\n{'=' * 60}\n  TEST SET FINAL EVALUATION SUMMARY\n{'=' * 60}")
    print(f"  {'Model Approach':<25s}  {'Accuracy':>16s}  {'Macro F1':>16s}")
    print(f"  {'-' * 25}  {'-' * 16}  {'-' * 16}")
    with open(os.path.join(out_dir, 'test_summary.txt'), 'w') as f:
        f.write(f"{'Model Approach':<25s}  {'Accuracy':>16s}  {'Macro F1':>16s}\n")
        f.write(f"{'-' * 25}  {'-' * 16}  {'-' * 16}\n")
        for name, r in results.items():
            line = f"  {name:<25s}  {r['acc']:.4f} ± {r['acc_std']:.4f}  {r['f1']:.4f} ± {r['f1_std']:.4f}"
            print(line)
            f.write(line + '\n')

    names = list(results.keys())
    accs = [results[n]['acc'] for n in names]
    a_err = [results[n]['acc_std'] for n in names]
    f1s = [results[n]['f1'] for n in names]
    f_err = [results[n]['f1_std'] for n in names]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - w / 2, accs, w, yerr=a_err, label='Accuracy', capsize=6, color='#64B5F6', edgecolor='black')
    ax.bar(x + w / 2, f1s, w, yerr=f_err, label='Macro F1', capsize=6, color='#FFB74D', edgecolor='black')
    ax.set_ylabel('Score')
    ax.set_title('Test Set Performance: Baselines vs Trained Models')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'test_performance_plot.png'), dpi=150)
    plt.close(fig)

    # precision-recall and ROC numbers of the combined model (mean ± SD over the ten fold models)
    stats = summarise(labels, combined)
    print('\n  Combined (H+T), mean ± SD over the 10 fold models')
    for k, (m, s) in stats.items():
        print(f'    {k:<14s} {m:.4f} ± {s:.4f}')
    with open(os.path.join(out_dir, 'ten_fold_stats.json'), 'w') as f:
        json.dump({k: {'mean': m, 'sd': s} for k, (m, s) in stats.items()}, f, indent=2)

    # saved scores and predictions, so that figures and tables do not need the weights
    save_probs(os.path.join(out_dir, 'test_probs_combined.npz'), labels, combined)
    save_probs(os.path.join(out_dir, 'test_probs_routed.npz'), labels, routed)
    pred_df = pd.DataFrame({'id': ids, 'topic': topics, 'label': labels})
    for fold in range(C.N_FOLDS):
        pred_df[f'combined_fold{fold + 1:02d}'] = combined[fold].argmax(1)
        pred_df[f'routed_fold{fold + 1:02d}'] = routed[fold].argmax(1)
    pred_df.to_csv(os.path.join(out_dir, 'test_predictions_per_fold.csv'), index=False)
    print(f'\nSaved results to {out_dir}')
    return results
