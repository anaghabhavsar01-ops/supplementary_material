"""Baselines evaluated on the TruthSeeker test set."""
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .data import CENTRAL, PERIPHERAL


def statistical_baselines(y, n_iter=100, seed=42):
    """Exactly the procedure in test_evaluation.py: one RNG (seed 42), the uniform loop first,
    then the stratified loop; the majority baseline predicts 'peripheral' for every item."""
    y = np.asarray(y)
    n = len(y)
    uniq, counts = np.unique(y, return_counts=True)
    prior = counts / counts.sum()
    rng = np.random.default_rng(seed)
    ua, uf, sa, sf = [], [], [], []
    for _ in range(n_iter):
        p = rng.choice([0, 1], size=n, p=[0.5, 0.5])
        ua.append(accuracy_score(y, p)); uf.append(f1_score(y, p, average="macro", zero_division=0))
    for _ in range(n_iter):
        p = rng.choice(uniq, size=n, p=prior)
        sa.append(accuracy_score(y, p)); sf.append(f1_score(y, p, average="macro", zero_division=0))
    maj = np.full(n, PERIPHERAL)
    return {
        "Uniform Random": {"acc": float(np.mean(ua)), "acc_sd": float(np.std(ua)), "f1": float(np.mean(uf)), "f1_sd": float(np.std(uf))},
        "Stratified Random": {"acc": float(np.mean(sa)), "acc_sd": float(np.std(sa)), "f1": float(np.mean(sf)), "f1_sd": float(np.std(sf))},
        "Majority (Periph)": {"acc": float(accuracy_score(y, maj)), "acc_sd": 0.0,
                              "f1": float(f1_score(y, maj, average="macro", zero_division=0)), "f1_sd": 0.0},
    }


def tfidf_logreg_baseline(train_texts, train_labels, test_texts, test_labels):
    """Extra (not in the manuscript): bag-of-words logistic regression trained on the synthetic
    corpus. Shows how much of the BERT result is more than surface vocabulary."""
    vec = TfidfVectorizer(ngram_range=(1, 2))
    Xtr = vec.fit_transform([str(t) for t in train_texts])
    clf = LogisticRegression(max_iter=2000).fit(Xtr, train_labels)
    pred = clf.predict(vec.transform([str(t) for t in test_texts]))
    return {"acc": float(accuracy_score(test_labels, pred)),
            "f1": float(f1_score(test_labels, pred, average="macro", zero_division=0))}


def llm_baseline_from_csv(path, test_ids, test_labels):
    """Score stored LLM predictions. The Gemini runs cannot be re-run offline, so supply their
    saved outputs as a CSV with columns: setting (zero_shot/few_shot), run (int), id, pred
    ('central'/'peripheral'). Returns {setting: {...}} or None if the file does not exist."""
    if not os.path.exists(path):
        return None
    import pandas as pd
    df = pd.read_csv(path)
    lab = dict(zip(test_ids, test_labels))
    out = {}
    for setting, g in df.groupby("setting"):
        accs, f1s = [], []
        for _, r in g.groupby("run"):
            r = r[r["id"].isin(lab)]
            y = np.array([lab[i] for i in r["id"]])
            p = np.where(r["pred"].str.lower().str.startswith("c"), CENTRAL, PERIPHERAL)
            accs.append(accuracy_score(y, p)); f1s.append(f1_score(y, p, average="macro", zero_division=0))
        out[setting] = {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                        "f1": float(np.mean(f1s)), "f1_sd": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                        "runs": len(accs)}
    return out
