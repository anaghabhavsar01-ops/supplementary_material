import json
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, train_test_split

CENTRAL, PERIPHERAL = 0, 1
CLASS_NAMES = ["central", "peripheral"]


def _load(path):
    df = pd.DataFrame(json.load(open(path, encoding="utf-8")))
    # Same rule as train_both_models.py: keep rows labelled central or peripheral,
    # central iff framework1_feature1 == 1, otherwise peripheral.
    keep = (df["framework1_feature1"] == 1) | (df["framework1_feature2"] == 1)
    df = df[keep].reset_index(drop=True)
    df["label"] = np.where(df["framework1_feature1"] == 1, CENTRAL, PERIPHERAL)
    return df


def load_train(path):
    return _load(path)


def load_test(path):
    df = _load(path)
    return df


def topic_subset(df, topic):
    """Health / technology subset, re-indexed exactly like the original script."""
    return df[df["topic"] == topic].reset_index(drop=True)


def holdout_split(labels, seed, frac=0.2, stratify=False):
    """Single train/validation split. n_val = int(frac * n) -> 664 for n = 3,324 (train 2,660)."""
    labels = np.asarray(labels)
    n = len(labels)
    idx = np.arange(n)
    n_val = int(frac * n)
    tr, va = train_test_split(
        idx, test_size=n_val, random_state=seed, shuffle=True,
        stratify=labels if stratify else None,
    )
    return np.sort(tr), np.sort(va)


def cv_splits(labels, n_folds=10, seed=42):
    """Identical to train_both_models.py: StratifiedKFold(shuffle=True, random_state=42)."""
    labels = np.asarray(labels)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(labels)), labels)]


def _clean(s):
    return str(s).strip().strip('"').strip()


def _words_ws(s):
    return _clean(s).split()


def _words_re(s):
    return re.findall(r"[a-z0-9']+", _clean(s).lower())


def describe(train, test):
    """Counts that the manuscript quotes (Methodology / Appendix D)."""
    out = {
        "train_n": len(train),
        "train_central": int((train.label == CENTRAL).sum()),
        "train_peripheral": int((train.label == PERIPHERAL).sum()),
        "train_health": int((train.topic == "health").sum()),
        "train_technology": int((train.topic == "technology").sum()),
        "test_n": len(test),
        "test_central": int((test.label == CENTRAL).sum()),
        "test_peripheral": int((test.label == PERIPHERAL).sum()),
        "test_health": int((test.topic == "health").sum()),
        "test_technology": int((test.topic == "technology").sum()),
    }
    out["test_majority_acc"] = max(out["test_central"], out["test_peripheral"]) / out["test_n"]
    a = {_clean(t).lower() for t in train.text}
    b = {_clean(t).lower() for t in test.text}
    out["exact_text_overlap_train_test"] = len(a & b)
    out["duplicate_train_texts"] = int(train.text.duplicated().sum())
    return out


def domain_gap(train, test):
    """Length and vocabulary statistics behind the 'Domain gap' paragraph (Appendix D.6)."""
    res = {}
    for name, f in (("whitespace", _words_ws), ("regex", _words_re)):
        lt = train.text.map(lambda s: len(f(s)))
        le = test.text.map(lambda s: len(f(s)))
        welch = stats.ttest_ind(le, lt, equal_var=False)
        student = stats.ttest_ind(le, lt, equal_var=True)
        vtr = set().union(*train.text.map(lambda s: set(_words_re(s))))
        vte = set().union(*test.text.map(lambda s: set(_words_re(s))))
        res[name] = {
            "test_words_mean": float(le.mean()), "test_words_sd": float(le.std()),
            "train_words_mean": float(lt.mean()), "train_words_sd": float(lt.std()),
            "test_chars_mean": float(test.text.map(lambda s: len(_clean(s))).mean()),
            "train_chars_mean": float(train.text.map(lambda s: len(_clean(s))).mean()),
            "t_welch": float(welch.statistic), "p_welch": float(welch.pvalue),
            "t_student": float(student.statistic),
            "share_test_vocab_in_train": len(vtr & vte) / len(vte),
            "jaccard": len(vtr & vte) / len(vtr | vte),
        }
    return res


def near_duplicate_leakage(texts, splits, thresholds=(0.5, 0.7, 0.9)):
    """For each (train_idx, val_idx) split: share of validation items whose most similar
    training item has TF-IDF cosine >= threshold. High values mean random splits of the
    synthetic corpus leak near-paraphrases from training into validation."""
    X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform([str(t) for t in texts])
    S = (X @ X.T).toarray()
    rows = []
    for k, (tr, va) in enumerate(splits, 1):
        nn = S[np.ix_(va, tr)].max(axis=1)
        rows.append({"split": k, **{f"share_cos>={t}": float((nn >= t).mean()) for t in thresholds},
                     "median_max_cos": float(np.median(nn))})
    return pd.DataFrame(rows)


def cross_corpus_similarity(train_texts, test_texts, thresholds=(0.5, 0.7, 0.9)):
    """Same statistic for TruthSeeker test items against the whole synthetic corpus."""
    vec = TfidfVectorizer(ngram_range=(1, 2)).fit([str(t) for t in train_texts])
    A = vec.transform([str(t) for t in test_texts])
    B = vec.transform([str(t) for t in train_texts])
    nn = (A @ B.T).toarray().max(axis=1)
    return {**{f"share_cos>={t}": float((nn >= t).mean()) for t in thresholds},
            "median_max_cos": float(np.median(nn))}
