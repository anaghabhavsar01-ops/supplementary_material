import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from .data import CENTRAL, PERIPHERAL


def metrics_from_probs(y, probs, topics=None):
    y = np.asarray(y)
    probs = np.asarray(probs)
    pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=[CENTRAL, PERIPHERAL], zero_division=0)
    m = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist(),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "confusion": confusion_matrix(y, pred, labels=[CENTRAL, PERIPHERAL]).tolist(),
    }
    if len(np.unique(y)) == 2:
        m["ap_central"] = float(average_precision_score(y == CENTRAL, probs[:, CENTRAL]))
        m["ap_peripheral"] = float(average_precision_score(y == PERIPHERAL, probs[:, PERIPHERAL]))
        m["roc_auc"] = float(roc_auc_score(y == PERIPHERAL, probs[:, PERIPHERAL]))
        m["ap_micro"] = float(average_precision_score(np.eye(2)[y], probs, average="micro"))
    if topics is not None:
        topics = np.asarray(topics)
        m["topic"] = {t: {"correct": int((pred[topics == t] == y[topics == t]).sum()),
                          "total": int((topics == t).sum())} for t in np.unique(topics)}
    return m


SCALARS = ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall",
           "ap_central", "ap_peripheral", "roc_auc", "ap_micro"]


def aggregate(metric_list):
    """Mean and SD (population SD, as in the original np.std) over a list of metric dicts."""
    out = {"n_models": len(metric_list)}
    for k in SCALARS:
        vals = [m[k] for m in metric_list if k in m]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "min": float(np.min(vals)),
                      "max": float(np.max(vals)), "values": [float(v) for v in vals]}
    for k in ("precision", "recall", "f1"):
        arr = np.array([m[k] for m in metric_list])
        out[k] = {"mean": arr.mean(0).tolist(), "sd": arr.std(0).tolist()}
    cms = np.array([m["confusion"] for m in metric_list], dtype=float)
    out["confusion"] = {"mean": cms.mean(0).tolist(), "sd": cms.std(0).tolist()}
    out["support"] = metric_list[0]["support"]
    if "topic" in metric_list[0]:
        out["topic"] = {}
        for t in metric_list[0]["topic"]:
            acc = [m["topic"][t]["correct"] / m["topic"][t]["total"] for m in metric_list]
            out["topic"][t] = {"total": metric_list[0]["topic"][t]["total"],
                               "correct_mean": float(np.mean([m["topic"][t]["correct"] for m in metric_list])),
                               "acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc))}
    return out


def ensemble_probs(prob_list):
    """Soft-vote ensemble: average the probabilities of several models."""
    return np.mean(np.stack(prob_list), axis=0)
