import json
from pathlib import Path

import numpy as np

from .data import cv_splits, holdout_split
from .evaluate import aggregate, ensemble_probs, metrics_from_probs
from .model import get_tokenizer, make_loader
from .train import predict_proba, train_model


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _load(path):
    with open(path) as f:
        return json.load(f)


def _test_loader(test_df, tok, cfg):
    return make_loader(test_df.text, test_df.label, tok, cfg.batch_size, cfg.max_seq_len, False)


def run_holdout(cfg, train_df, test_df, seeds, out_dir, stratify=False, device=None, verbose=True):
    """Protocol A: one 80:20 split per seed (2,660 train / 664 validation), early stopping and checkpoint
    choice on the validation split, then evaluation on the TruthSeeker test set."""
    out_dir = Path(out_dir)
    tok = get_tokenizer(cfg.model_name)
    tl = _test_loader(test_df, tok, cfg)
    runs = []
    for seed in seeds:
        jpath, npath = out_dir / f"holdout_seed{seed}.json", out_dir / f"holdout_seed{seed}.npz"
        if jpath.exists() and npath.exists():
            rec = _load(jpath)
            z = np.load(npath)
            rec["val_probs"], rec["val_y"], rec["test_probs"] = z["val_probs"], z["val_y"], z["test_probs"]
            runs.append(rec)
            if verbose:
                print(f"[holdout seed {seed}] loaded from disk")
            continue
        tr, va = holdout_split(train_df.label.values, seed, cfg.holdout_frac, stratify)
        trd, vad = train_df.iloc[tr], train_df.iloc[va]
        if verbose:
            print(f"[holdout seed {seed}] train={len(trd)} val={len(vad)} (val central/peripheral = "
                  f"{int((vad.label == 0).sum())}/{int((vad.label == 1).sum())})")
        model, hist = train_model(trd.text, trd.label, vad.text, vad.label, tok, cfg, seed, device,
                                  tag=f"holdout s{seed}", verbose=verbose)
        vl = make_loader(vad.text, vad.label, tok, cfg.batch_size, cfg.max_seq_len, False)
        vp, vy = predict_proba(model, vl, device)
        tp, ty = predict_proba(model, tl, device)
        rec = {"seed": seed, "stratified": stratify, "n_train": len(trd), "n_val": len(vad),
               "val": metrics_from_probs(vy, vp), "test": metrics_from_probs(ty, tp, test_df.topic.values),
               "history": hist}
        _save(jpath, rec)
        np.savez(npath, val_probs=vp, val_y=vy, test_probs=tp)
        rec["val_probs"], rec["val_y"], rec["test_probs"] = vp, vy, tp
        runs.append(rec)
        del model
    return {
        "runs": runs,
        "val_agg": aggregate([r["val"] for r in runs]),
        "test_agg": aggregate([r["test"] for r in runs]),
    }


def run_cv(cfg, df, test_df, tag, out_dir, device=None, verbose=True):
    """Protocol B: stratified k-fold CV (default 10 folds, random_state=42), as in train_both_models.py.
    Each fold model is evaluated on its validation fold and on the full TruthSeeker test set."""
    out_dir = Path(out_dir)
    tok = get_tokenizer(cfg.model_name)
    tl = _test_loader(test_df, tok, cfg)
    folds = cv_splits(df.label.values, cfg.n_folds, cfg.cv_seed)
    recs = []
    for k, (tr, va) in enumerate(folds, 1):
        jpath, npath = out_dir / f"cv_{tag}_fold{k:02d}.json", out_dir / f"cv_{tag}_fold{k:02d}.npz"
        if jpath.exists() and npath.exists():
            rec = _load(jpath)
            z = np.load(npath)
            rec["val_probs"], rec["test_probs"] = z["val_probs"], z["test_probs"]
            recs.append(rec)
            if verbose:
                print(f"[cv {tag} fold {k:02d}] loaded from disk")
            continue
        trd, vad = df.iloc[tr], df.iloc[va]
        if verbose:
            print(f"[cv {tag} fold {k:02d}/{len(folds)}] train={len(trd)} val={len(vad)}")
        model, hist = train_model(trd.text, trd.label, vad.text, vad.label, tok, cfg, cfg.cv_seed + k, device,
                                  tag=f"{tag} f{k:02d}", verbose=verbose)
        vl = make_loader(vad.text, vad.label, tok, cfg.batch_size, cfg.max_seq_len, False)
        vp, vy = predict_proba(model, vl, device)
        tp, ty = predict_proba(model, tl, device)
        rec = {"fold": k, "n_train": len(trd), "n_val": len(vad), "val_idx": va.tolist(),
               "val": metrics_from_probs(vy, vp), "test": metrics_from_probs(ty, tp, test_df.topic.values),
               "history": hist}
        _save(jpath, rec)
        np.savez(npath, val_probs=vp, test_probs=tp)
        rec["val_probs"], rec["test_probs"] = vp, tp
        recs.append(rec)
        del model

    # pooled out-of-fold validation predictions, restored to the original row order
    oof = np.zeros((len(df), 2))
    for r in recs:
        oof[np.array(r["val_idx"])] = r["val_probs"]
    res = {
        "tag": tag, "folds": recs,
        "oof_val": metrics_from_probs(df.label.values, oof, df.topic.values),
        "val_agg": aggregate([r["val"] for r in recs]),
        "test_agg": aggregate([r["test"] for r in recs]),
        "test_ensemble": metrics_from_probs(test_df.label.values, ensemble_probs([r["test_probs"] for r in recs]),
                                            test_df.topic.values),
    }
    _save(out_dir / f"cv_{tag}_summary.json", {k: v for k, v in res.items() if k != "folds"})
    return res


def routed_topic_eval(health_res, tech_res, test_df):
    """Topic-routed evaluation (as in test_evaluation.py): fold k of the Health model scores the health
    statements and fold k of the Technology model scores the technology statements."""
    topics = test_df.topic.values
    per_fold, probs_all = [], []
    for fh, ft in zip(health_res["folds"], tech_res["folds"]):
        p = np.where((topics == "health")[:, None], fh["test_probs"], ft["test_probs"])
        probs_all.append(p)
        per_fold.append(metrics_from_probs(test_df.label.values, p, topics))
    return {"agg": aggregate(per_fold),
            "ensemble": metrics_from_probs(test_df.label.values, ensemble_probs(probs_all), topics)}
