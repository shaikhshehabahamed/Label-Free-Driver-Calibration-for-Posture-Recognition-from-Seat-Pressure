"""E8 - why do boosted trees gain less than the linear classifier from the calibration?

All classifiers see the same features (96 cells, f = 8), the same rows and the ten shuffles of the main results (53_composition.py),
leave-one-driver-out:
    none        no calibration
    oracle      mean of the 20 posture means                          (fixed per driver, uses labels)
    session     mean of all seated frames of the recording            (fixed per driver, label-free, not causal)
    run{W}      running mean of the last W s of the shuffled stream    (changes from row to row)
    frozen{W}   running mean until W s, then held fixed                (same window length, stops changing)
    prev{W}     last W s before the current posture began               (changes only between postures and never holds the current one;
                uses the posture boundaries, so it is a diagnostic and not a method; the first posture keeps the running mean)
Classifiers
    LDA         NumPy port of GpuLDA with the settings of 52_operators.py
    XGB         XGBoost on the CPU with the settings of gpu_models.xgb_predict
    DiagLDA     check: linear, but every cell is weighted by its own within-class variance only (no covariances)
    XGB-PC      check: the same trees on principal components, so every split tests a weighted sum of all cells
XGBoost samples rows and columns at random, and its cohort accuracy moves by more than a point with the model seed.  Every XGBoost number
is therefore a mean over ten model seeds: shuffle i is fitted with seed i, and the conditions without a shuffle are fitted with all ten.

usage: python 65_tree_baselines.py [--workers N]     results -> results/e8_tree_baselines.csv (resumable)
Needs the cache of 00_parse_csv.py, 02_build_pooled.py and 45_apply_labels.py.  CPU only; about an hour with 4 workers.
"""
import argparse
from multiprocessing import get_context

import guard  # noqa: F401  (thread caps, priority)
import numpy as np
import pandas as pd
import xgboost as xgb

import calib_lab as L
from common import RES

SHUFFLES = tuple(range(3001, 3011))              # the ten shuffles of the main results (53_composition.py)
MODEL_SEEDS = tuple(range(10))
FIXED = ("none", "oracle", "session")
SHUFFLED = ("run60", "run120", "run300", "frozen60", "frozen120", "prev60", "prev120")
ARMS = {"LDA": FIXED + SHUFFLED, "XGB": FIXED + SHUFFLED, "DiagLDA": FIXED + ("run60", "run120", "frozen60", "frozen120"),
        "XGB-PC": FIXED + ("run60", "frozen60")}
OUT = RES / "e8_tree_baselines.csv"
DATA = {}


def features(d, cond, seed):
    if cond == "none":
        return d.Zfull[d.rows]
    if cond == "oracle":
        return (d.Zfull[d.rows] - np.mean([d.P[d.lab == p].mean(0) for p in range(1, 21)], axis=0)).astype(np.float32)
    if cond == "session":
        return d.Zfull[d.rows] - d.P[d.occ].mean(0)
    idx, pos = d.shuffled_stream(np.random.default_rng([seed, d.u]))
    S = d.P[idx]
    Z = L.roll_mean(S, round(L.WI_S * L.FPS))
    kind = cond.rstrip("0123456789")
    w = round(int(cond[len(kind):]) * L.FPS)
    B = np.array(L.roll_mean(S, w))              # copy: pandas returns a read-only view
    if kind == "frozen" and len(B) > w:
        B[w:] = B[w - 1]                        # causal: nothing after the first W seconds enters the baseline
    if kind == "prev":
        lab = d.lab[idx]                        # postures are contiguous blocks of the shuffled stream
        first = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1]])
        start = first[np.searchsorted(first, np.arange(len(lab)), side="right") - 1]
        B = np.where((start > 0)[:, None], B[np.maximum(start - 1, 0)], B)
    return (Z - B)[pos]


def lw_cov(X):
    """Ledoit-Wolf shrunk covariance (port of gpu_models._lw_cov)"""
    n, p = X.shape
    Xc = X - X.mean(0)
    emp = Xc.T @ Xc / n
    X2 = Xc ** 2
    tr = X2.sum(0) / n
    mu = tr.sum() / p
    delta_ = (emp ** 2).sum()
    beta = ((X2.sum(1) ** 2).sum() / n - delta_) / (p * n)
    delta = (delta_ - 2.0 * mu * tr.sum() + p * mu ** 2) / p
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    return (1 - shrink) * emp + shrink * mu * np.eye(p)


def class_cov(Xg):
    """sklearn.discriminant_analysis._cov with shrinkage='auto' (port of gpu_models._class_cov)"""
    sd = Xg.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return sd[:, None] * lw_cov((Xg - Xg.mean(0)) / sd) * sd[None, :]


def principal_components(Xtr, Xte, k=95, rank_tol=1e-6):
    """standardise on the training drivers and project both sets on their leading principal components (as in gpu_models.GpuLDA)"""
    Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1.0, sd).astype(np.float32)
    Xs = (Xtr - mu) / sd
    w, V = np.linalg.eigh((Xs.T @ Xs).astype(np.float64) / (len(Xs) - 1))
    w, V = w[::-1], V[:, ::-1].astype(np.float32)
    k = max(1, min(k, V.shape[1], int((w > rank_tol * w[0]).sum())))
    return Xs @ V[:, :k], ((Xte - mu) / sd) @ V[:, :k]


def lda_predict(Xtr, ytr, Xte):
    """port of gpu_models.GpuLDA with the settings of 52_operators.py (E2)"""
    Z, Zte = (A.astype(np.float64) for A in principal_components(Xtr, Xte))
    classes = np.unique(ytr)
    yt = np.searchsorted(classes, ytr)
    means = np.stack([Z[yt == c].mean(0) for c in range(len(classes))])
    priors = np.bincount(yt, minlength=len(classes)) / len(yt)
    cov = sum(priors[c] * class_cov(Z[yt == c]) for c in range(len(classes)))
    coef = np.linalg.solve(cov, means.T).T
    scores = Zte @ coef.T - 0.5 * np.diag(means @ coef.T) + np.log(priors)
    return classes[scores.argmax(1)]


def diag_lda_predict(Xtr, ytr, Xte):
    """linear classifier without covariances: each cell is weighted by its own pooled within-class variance only"""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    classes = np.unique(ytr)
    yt = np.searchsorted(classes, ytr)
    M = np.stack([A[yt == c].mean(0) for c in range(len(classes))])
    var = ((A - M[yt]) ** 2).mean(0)
    var = np.where(var == 0, 1.0, var)
    priors = np.bincount(yt, minlength=len(classes)) / len(yt)
    W = M / var
    return classes[(B @ W.T - 0.5 * (M * W).sum(1) + np.log(priors)).argmax(1)]


def xgb_predict(Xtr, ytr, Xte, seed):
    classes = np.unique(ytr)
    m = xgb.XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.2, subsample=0.8, colsample_bytree=0.3, min_child_weight=5,
                          reg_lambda=2.0, tree_method="hist", device="cpu", max_bin=32, n_jobs=1, random_state=seed, verbosity=0)
    m.fit(Xtr, np.searchsorted(classes, ytr))
    return classes[m.predict(Xte)]


def fold(job):
    model, key, rs, u = job
    X, y, who = DATA[key], DATA["y"], DATA["u"]
    te = who == u
    Xtr, ytr, Xte = X[~te], y[~te], X[te]
    if model == "LDA":
        pred = lda_predict(Xtr, ytr, Xte)
    elif model == "DiagLDA":
        pred = diag_lda_predict(Xtr, ytr, Xte)
    else:
        if model == "XGB-PC":
            Xtr, Xte = principal_components(Xtr, Xte)
        pred = xgb_predict(Xtr, ytr, Xte, rs)
    return u, float((pred == y[te]).mean()), int(te.sum())


def runs(model, cond):
    """(shuffle seed, model seed) of every fit of one arm; -1 = not used"""
    trees = model.startswith("XGB")
    if cond in FIXED:
        return [(-1, rs) for rs in MODEL_SEEDS] if trees else [(-1, -1)]
    return [(s, i if trees else -1) for i, s in enumerate(SHUFFLES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    drivers = L.load_drivers(8)
    DATA["y"] = np.concatenate([d.y for d in drivers])
    DATA["u"] = np.concatenate([np.full(len(d.rows), d.u) for d in drivers])
    for cond in FIXED + SHUFFLED:
        for seed in ([-1] if cond in FIXED else SHUFFLES):
            DATA[f"{cond}|{seed}"] = np.concatenate([features(d, cond, seed) for d in drivers]).astype(np.float32)
    done = set()
    if OUT.exists():
        done = {(r.model, r.cond, r.seed, r.rs) for r in pd.read_csv(OUT).itertuples()}
    print(f"{len(drivers)} drivers, {drivers[0].d} cells, rows {len(DATA['y'])}", flush=True)
    with get_context("fork").Pool(args.workers) as pool:
        for model, conds in ARMS.items():
            for cond in conds:
                for seed, rs in runs(model, cond):
                    if (model, cond, seed, rs) in done:
                        continue
                    res = pool.map(fold, [(model, f"{cond}|{seed}", rs, d.u) for d in drivers], chunksize=1)
                    r = pd.DataFrame([dict(model=model, cond=cond, seed=seed, rs=rs, u=u, acc=acc, n=n) for u, acc, n in res])
                    L.append_rows(OUT, r)
                    print(f"  {model:7s} {cond:9s} shuffle {seed:5d} model seed {rs:2d}  acc {100 * r.acc.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
