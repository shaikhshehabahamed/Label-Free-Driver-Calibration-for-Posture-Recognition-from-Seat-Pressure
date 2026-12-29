"""Numbers added to the paper in revision.  Everything is recomputed from the files in results/; nothing is retrained.

usage: python 64_revision_numbers.py
Reads  : gpu_nested_{none,run}.csv, gpu_sens{,_all,_orig,_s8,_withmarkers}.csv, e8_tree_baselines.csv, gpu_learners.csv, e7_time_adjusted.csv,
         per_posture_recall.csv, labels_repaired.csv, eda_users.csv, anthropometrics_final.csv
Gains are paired per driver, in percentage points, with a bootstrap over drivers (10 000 resamples, seed 0) and a Wilcoxon signed-rank test.
"""
import numpy as np
import pandas as pd

from common import RES
from stats_utils import boot_ci, wilcoxon

EXCLUDED = [2, 3, 4, 6, 8, 22, 24, 28]


def per_driver(d, **where):
    """mean accuracy (%) per driver over the rows that match `where`"""
    for k, v in where.items():
        d = d[d[k] == v]
    return d.groupby("u").acc.mean() * 100


def gain(name, a1, a0, users=None):
    d = (a1 - a0).dropna()
    if users is not None:
        d = d[d.index.isin(users)]
    lo, hi = boot_ci(d.values)
    print(f"  {name:44s} {a0[d.index].mean():5.2f} -> {a1[d.index].mean():5.2f}  gain {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  "
          f"p={wilcoxon(d.values):.4f}  up {int((d > 0).sum())}/{len(d)}")
    return d


if __name__ == "__main__":
    print("Nested tuning (integration window, baseline window, PCA size, shrinkage chosen on the training drivers only)")
    nn, nr = pd.read_csv(RES / "gpu_nested_none.csv"), pd.read_csv(RES / "gpu_nested_run.csv")
    gain("nested", per_driver(nr), per_driver(nn))
    print("    chosen baseline window (s):", nr.Wb.value_counts().to_dict(), "| shrinkage:", nr.shrinkage.value_counts().to_dict())

    print("\nDriver exclusion (60-s baseline, 3 random orders)")
    for tag, label in (("", "22-driver cohort"), ("_all", "all 30 drivers"), ("_orig", "all 30, first cleaning"),
                       ("_s8", "22 drivers, settle 8 s"), ("_withmarkers", "22 drivers, marker frames kept")):
        s = pd.read_csv(RES / f"gpu_sens{tag}.csv")
        a0, a1 = per_driver(s, base="none"), per_driver(s, base="run60", mode="shuf")
        gain(label, a1, a0)
        if tag == "_all":
            gain("  the 8 excluded drivers (in the 30-driver run)", a1, a0, EXCLUDED)

    print("\nBoosted trees against the linear classifier: same 96 cells, rows and ten shuffles (65_tree_baselines.py)")
    t = pd.read_csv(RES / "e8_tree_baselines.csv")
    acc = t.groupby(["model", "cond", "u"]).acc.mean() * 100                  # mean over shuffles and model seeds
    g = {(m, c): acc[m][c] - acc[m]["none"] for m in t.model.unique() for c in t[t.model == m].cond.unique() if c != "none"}

    def paired(name, d):
        lo, hi = boot_ci(d.values)
        print(f"  {name:52s} {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  p={wilcoxon(d.values):.4f}  up {int((d > 0).sum())}/{len(d)}")

    for c in ("run60", "frozen60", "prev60", "run120", "frozen120", "prev120", "run300", "session", "oracle"):
        for m in ("LDA", "XGB"):
            paired(f"{m} gain, {c}", g[m, c])
        paired(f"  linear minus trees, {c}", g["LDA", c] - g["XGB", c])
    print("  accuracy without calibration, and the share of each model's oracle gain that the running 60-s window reaches")
    for m in ("LDA", "XGB", "DiagLDA", "XGB-PC"):
        print(f"    {m:8s} none {acc[m]['none'].mean():5.2f} | 60-s window {acc[m]['run60'].mean():5.2f} ({g[m, 'run60'].mean():+.2f}) | "
              f"oracle gain {g[m, 'oracle'].mean():+.2f} | share {100 * g[m, 'run60'].mean() / g[m, 'oracle'].mean():.0f}%")
    print("  baseline held fixed minus running baseline (both checks: a linear model without covariances, trees on principal components)")
    for m in ("LDA", "XGB", "DiagLDA", "XGB-PC"):
        for W in (60, 120):
            if (m, f"frozen{W}") in g:
                paired(f"{m}, held minus running, {W} s", g[m, f"frozen{W}"] - g[m, f"run{W}"])
    for W in (60, 120):
        paired(f"XGB held: linear minus trees shrinks by, {W} s", (g["LDA", f"run{W}"] - g["XGB", f"run{W}"]) - (g["LDA", f"frozen{W}"] - g["XGB", f"frozen{W}"]))
    per_shuffle = t[t.cond == "run60"].groupby(["model", "seed"]).acc.mean() * 100
    for m in ("LDA", "XGB"):
        v = per_shuffle[m] - acc[m]["none"].mean()
        print(f"  {m} gain of the 60-s window in single shuffles: {v.min():.2f} to {v.max():.2f}")
    by_seed = t[(t.model == "XGB") & (t.cond == "none")].groupby("rs").acc.mean() * 100
    print(f"  uncalibrated XGB accuracy by model seed: {by_seed.min():.2f} to {by_seed.max():.2f}, mean {by_seed.mean():.2f}")

    x = pd.read_csv(RES / "gpu_learners.csv")
    e = pd.read_csv(RES / "e7_time_adjusted.csv")
    x = x[x.model == "XGB"]
    old = [per_driver(x, base="run60", mode="shuf", seed=s) - per_driver(x, base="none") for s in (0, 1)]
    old += [per_driver(e, cond="p_run60", seed=s) - per_driver(e, cond="p_none", seed=s) for s in (0, 1, 2)]
    print("  earlier trees on five other orders (GPU, not quoted in the paper):", [round(float(d.mean()), 2) for d in old],
          f"mean {(sum(old) / len(old)).mean():+.2f}")

    print("\nPostures recognised above 4x chance (recall > 20 %), 60-s window pooled over 3 random orders")
    r = pd.read_csv(RES / "per_posture_recall.csv")
    for c in ("recall_none", "recall_run60", "recall_oracle"):
        print(f"  {c:14s} {int((r[c] > 0.20).sum())} of {len(r)}")

    print("\nLabelled posture durations of the 22-driver cohort (s)")
    lab = pd.read_csv(RES / "labels_repaired.csv")
    fps = pd.read_csv(RES / "eda_users.csv").set_index("u").fps
    cohort = [u for u, x in lab.groupby("u") if len(x) == 20 and x.use.all() and (x.status == "ok").all()]
    lab = lab[lab.u.isin(cohort)]
    dur = (lab.end - lab.start + 1) / lab.u.map(fps)
    print(f"  drivers {len(cohort)}  ranges {len(dur)}  min {dur.min():.1f}  p10 {dur.quantile(0.1):.1f}  median {dur.median():.1f}  "
          f"p90 {dur.quantile(0.9):.1f}  max {dur.max():.1f}")

    print("\nBody measurements: cohort against excluded drivers")
    u = pd.read_csv(RES / "eda_users.csv")
    for label, x in (("cohort", u[u.u.isin(cohort)]), ("excluded", u[~u.u.isin(cohort)])):
        print(f"  {label:9s} n={len(x)}  women {int((x.sex == 'F').sum())}  height {x.height_cm.min()}-{x.height_cm.max()} cm  "
              f"weight {x.weight_kg.min()}-{x.weight_kg.max()} kg  BMI {x.bmi.min()}-{x.bmi.max()}")
    a = pd.read_csv(RES / "anthropometrics_final.csv")
    print(f"  accuracy or gain against height, weight, BMI, sex: {len(a)} tests, smallest Holm-adjusted p {a.p_holm.min():.2f}, "
          f"smallest unadjusted p {a.p.min():.2f}, largest |rho| {a.rho.abs().max():.2f}")
