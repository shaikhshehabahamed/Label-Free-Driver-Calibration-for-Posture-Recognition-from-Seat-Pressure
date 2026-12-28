"""Numbers added to the paper in revision.  Everything is recomputed from the files in results/; nothing is retrained.

usage: python 64_revision_numbers.py
Reads  : gpu_nested_{none,run}.csv, gpu_sens{,_all,_orig,_s8,_withmarkers}.csv, gpu_learners.csv, e7_time_adjusted.csv, e2_operators.csv,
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

    print("\nBoosted trees against the linear classifier on the same 96 cells")
    g = pd.read_csv(RES / "gpu_learners.csv")
    e = pd.read_csv(RES / "e7_time_adjusted.csv")
    xgb = g[g.model == "XGB"]
    lda = g[g.model == "gLDA"]
    orders = []                                                     # per-order 60-s gains of the boosted trees
    for s in (0, 1):
        orders.append(per_driver(xgb, base="run60", mode="shuf", seed=s) - per_driver(xgb, base="none"))
    for s in (0, 1, 2):
        orders.append(per_driver(e, cond="p_run60", seed=s) - per_driver(e, cond="p_none", seed=s))
    print("    XGB 60-s gain per random order:", [round(float(d.mean()), 2) for d in orders])
    pooled = sum(orders) / len(orders)
    lo, hi = boot_ci(pooled.values)
    print(f"  XGB 60-s gain, mean of 5 random orders: {pooled.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  p={wilcoxon(pooled.values):.4f}  "
          f"up {int((pooled > 0).sum())}/{len(pooled)}")
    for base, label in (("oracle", "exact offset (oracle)"), ("run60", "60-s window, recorded order")):
        kw = {"base": base} if base == "oracle" else {"base": base, "mode": "rec"}
        dx = gain(f"XGB {label}", per_driver(xgb, **kw), per_driver(xgb, base="none"))
        dl = gain(f"LDA {label}", per_driver(lda, **kw), per_driver(lda, base="none"))
        d = dx - dl
        lo, hi = boot_ci(d.values)
        print(f"    XGB gain minus LDA gain: {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  p={wilcoxon(d.values):.4f}")
    ops = pd.read_csv(RES / "e2_operators.csv")
    o = ops[ops.f == 8]
    a0 = per_driver(o, scope="full", op="none")
    a1 = per_driver(o, scope="run", op="sub", W=60)
    gain("LDA 60-s window, 96 cells, 5 random orders", a1, a0)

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
