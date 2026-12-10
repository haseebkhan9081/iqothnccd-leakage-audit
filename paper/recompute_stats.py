"""Recompute the leakage-effect statistics defensibly from the archived folds.

The archived run reports an uncorrected Welch t-test across five folds. Three
things are wrong with that as the basis for a published claim:

  1. CV folds are not independent samples. Any two training partitions share
     (k-2)/(k-1) of their data, so var/k understates the variance of the mean
     and the test is anticonservative. Nadeau & Bengio's correction inflates the
     variance by (1/k + n_test/n_train).
  2. With 5 vs 5 folds there are only C(10,5) = 252 distinct assignments, so the
     smallest attainable two-sided permutation p is 2/252 = 0.0079. Welch
     p-values far below that are an artefact of assuming normality at n=5.
  3. Fifteen tests are reported (5 architectures x 3 metrics) with no correction.

This script reports all four p-values side by side so the paper can quote the
conservative one. It reads the archived per-fold data and writes two derived
files, phase2x_corrected_stats.json and phase2x_frozen_corrected_stats.json,
so that the corrected numbers quoted in the paper are traceable to an artefact
rather than to this script's stdout. It never modifies a run's own results.
"""
import json
import os
from itertools import combinations

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "..", "results_archive")
METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]


def holm(pvals):
    """Holm-Bonferroni step-down, NaN-safe."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * p[i]
        running = max(running, adj)
        out[i] = min(1.0, running)
    return out


def perm_p(x, y):
    pool = np.concatenate([x, y])
    n, obs = len(x), abs(x.mean() - y.mean())
    allidx = set(range(len(pool)))
    diffs = [abs(pool[list(c)].mean() - pool[list(allidx - set(c))].mean())
             for c in combinations(range(len(pool)), n)]
    return float(np.sum(np.array(diffs) >= obs - 1e-12) / len(diffs))


def analyse(path, title):
    with open(path, encoding="utf-8") as fh:
        per_fold = json.load(fh)["per_fold"]

    def get(arch, proto, metric):
        return np.array([r[metric] for r in per_fold
                         if r["architecture"] == arch and r["protocol"] == proto])

    archs = sorted({r["architecture"] for r in per_fold})
    rows = []
    for arch in archs:
        rec = [r for r in per_fold
               if r["architecture"] == arch and r["protocol"] == "image-level"]
        rho = float(np.mean([r["n_test"] for r in rec]) /
                    np.mean([r["n_train"] for r in rec]))
        for m in METRICS:
            x, y = get(arch, "image-level", m), get(arch, "grouped", m)
            d = x.mean() - y.mean()
            vx, vy = x.var(ddof=1), y.var(ddof=1)
            if vx == 0 and vy == 0:
                rows.append((arch, m, d, np.nan, np.nan, np.nan, np.nan, np.nan))
                continue
            p_w = stats.ttest_ind(x, y, equal_var=False).pvalue
            # Inflate each variance component by (1 + k*rho), the Nadeau-Bengio
            # factor. Both components scale identically, so Welch-Satterthwaite
            # df is unchanged by the inflation and is computed from the raw
            # per-arm variances. Use Welch df rather than pooled 2k-2: the two
            # arms' variances differ by up to an order of magnitude here (the
            # grouped arm is far noisier), and pooling would understate the
            # uncertainty precisely where it is largest.
            infl = 1.0 + len(x) * rho
            ax, ay = infl * vx / len(x), infl * vy / len(y)
            se_nb = np.sqrt(ax + ay)
            t_nb = d / se_nb
            dfree = (vx / len(x) + vy / len(y)) ** 2 / (
                (vx / len(x)) ** 2 / (len(x) - 1)
                + (vy / len(y)) ** 2 / (len(y) - 1))
            p_nb = float(2 * stats.t.sf(abs(t_nb), dfree))
            crit = stats.t.ppf(0.975, dfree)
            rows.append((arch, m, d, p_w, perm_p(x, y), p_nb,
                         d - crit * se_nb, d + crit * se_nb))

    adj = holm([r[5] for r in rows])
    print("=" * 100)
    print(title)
    print("=" * 100)
    print(f"{'architecture':32s} {'metric':18s} {'diff':>7s} {'Welch':>9s} "
          f"{'perm':>8s} {'N-B':>8s} {'NB+Holm':>8s}  {'NB 95% CI':>20s}  sig?")
    survivors = 0
    for (arch, m, d, p_w, p_pm, p_nb, lo, hi), a in zip(rows, adj):
        if np.isnan(p_nb):
            print(f"{arch:32s} {m:18s} {d:+7.4f} {'--':>9s} {'--':>8s} "
                  f"{'--':>8s} {'--':>8s}  {'undefined (zero var)':>20s}  n/a")
            continue
        sig = a < 0.05
        survivors += sig
        print(f"{arch:32s} {m:18s} {d:+7.4f} {p_w:9.5f} {p_pm:8.4f} "
              f"{p_nb:8.4f} {a:8.4f}  ({lo:+.3f}, {hi:+.3f})  "
              f"{'YES' if sig else 'no'}")
    tested = sum(1 for r in rows if not np.isnan(r[5]))
    print(f"\nsurvive Holm-corrected Nadeau-Bengio at alpha=0.05: "
          f"{survivors}/{tested}")
    return rows, adj


def archive(rows, adj, out_path):
    """Persist the corrected statistics so the paper's numbers remain traceable.

    Without this the Nadeau-Bengio intervals printed in the paper would exist
    only inside this script, which is the same untraceable-number problem the
    paper itself is about.
    """
    recs = []
    for (arch, m, d, p_w, p_pm, p_nb, lo, hi), a in zip(rows, adj):
        recs.append({
            "architecture": arch, "metric": m,
            "difference": round(float(d), 4),
            "p_welch": None if np.isnan(p_w) else round(float(p_w), 5),
            "p_permutation": None if np.isnan(p_pm) else round(float(p_pm), 4),
            "p_nadeau_bengio": None if np.isnan(p_nb) else round(float(p_nb), 5),
            "p_nb_holm": None if np.isnan(a) else round(float(a), 4),
            "ci95_nb_low": None if np.isnan(lo) else round(float(lo), 4),
            "ci95_nb_high": None if np.isnan(hi) else round(float(hi), 4),
        })
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"method": "Nadeau-Bengio corrected Welch t, Holm across all "
                             "tests; exact permutation floor 2/C(10,5)=0.0079",
                   "n_folds": 5, "effects": recs}, fh, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    rows, adj = analyse(
        os.path.join(ARCHIVE, "phase2x.json"),
        "MAIN RUN (GroupKFold grouped arm - carries the stratification confound)")
    archive(rows, adj, os.path.join(ARCHIVE, "phase2x_corrected_stats.json"))
    print()
    rows2, adj2 = analyse(
        os.path.join(ARCHIVE, "phase2x_stratgroup.json"),
        "CONSTRUCTION B (StratifiedGroupKFold grouped arm)")
    archive(rows2, adj2,
            os.path.join(ARCHIVE, "phase2x_stratgroup_corrected_stats.json"))
    print()
    rows3, adj3 = analyse(
        os.path.join(ARCHIVE, "phase2x_vit_frozen.json"),
        "FROZEN-ViT RUN (note it re-ran ALL architectures)")
    archive(rows3, adj3,
            os.path.join(ARCHIVE, "phase2x_frozen_corrected_stats.json"))
