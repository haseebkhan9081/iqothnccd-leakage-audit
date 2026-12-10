"""Uncertainty for the deduplication experiments.

The dedup arms were reported as bare point estimates, which is exactly what the
rest of the paper argues against. This computes the paired per-fold
difference-of-differences and its interval for both the two-architecture run
(phase2n) and the threshold sweep (phase2t).

The pairing matters: every arm shares its test fold with every other arm, so
(base - dedup) - (base - random) reduces to (random - dedup), a paired
per-fold quantity.

rho = n_test/n_train is computed PER CONDITION rather than assumed to be the
0.25 of a standard five-fold split. Deduplication deletes 41-76% of the
training set, so its arms train on far less and rho rises to between 0.42 and
1.02. Using 0.25 there would understate the variance, which is the error this
correction exists to avoid.

Holm is applied across the six dedup tests, matching the treatment the grouped
protocol's tests receive elsewhere in the paper.
"""
import json
import os

import numpy as np
from scipy import stats

ARCHIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                       "results_archive")


def paired_interval(diffs, rho):
    d, k = np.asarray(diffs, float), len(diffs)
    se = np.sqrt((1.0 / k + rho) * d.var(ddof=1))
    t = d.mean() / se if se else np.nan
    crit = stats.t.ppf(0.975, k - 1)
    p = float(2 * stats.t.sf(abs(t), k - 1)) if se else np.nan
    return d.mean(), d.std(ddof=1), d.mean() - crit * se, d.mean() + crit * se, p


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    out, running, m = np.empty_like(p), 0.0, len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def main():
    rows, out = [], {}

    pf = json.load(open(os.path.join(ARCHIVE, "phase2n.json"),
                        encoding="utf-8"))["per_fold"]
    for arch in sorted({r["architecture"] for r in pf}):
        def arm(a):
            sel = [r for r in pf if r["architecture"] == arch and r["arm"] == a]
            sel.sort(key=lambda r: r["fold"])
            return (np.array([r["balanced_accuracy"] for r in sel]),
                    np.array([r["n_train"] for r in sel], float),
                    np.array([r["n_test"] for r in sel], float))
        dedup, ntr, nte = arm("dedup")
        rand, _, _ = arm("random-removal")
        rho = float((nte / ntr).mean())
        rows.append((f"phase2n/{arch}", rand - dedup, rho))

    t = json.load(open(os.path.join(ARCHIVE, "phase2t.json"), encoding="utf-8"))
    tpf = t["per_fold"]

    def cond(name):
        sel = [r for r in tpf if r["condition"] == name]
        sel.sort(key=lambda r: r["fold"])
        return (np.array([r["balanced_accuracy"] for r in sel]),
                np.array([r["n_train"] for r in sel], float))

    # phase2t records n_train but not n_test; the test folds are the standard
    # five-fold partition of 1097 images, so n_test = 1097 - n_train of the
    # untouched image-level arm.
    _, base_ntr = cond("image-level")
    n_test = 1097.0 - base_ntr
    for thr in t["thresholds"]:
        d, ntr = cond(f"dedup@{thr}")
        r, _ = cond(f"random@{thr}")
        rho = float((n_test / ntr).mean())
        rows.append((f"phase2t/{thr}", r - d, rho))

    stats_rows = [(k, *paired_interval(d, rho), rho) for k, d, rho in rows]
    adj = holm([s[5] for s in stats_rows])

    print(f"{'condition':34s} {'rho':>5s} {'effect':>8s} {'95% CI':>20s} "
          f"{'p':>8s} {'p_holm':>8s}")
    for (key, m, sd, lo, hi, p, rho), a in zip(stats_rows, adj):
        flag = "  *" if a < 0.05 else ""
        print(f"{key:34s} {rho:5.2f} {m:+8.4f} ({lo:+.3f}, {hi:+.3f}) "
              f"{p:8.4f} {a:8.4f}{flag}")
        out[key] = {"rho": round(rho, 4), "effect": round(float(m), 4),
                    "sd": round(float(sd), 4), "ci_low": round(float(lo), 4),
                    "ci_high": round(float(hi), 4), "p": round(float(p), 5),
                    "p_holm": round(float(a), 5)}

    path = os.path.join(ARCHIVE, "dedup_corrected_stats.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"method": "paired per-fold difference-of-differences; "
                             "Nadeau-Bengio inflation with rho=n_test/n_train "
                             "computed per condition; Holm across the six tests",
                   "effects": out}, fh, indent=1)
    print(f"\nwrote {path}")
    print("* survives Holm across the six dedup tests at alpha=0.05")


if __name__ == "__main__":
    main()
