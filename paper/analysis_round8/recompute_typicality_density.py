"""
Round 8 (10 Dec 2026), CPU only, no training.

Recomputes the neighbour density of the images removed by the two arms of the
typicality control (Phase 2PR, ResNet50, J = 40; Phase 2PE, EfficientNet-B0,
J = 30, the first 30 of the same seeded draws).

Step 1 (sanity): reproduce the archived numbers with the ORIGINAL definition used
in build_phase2pt_notebook.py / build_phase2pe_notebook.py: neighbours at cosine
>= 0.98 counted over the full training partition tr. tr contains R, so every
image the reference arm removes has >= 1 counted neighbour (in R) by
construction, while the test arm's anchoring neighbours (in the test fold) are
never counted. The comparison is biased toward the reference arm.

Step 2 (fair counts, same threshold, same draws):
  pool : neighbours inside the pool P = tr minus R only (neither arm's anchor
         set is counted; the arms' removed images both lie in P).
  all  : neighbours among all 1097 images (tr plus test fold; both arms'
         anchor sets are counted).

Usage: python recompute_typicality_density.py <dataset_root> <split_csv> <out_json>
"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

DATA_ROOT, SPLIT_CSV, OUT_JSON = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, N_FOLDS, THRESHOLD = 42, 5, 0.98
FOLDERS = {"Benign": "Bengin cases", "Malignant": "Malignant cases",
           "Normal": "Normal cases"}

df = pd.read_csv(SPLIT_CSV)
df["path"] = [os.path.join(DATA_ROOT, FOLDERS[l], f) for l, f in zip(df["label"], df["file"])]
assert all(os.path.exists(p) for p in df["path"])
y_all = df["y"].to_numpy()
thumbs = []
for p in df["path"]:
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean(); n = np.linalg.norm(g)
    thumbs.append(g / n if n > 0 else g)
T = np.stack(thumbs); S = T @ T.T; np.fill_diagonal(S, 0.0)
A = S >= THRESHOLD
folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(df, y_all))


def draw(k, j):
    """Identical to replicate_sets() in the 2PR/2PE notebooks (R, P, removed sets)."""
    tr, te = folds[k]
    rng = np.random.default_rng([SEED, k, j])
    te_counts = np.bincount(y_all[te], minlength=3)
    R = np.concatenate([rng.choice(tr[y_all[tr] == c], size=int(te_counts[c]),
                                   replace=False) for c in range(3)])
    P = np.setdiff1d(tr, R)
    hit_te = A[np.ix_(P, te)].any(axis=1)
    hit_R = A[np.ix_(P, R)].any(axis=1)
    return tr, te, R, P, P[hit_te], P[hit_R]


rows = []
for k in range(N_FOLDS):
    for j in range(40):
        tr, te, R, P, rm_te, rm_R = draw(k, j)
        row = {"fold": k, "rep": j, "n_rm_test": len(rm_te), "n_rm_ref": len(rm_R)}
        for name, base in [("orig", tr), ("pool", P), ("all", np.arange(len(df)))]:
            a = A[np.ix_(rm_te, base)].sum(axis=1)
            b = A[np.ix_(rm_R, base)].sum(axis=1)
            row[f"{name}_test"] = float(a.mean()); row[f"{name}_ref"] = float(b.mean())
        rows.append(row)
r = pd.DataFrame(rows)


def summarise(sub):
    out = {"n_draws": int(len(sub))}
    for name in ["orig", "pool", "all"]:
        fm = sub.groupby("fold")[[f"{name}_test", f"{name}_ref"]].mean()
        out[name] = {
            "mean_test": float(sub[f"{name}_test"].mean()),
            "mean_ref": float(sub[f"{name}_ref"].mean()),
            "fold_means_test": [round(float(v), 4) for v in fm[f"{name}_test"]],
            "fold_means_ref": [round(float(v), 4) for v in fm[f"{name}_ref"]],
            "fold_range_test": [float(fm[f"{name}_test"].min()), float(fm[f"{name}_test"].max())],
            "fold_range_ref": [float(fm[f"{name}_ref"].min()), float(fm[f"{name}_ref"].max())],
            "share_draws_ref_ge_test": float((sub[f"{name}_ref"] >= sub[f"{name}_test"]).mean()),
            "share_draws_test_gt_ref": float((sub[f"{name}_test"] > sub[f"{name}_ref"]).mean()),
        }
    return out


res = {"threshold": THRESHOLD, "seed": SEED,
       "definitions": {
           "orig": "neighbours (cosine >= 0.98, self excluded) in the full training partition tr, which contains R (archived definition, biased toward the reference arm)",
           "pool": "neighbours in the pool P = tr minus R only; neither R nor the test fold is counted",
           "all": "neighbours among all images (tr plus test fold); both arms' anchor sets are counted"},
       "phase2pr_J40": summarise(r),
       "phase2pe_J30": summarise(r[r.rep < 30])}
# sanity check against archived outputs
pt = json.load(open(os.path.join(os.path.dirname(SPLIT_CSV), "fyp_phase2pt_results", "results.json")))["typicality_check"]
res["sanity_vs_archived_2PT"] = {
    "archived_mean_ref": pt["overall_mean_ref"], "recomputed_mean_ref": res["phase2pr_J40"]["orig"]["mean_ref"],
    "archived_mean_test": pt["overall_mean_test"], "recomputed_mean_test": res["phase2pr_J40"]["orig"]["mean_test"],
    "archived_share_ref_ge_test": pt["share_reps_ref_mean_ge_test_mean"],
    "recomputed_share_ref_ge_test": res["phase2pr_J40"]["orig"]["share_draws_ref_ge_test"]}
res["sanity_reproduced"] = bool(
    abs(res["sanity_vs_archived_2PT"]["archived_mean_ref"] - res["sanity_vs_archived_2PT"]["recomputed_mean_ref"]) < 1e-9
    and abs(res["sanity_vs_archived_2PT"]["archived_mean_test"] - res["sanity_vs_archived_2PT"]["recomputed_mean_test"]) < 1e-9)
r.to_csv(OUT_JSON.replace(".json", "_rows.csv"), index=False)
json.dump(res, open(OUT_JSON, "w"), indent=1)
print(json.dumps(res, indent=1))
