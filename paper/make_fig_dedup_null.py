"""
Figure for Phase 2N v2: per-fold random-deletion null (20 draws) against the
dedup arm (5 seeds), from ../results_archive/phase2nr.json.

    python make_fig_dedup_null.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "results_archive", "phase2nr.json"),
                   encoding="utf-8"))
runs = d["per_run"]
conds = [(0, "ResNet50, 0.98"), (1, "EfficientNet-B0, 0.98"), (2, "EfficientNet-B0, 0.94")]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=False)
for ax, (ci, title) in zip(axes, conds):
    for k in range(5):
        r = [x["balanced_accuracy"] for x in runs
             if x["ci"] == ci and x["fold"] == k and x["arm"] == "random"]
        dd = [x["balanced_accuracy"] for x in runs
              if x["ci"] == ci and x["fold"] == k and x["arm"] == "dedup"]
        v = ax.violinplot([r], positions=[k], widths=0.75, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor("#9db8d3"); b.set_alpha(0.6)
        ax.scatter([k] * len(dd), dd, color="#b03a2e", s=12, zorder=3)
    ax.set_xticks(range(5)); ax.set_xlabel("fold", fontsize=9)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(labelsize=8); ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
axes[0].set_ylabel("balanced accuracy", fontsize=9)
fig.tight_layout()
out = os.path.join(HERE, "figures", "fig_dedup_null.png")
fig.savefig(out, dpi=220)
print("wrote", out)
