"""Redraw the single-draw threshold-sweep figure from ../results_archive/phase2t.json.

The notebook's version titled the right panel "Leakage vs how strict 'duplicate' is"
and labelled the curve a "leakage effect". The paper reports it as a size-controlled
deduplication effect (DKFZ IMSY review, Oct 2026), so the figure uses that wording.

    python make_fig_dedup_sweep.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
curve = sorted(json.load(open(os.path.join(HERE, "..", "results_archive", "phase2t.json"),
                              encoding="utf-8"))["curve"],
               key=lambda r: -r["threshold"])
t = [r["threshold"] for r in curve]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
a.plot(t, [r["pct_train_removed"] for r in curve], "o-", color="#5b4a8b")
a.set_title("Training set removed", fontsize=11)
a.set_ylabel("% of training set", fontsize=10)
b.errorbar(t, [r["size_controlled_effect"] for r in curve],
           yerr=[r["effect_sd"] for r in curve], fmt="o-", color="#c9a3a0", capsize=3,
           label="single draw (first version)")
# the repeated version (20 random deletions per fold) for the same model
nr = json.load(open(os.path.join(HERE, "..", "results_archive", "phase2nr.json"),
                    encoding="utf-8"))["verdict"]
import statistics
pts = [v for v in nr if v["architecture"].startswith("EfficientNet")]
b.errorbar([v["threshold"] for v in pts], [v["effect"] for v in pts],
           yerr=[statistics.stdev(v["effect_per_fold"]) for v in pts],
           fmt="s", color="#b03a2e", capsize=3, markersize=6,
           label="20 random draws per fold")
b.legend(fontsize=8.5, loc="lower right")
b.axhline(0, color="grey", lw=0.7)
b.set_title("Size-controlled deduplication effect", fontsize=11)
b.set_ylabel("effect (balanced accuracy)", fontsize=10)
for ax in (a, b):
    ax.set_xlabel("duplicate threshold (cosine)", fontsize=10)
    ax.invert_xaxis(); ax.tick_params(labelsize=9)
    ax.grid(alpha=0.3); ax.set_axisbelow(True)
fig.tight_layout()
out = os.path.join(HERE, "figures", "fig_dedup_sweep.png")
fig.savefig(out, dpi=220)
print("wrote", out)
