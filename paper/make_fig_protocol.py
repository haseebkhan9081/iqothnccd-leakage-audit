"""Redraw the protocol-effect figure from the archived Phase 2X results.

The notebook's own version puts one tick per (architecture, protocol) pair, so
with five architectures the ten labels overlap into an unreadable band. Here each
architecture gets a single tick and the two protocols are drawn as an offset
pair, which is also the comparison the figure exists to show.

Reads results_archive/phase2x.json so the figure cannot drift from the tables.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "..", "results_archive", "phase2x.json")
OUT = os.path.join(HERE, "figures", "fig_protocol_effect.png")

# Ordered strongest-effect first, matching the order of Table 4 in the paper.
ORDER = ["ViT-B/16 (ImageNet pretrained)", "ResNet50 (pretrained)",
         "EfficientNetB0 (pretrained)", "ViT-small (from scratch)",
         "ViT-30 (from scratch)"]
SHORT = {"ViT-B/16 (ImageNet pretrained)": "ViT-B/16\npretrained",
         "ResNet50 (pretrained)": "ResNet50\npretrained",
         "EfficientNetB0 (pretrained)": "EfficientNet-B0\npretrained",
         "ViT-small (from scratch)": "ViT-small\nscratch",
         "ViT-30 (from scratch)": "ViT-30\nscratch"}
METRICS = [("accuracy", "Accuracy"),
           ("balanced_accuracy", "Balanced accuracy"),
           ("macro_f1", "Macro-F1")]
RED, BLUE = "#c0392b", "#2471a3"

with open(ARCHIVE, encoding="utf-8") as fh:
    per_fold = json.load(fh)["per_fold"]


def folds(arch, proto, metric):
    return [r[metric] for r in per_fold
            if r["architecture"] == arch and r["protocol"] == proto]


fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
x = np.arange(len(ORDER))

for ax, (metric, label) in zip(axes, METRICS):
    for proto, colour, dx in (("image-level", RED, -0.16),
                              ("grouped", BLUE, 0.16)):
        means, sds = [], []
        for i, arch in enumerate(ORDER):
            v = folds(arch, proto, metric)
            means.append(np.mean(v))
            sds.append(np.std(v, ddof=1))
            ax.scatter([i + dx] * len(v), v, color=colour, alpha=0.25, s=18,
                       zorder=2, linewidths=0)
        ax.errorbar(x + dx, means, yerr=sds, fmt="o", color=colour,
                    markersize=7, capsize=4, linewidth=1.6, zorder=3,
                    label=proto)
    ax.axhline(1 / 3, color="grey", linestyle=":", linewidth=1, zorder=1)
    ax.set_title(label, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

axes[0].set_ylabel("score")
axes[0].legend(loc="upper right", fontsize=9, framealpha=0.9)
axes[2].text(0.98, 0.355, "chance (1/3)", transform=axes[2].get_yaxis_transform(),
             ha="right", va="bottom", fontsize=8, color="grey")
fig.suptitle("Five-fold cross-validation under each partitioning protocol: "
             "individual folds (faint) with mean $\\pm$ 1 s.d.", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT, dpi=200)
print("wrote", OUT)

# Echo the means so they can be eyeballed against Table 3 in the paper.
for arch in ORDER:
    a = np.mean(folds(arch, "image-level", "balanced_accuracy"))
    b = np.mean(folds(arch, "grouped", "balanced_accuracy"))
    print(f"  {arch:34s} bal: image {a:.4f}  grouped {b:.4f}  diff {a - b:+.4f}")
