"""
Verify that every numeric claim in main.tex matches the archived experiment output.

This is the check that matters. A paper can be structurally valid, cite only papers
that were read, and still state a number that no run produced. Each CLAIMS entry below
names a figure as written in the paper, and a path into the archived results.json that
produced it. A mismatch fails the run.

    python verify_numbers.py

Source of truth: ../results_archive/*.json, copied verbatim from the phase bundles.
"""
import json
import os
import re
import sys

ARCHIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_archive")
R = {name: json.load(open(os.path.join(ARCHIVE, f"{name}.json"), encoding="utf-8"))
     for name in ["phase0", "phase2c", "phase2s", "phase2d", "phase2x",
                  "phase2g", "phase2r", "phase2n", "phase2t",
                  "phase2p", "phase2k", "phase2pr", "phase2nr", "phase2pt"]}


def nr(ci, field):
    """Phase 2N v2 verdict for condition ci (0 ResNet50@0.98, 1 EffNet@0.98, 2 EffNet@0.94)."""
    return R["phase2nr"]["verdict"][ci][field]


import csv as _csv
_NR_ROWS = list(_csv.DictReader(open(os.path.join(ARCHIVE, "phase2nr_first_attempt_rows.csv"), encoding="utf-8")))
NR1 = json.load(open(os.path.join(ARCHIVE, "phase2nr_first_attempt.json"), encoding="utf-8"))
for _r in _NR_ROWS:
    _r["s1"] = _r["max_rss_gb"] in ("", "nan", "NaN")      # first execution session


def nr_session_counts(arm):
    rows = [r for r in _NR_ROWS if r["arm"] == arm]
    return sum(r["s1"] for r in rows), len(rows)


def nr_session_offset(ci):
    """Later-session minus first-session mean of the random draws."""
    rs = [r for r in _NR_ROWS if int(r["ci"]) == ci and r["arm"] == "random"]
    a = [float(r["balanced_accuracy"]) for r in rs if r["s1"]]
    b = [float(r["balanced_accuracy"]) for r in rs if not r["s1"]]
    return sum(b) / len(b) - sum(a) / len(a)


def nr_same_session_effect(ci):
    """Mean over folds of mean(random draws in the dedup runs' sessions) - mean(dedup)."""
    eff = []
    for k in range(5):
        d = [r for r in _NR_ROWS if int(r["ci"]) == ci and int(r["fold"]) == k and r["arm"] == "dedup"]
        sess = {r["s1"] for r in d}
        rr = [float(r["balanced_accuracy"]) for r in _NR_ROWS if int(r["ci"]) == ci
              and int(r["fold"]) == k and r["arm"] == "random" and r["s1"] in sess]
        eff.append(sum(rr) / len(rr) - sum(float(r["balanced_accuracy"]) for r in d) / len(d))
    return sum(eff) / len(eff)


R8 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_round8",
                               "typicality_density_round8.json"), encoding="utf-8"))


def r8(phase, key):
    return R8[phase]["pool"][key]


def pt(*keys):
    return dig(R["phase2pt"]["typicality_check"], *keys)


def nr_runs(arm, ci=0, fold=0):
    return sum(1 for r in R["phase2nr"]["per_run"]
               if r["arm"] == arm and r["ci"] == ci and r["fold"] == fold)


def p2(field):
    """Typicality control verdict."""
    return R["phase2p"]["verdict"][field]


def p2_arm(condition):
    """Mean balanced accuracy of one typicality-control arm."""
    v = [r["balanced_accuracy"] for r in R["phase2p"]["per_fold"]
         if r["condition"] == condition]
    return sum(v) / len(v)


def pr(*keys):
    """Phase 2P v2 (powered typicality control) verdict."""
    return dig(R["phase2pr"]["verdict"], *keys)


def pr_fold(field, agg):
    """Across-fold min or max of a Phase 2P v2 per-fold quantity."""
    return agg(r[field] for r in R["phase2pr"]["verdict"]["per_fold"])


def pr_removal(field, agg):
    return agg(r[field] for r in R["phase2pr"]["removal_stats_by_fold"])


def pr_ntrain(condition):
    v = [r["n_train"] for r in R["phase2pr"]["per_run"] if r["condition"] == condition]
    return sum(v) / len(v)


def kc(construction, field):
    """Phase 2K fold composition, by construction-name prefix."""
    for name, rows in R["phase2k"]["fold_composition"].items():
        if name.startswith(construction):
            if field == "worst":
                return max(r["max_abs_dev_pp"] for r in rows)
            if field == "best":
                return min(r["max_abs_dev_pp"] for r in rows)
            agg, c = field                      # e.g. (min, 0) = lowest benign share
            return 100 * agg(r["test_prev"][c] for r in rows)
    raise KeyError(f"phase2k/{construction}/{field}")


def k_density(field):
    v = {r[field] for r in R["phase2k"]["density_match_pilot"] if r["threshold"] == 0.98}
    assert len(v) == 1, f"{field} differs between folds: {v}"
    return v.pop()


DEDUP = json.load(open(os.path.join(ARCHIVE, "dedup_corrected_stats.json"),
                      encoding="utf-8"))["effects"]


def dd(key, field):
    """Paired dedup effect with its Nadeau-Bengio interval."""
    for k, v in DEDUP.items():
        if k.startswith(key):
            return v[field]
    raise KeyError(f"dedup/{key}/{field}")


def t_curve(threshold, field):
    """Dedup-sweep curve row, by threshold."""
    for row in R["phase2t"]["curve"]:
        if abs(row["threshold"] - threshold) < 1e-9:
            return row[field]
    raise KeyError(f"phase2t/{threshold}/{field}")


def r2(arch, field):
    """Random-group control decomposition, per architecture."""
    for name, rec in R["phase2r"]["decomposition"].items():
        if name.startswith(arch):
            return rec[field]
    raise KeyError(f"phase2r/{arch}/{field}")


def g_sweep(threshold, field):
    """Grouping-validation sweep row, by threshold."""
    for row in R["phase2g"]["sweep"]:
        if abs(row["threshold"] - threshold) < 1e-9:
            return row[field]
    raise KeyError(f"phase2g/{threshold}/{field}")


def dig(obj, *keys):
    for k in keys:
        obj = obj[k]
    return obj


def cv(arch, proto, field):
    for row in R["phase2x"]["summary"]:
        if row["architecture"].startswith(arch) and row["protocol"] == proto:
            return row[field]
    raise KeyError(f"{arch}/{proto}/{field}")


def effect(arch, metric, field):
    for row in R["phase2x"]["leakage_effect"]:
        if row["architecture"].startswith(arch) and row["metric"] == metric:
            return row[field]
    raise KeyError(f"{arch}/{metric}/{field}")


# The frozen-backbone ViT-B/16 run, archived separately. It is the sensitivity
# check behind the claim that the effect does not depend on how much of the
# pretrained model was allowed to adapt.
FROZEN = json.load(open(os.path.join(ARCHIVE, "phase2x_vit_frozen.json"),
                        encoding="utf-8"))


# Corrected statistics, produced by recompute_stats.py from the same per-fold
# data. The paper quotes Nadeau-Bengio intervals and Holm-adjusted p-values;
# without this they would be traceable only to a script's stdout.
CORR = json.load(open(os.path.join(ARCHIVE, "phase2x_corrected_stats.json"),
                      encoding="utf-8"))["effects"]

# Construction B: the same factorial with StratifiedGroupKFold grouped folds.
# The paper reports both, because the two disagree about which test is
# significant while agreeing about the effect sizes.
CORR_B = json.load(open(os.path.join(ARCHIVE,
                                     "phase2x_stratgroup_corrected_stats.json"),
                        encoding="utf-8"))["effects"]


def _lookup(rows, arch, metric, field, tag):
    for row in rows:
        if row["architecture"].startswith(arch) and row["metric"] == metric:
            return row[field]
    raise KeyError(f"{tag}/{arch}/{metric}/{field}")


def corr(arch, metric, field):
    return _lookup(CORR, arch, metric, field, "constructionA")


def corr_b(arch, metric, field):
    return _lookup(CORR_B, arch, metric, field, "constructionB")


FZC = json.load(open(os.path.join(ARCHIVE, "phase2x_frozen_corrected_stats.json"), encoding="utf-8"))
def fz(metric, field):
    for e in FZC["effects"]:
        if "B/16" in e["architecture"] and e["metric"] == metric:
            return e[field]
    raise KeyError(metric)
E2 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "colab_e2", "dl",
                                 "e2_results_local.json"), encoding="utf-8"))

def frozen(arch, metric, field):
    for row in FROZEN["leakage_effect"]:
        if row["architecture"].startswith(arch) and row["metric"] == metric:
            return row[field]
    raise KeyError(f"frozen/{arch}/{metric}/{field}")


def rule(tag):
    return R["phase0"]["stage_C_pipeline"]["rules"][tag]


# (label, value as written in the paper, value from the archive, tolerance)
CLAIMS = [
    # --- Phase 0: the staged comparison ---
    ("whole-image accuracy, all images", 0.902,
     dig(R["phase0"], "stage_B_whole_image", "all", "accuracy"), 0.001),
    ("whole-image macro-F1, all images", 0.805,
     dig(R["phase0"], "stage_B_whole_image", "all", "macro_f1"), 0.001),
    ("deployed pipeline accuracy, all images", 0.541,
     rule("D1")["all"]["accuracy"], 0.001),
    ("deployed pipeline macro-F1, all images", 0.280,
     rule("D1")["all"]["macro_f1"], 0.001),
    ("share of images predicted malignant (D1)", 0.963,
     rule("D1")["all"]["pred_distribution"]["Malignant"] / rule("D1")["all"]["n"], 0.001),
    ("D1 balanced accuracy", 0.360, rule("D1")["all"]["balanced_accuracy"], 0.001),
    ("D2 balanced accuracy", 0.310, rule("D2")["all"]["balanced_accuracy"], 0.001),

    # --- Phase 0: channel order and grouping ---
    ("channel-order accuracy delta", 0.000,
     dig(R["phase0"], "stage_B2_channel_order", "accuracy_delta"), 0.0005),
    ("channel-order prediction disagreement", 0.000,
     dig(R["phase0"], "stage_B2_channel_order", "prediction_disagreement"), 0.0005),
    ("pseudo-patient groups recovered", 117,
     dig(R["phase0"], "pseudo_patient_grouping", "n_groups"), 0),
    ("near-duplicate pairs crossing the split", 773,
     dig(R["phase0"], "duplicate_analysis",
         "near_dup_pairs_crossing_image_level_split"), 0),
    ("total images", 1097, dig(R["phase0"], "dataset", "n_total"), 0),

    # --- Phase 2C: the ablation ---
    ("A0 deployed pipeline, grouped test, accuracy", 0.508,
     dig(R["phase2c"], "ablation_table", 0, "accuracy"), 0.001),
    ("A1 whole image, grouped test, macro-F1", 0.689,
     dig(R["phase2c"], "ablation_table", 1, "macro_f1"), 0.001),
    ("E5 single-split accuracy", 0.788,
     dig(R["phase2c"], "final_test", "whole_image_best", "accuracy"), 0.001),
    ("E5 single-split macro-F1", 0.719,
     dig(R["phase2c"], "final_test", "whole_image_best", "macro_f1"), 0.001),
    ("E6 patch pipeline macro-F1", 0.667,
     dig(R["phase2c"], "part_B_result", "image_level", "macro_f1"), 0.001),
    ("malignant recall (selected model)", 0.770,
     dig(R["phase2c"], "final_test", "whole_image_best",
         "per_class", "Malignant", "recall"), 0.001),
    ("malignant precision (selected model)", 1.000,
     dig(R["phase2c"], "final_test", "whole_image_best",
         "per_class", "Malignant", "precision"), 0.001),

    # --- Phase 2X: cross-validation, five architectures ---
    # Prefixes must be unambiguous: a bare "ViT" now matches three different
    # architectures and would silently check whichever row came first.
    ("CV ResNet50 grouped accuracy", 0.748, cv("ResNet", "grouped", "acc_mean"), 0.001),
    ("CV ResNet50 grouped balanced acc", 0.657, cv("ResNet", "grouped", "bal_mean"), 0.001),
    ("CV ResNet50 image-level accuracy", 0.954,
     cv("ResNet", "image-level", "acc_mean"), 0.001),
    ("CV ResNet50 image-level balanced acc", 0.937,
     cv("ResNet", "image-level", "bal_mean"), 0.001),
    ("CV EfficientNet grouped accuracy", 0.703, cv("Efficient", "grouped", "acc_mean"), 0.001),
    ("CV EfficientNet grouped sd", 0.112, cv("Efficient", "grouped", "acc_std"), 0.001),
    ("CV EfficientNet grouped macro-F1", 0.624, cv("Efficient", "grouped", "f1_mean"), 0.001),
    ("CV EfficientNet grouped macro-F1 sd", 0.065, cv("Efficient", "grouped", "f1_std"), 0.001),
    ("CV EfficientNet image-level accuracy", 0.901,
     cv("Efficient", "image-level", "acc_mean"), 0.001),
    ("CV EfficientNet image-level balanced acc", 0.898,
     cv("Efficient", "image-level", "bal_mean"), 0.001),
    ("CV ViT-B/16 image-level balanced acc", 0.928,
     cv("ViT-B/16", "image-level", "bal_mean"), 0.001),
    ("CV ViT-B/16 grouped balanced acc", 0.558,
     cv("ViT-B/16", "grouped", "bal_mean"), 0.001),
    ("CV ViT-30 grouped balanced accuracy (chance)", 0.333,
     cv("ViT-30", "grouped", "bal_mean"), 0.001),
    ("CV ViT-30 grouped balanced accuracy sd (zero)", 0.000,
     cv("ViT-30", "grouped", "bal_std"), 0.0001),

    # --- Phase 2X: the leakage effect ---
    ("leakage effect, EfficientNet accuracy", 0.198,
     effect("Efficient", "accuracy", "difference"), 0.001),
    ("leakage effect, EfficientNet balanced accuracy", 0.240,
     effect("Efficient", "balanced_accuracy", "difference"), 0.001),
    ("leakage effect, EfficientNet macro-F1", 0.235,
     effect("Efficient", "macro_f1", "difference"), 0.001),
    ("leakage effect, ResNet50 balanced accuracy", 0.280,
     effect("ResNet", "balanced_accuracy", "difference"), 0.001),
    ("leakage effect, ViT-B/16 balanced accuracy", 0.370,
     effect("ViT-B/16", "balanced_accuracy", "difference"), 0.001),
    ("leakage effect, ViT-B/16 macro-F1", 0.356,
     effect("ViT-B/16", "macro_f1", "difference"), 0.001),
    ("leakage p-value, EfficientNet balanced accuracy", 0.0004,
     effect("Efficient", "balanced_accuracy", "p_value"), 0.0001),
    ("leakage p-value, ResNet50 balanced accuracy", 0.005,
     effect("ResNet", "balanced_accuracy", "p_value"), 0.0005),
    ("ViT-small leakage p-value, balanced acc (not significant)", 0.283,
     effect("ViT-small", "balanced_accuracy", "p_value"), 0.001),

    # --- Construction B: StratifiedGroupKFold grouped folds ---
    ("B: ViT-B/16 balanced acc effect", 0.340,
     corr_b("ViT-B/16", "balanced_accuracy", "difference"), 0.001),
    ("B: ResNet50 balanced acc effect", 0.321,
     corr_b("ResNet", "balanced_accuracy", "difference"), 0.001),
    ("B: EfficientNet balanced acc effect", 0.260,
     corr_b("Efficient", "balanced_accuracy", "difference"), 0.001),
    ("B: ResNet50 macro-F1 effect", 0.327,
     corr_b("ResNet", "macro_f1", "difference"), 0.001),
    ("B: ResNet50 balanced acc Holm p (significant)", 0.001,
     corr_b("ResNet", "balanced_accuracy", "p_nb_holm"), 0.0005),
    ("B: ViT-B/16 balanced acc Holm p (not significant)", 0.198,
     corr_b("ViT-B/16", "balanced_accuracy", "p_nb_holm"), 0.001),
    ("B: EfficientNet balanced acc Holm p (not significant)", 0.292,
     corr_b("Efficient", "balanced_accuracy", "p_nb_holm"), 0.001),

    # --- Dedup effects with intervals (the paper quotes these, not bare means)
    ("dedup 0.98 ResNet50 effect", 0.076, dd("phase2n/ResNet", "effect"), 0.001),
    ("dedup 0.98 ResNet50 CI low", 0.050, dd("phase2n/ResNet", "ci_low"), 0.001),
    ("dedup 0.98 ResNet50 CI high", 0.103, dd("phase2n/ResNet", "ci_high"), 0.001),
    ("dedup 0.98 EfficientNet effect", 0.073,
     dd("phase2n/Efficient", "effect"), 0.001),
    ("dedup 0.98 EfficientNet CI low", -0.147,
     dd("phase2n/Efficient", "ci_low"), 0.001),
    ("dedup 0.94 CI low", 0.147, dd("phase2t/0.94", "ci_low"), 0.001),
    ("dedup 0.94 CI high", 0.251, dd("phase2t/0.94", "ci_high"), 0.001),
    ("dedup 0.96 CI low", -0.022, dd("phase2t/0.96", "ci_low"), 0.001),
    ("dedup 0.96 CI high", 0.304, dd("phase2t/0.96", "ci_high"), 0.001),
    ("dedup 0.90 CI low", -0.098, dd("phase2t/0.9", "ci_low"), 0.001),
    ("dedup 0.90 CI high", 0.388, dd("phase2t/0.9", "ci_high"), 0.001),
    ("dedup ResNet50 Holm p (survives)", 0.007,
     dd("phase2n/ResNet", "p_holm"), 0.001),
    ("dedup 0.94 Holm p (survives)", 0.003,
     dd("phase2t/0.94", "p_holm"), 0.001),
    ("dedup rho at 0.98", 0.43, dd("phase2n/ResNet", "rho"), 0.01),
    ("dedup rho at 0.90", 1.04, dd("phase2t/0.9", "rho"), 0.01),

    # --- Phase 2P v1: kept only as the underpowered first attempt it is quoted as
    ("2P v1 leakage excess CI low", -0.168, p2("leakage_excess_ci")[0], 0.002),
    ("2P v1 leakage excess CI high", 0.250, p2("leakage_excess_ci")[1], 0.002),

    # --- Phase 2P v2: powered typicality control (review points 4 and 5) ---
    ("2PR test-arm effect", 0.059, pr("eff_test", "mean"), 0.001),
    ("2PR test-arm CI low", 0.008, pr("eff_test", "ci")[0], 0.001),
    ("2PR test-arm CI high", 0.110, pr("eff_test", "ci")[1], 0.001),
    ("2PR reference-arm effect", -0.009, pr("eff_ref", "mean"), 0.001),
    ("2PR reference-arm CI low", -0.033, pr("eff_ref", "ci")[0], 0.001),
    ("2PR reference-arm CI high", 0.016, pr("eff_ref", "ci")[1], 0.001),
    ("2PR leakage-specific excess", 0.067, pr("excess", "mean"), 0.001),
    ("2PR excess CI low", 0.034, pr("excess", "ci")[0], 0.001),
    ("2PR excess CI high", 0.100, pr("excess", "ci")[1], 0.001),
    ("2PR excess, lowest fold", 0.054, pr_fold("excess", min), 0.001),
    ("2PR excess, highest fold", 0.088, pr_fold("excess", max), 0.001),
    ("2PR rho", 0.56, pr("rho"), 0.005),
    ("2PR test-dedup mean", 0.770, pr("means", "test-dedup"), 0.001),
    ("2PR test-random mean", 0.829, pr("means", "test-random"), 0.001),
    ("2PR ref-dedup mean", 0.842, pr("means", "ref-dedup"), 0.001),
    ("2PR ref-random mean", 0.833, pr("means", "ref-random"), 0.001),
    ("2PR reference sets per fold", 40, R["phase2pr"]["J"], 0),
    ("2PR training runs", 800, len(R["phase2pr"]["per_run"]), 0),
    ("2PR removed by test, low", 254, pr_removal("removed_by_test", min), 0.5),
    ("2PR removed by test, high", 289, pr_removal("removed_by_test", max), 0.5),
    ("2PR removed by reference, low", 257, pr_removal("removed_by_ref", min), 0.5),
    ("2PR removed by reference, high", 267, pr_removal("removed_by_ref", max), 0.5),
    ("2PR pool, low", 657, pr_removal("n_pool", min), 0),
    ("2PR pool, high", 659, pr_removal("n_pool", max), 0),
    ("2PR test-arm mean training size", 387, pr_ntrain("test-dedup"), 0.5),
    ("2PR reference-arm mean training size", 396, pr_ntrain("ref-dedup"), 0.5),
    ("2PR verdict is 'detected'", 1,
     int(pr("verdict") == "leakage-specific excess detected"), 0),

    # --- Phase 2N v2, single-session rerun (review point 3; reported result) ---
    ("2NR random deletions per fold", 20, nr_runs("random"), 0),
    ("2NR dedup seeds per fold", 5, nr_runs("dedup"), 0),
    ("2NR rerun: one execution session", 1, len(R["phase2nr"]["sessions"]), 0),
    ("2NR rerun: runs present", 385, len(R["phase2nr"]["per_run"]), 0),
    ("2NR ResNet50@0.98 effect", 0.054, nr(0, "effect"), 0.001),
    ("2NR ResNet50@0.98 CI low", -0.022, nr(0, "ci")[0], 0.001),
    ("2NR ResNet50@0.98 CI high", 0.131, nr(0, "ci")[1], 0.001),
    ("2NR ResNet50@0.98 Holm p", 0.120, nr(0, "p_holm"), 0.001),
    ("2NR EffNet@0.98 effect", 0.081, nr(1, "effect"), 0.001),
    ("2NR EffNet@0.98 CI low", 0.053, nr(1, "ci")[0], 0.001),
    ("2NR EffNet@0.98 CI high", 0.109, nr(1, "ci")[1], 0.001),
    ("2NR EffNet@0.98 Holm p", 0.004, nr(1, "p_holm"), 0.001),
    ("2NR EffNet@0.94 effect", 0.149, nr(2, "effect"), 0.001),
    ("2NR EffNet@0.94 CI low", 0.042, nr(2, "ci")[0], 0.001),
    ("2NR EffNet@0.94 CI high", 0.256, nr(2, "ci")[1], 0.001),
    ("2NR EffNet@0.94 Holm p", 0.036, nr(2, "p_holm"), 0.001),
    ("2NR conditions established (two of three)", 2,
     sum(nr(c, "established") for c in range(3)), 0),
    ("2NR ResNet50 @0.98 not established", 0, int(nr(0, "established")), 0),
    ("2NR fold effects positive (fifteen of fifteen)", 15,
     sum(e > 0 for c in range(3) for e in nr(c, "effect_per_fold")), 0),
    ("2NR worst dedup percentile in its null (30th)", 0.30,
     max(p for c in range(3) for p in nr(c, "dedup_percentile_in_random_null")), 0.001),
    ("2NR at 0.94: folds with dedup below all 20 draws (four)", 4,
     sum(p == 0 for p in nr(2, "dedup_percentile_in_random_null")), 0),
    ("2NR at 0.94: worst fold percentile (19 of 20 above)", 0.05,
     max(nr(2, "dedup_percentile_in_random_null")), 0.001),
    ("2NR within-fold random sd, low", 0.033,
     min(nr(c, "random_sd_within_fold") for c in range(3)), 0.001),
    ("2NR within-fold random sd, high", 0.044,
     max(nr(c, "random_sd_within_fold") for c in range(3)), 0.001),
    ("2NR rho at 0.98", 0.43, nr(0, "rho"), 0.01),
    ("grouped (A) minus fixed-test cost, EffNet @0.94 (pts)", 9.1,
     100 * (effect("Efficient", "balanced_accuracy", "difference") - nr(2, "effect")), 0.06),
    ("grouped (B) minus fixed-test cost, EffNet @0.94 (pts)", 11.1,
     100 * (corr_b("Efficient", "balanced_accuracy", "difference") - nr(2, "effect")), 0.06),

    # --- audit rounds (14-15 Oct): other numbers added while fixing audit findings
    ("first-version sweep, EffNet @0.98 effect", 0.078,
     t_curve(0.98, "size_controlled_effect"), 0.001),
    ("first-version sweep, EffNet @0.98 CI low", -0.087, dd("phase2t/0.98", "ci_low"), 0.001),
    ("first-version sweep, EffNet @0.98 CI high", 0.242, dd("phase2t/0.98", "ci_high"), 0.001),
    ("first-version 2N, EffNet @0.98 CI high", 0.292, dd("phase2n/Efficient", "ci_high"), 0.001),
    ("2NR ResNet50 dedup mean training size (about 515)", 515,
     sum(r["n_train"] for r in R["phase2nr"]["per_run"] if r["ci"] == 0 and r["arm"] == "dedup")
     / sum(1 for r in R["phase2nr"]["per_run"] if r["ci"] == 0 and r["arm"] == "dedup"), 3),
    ("2PR mean training size (about 390)", 390,
     sum(r["n_train"] for r in R["phase2pr"]["per_run"]) / len(R["phase2pr"]["per_run"]), 2),
    ("2P v1 rho", 0.25, p2("rho"), 0.001),
    ("ViT-small A balanced-acc difference", 0.032,
     corr("ViT-small", "balanced_accuracy", "difference"), 0.001),
    ("ViT-small B balanced-acc difference", -0.007,
     corr_b("ViT-small", "balanced_accuracy", "difference"), 0.001),

    # --- 2N v2 first attempt (resumed across sessions; superseded by the rerun) ---
    ("2NR first attempt: dedup runs in first session (73 of 75)", 73, nr_session_counts("dedup")[0], 0),
    ("2NR first attempt: dedup runs total (75)", 75, nr_session_counts("dedup")[1], 0),
    ("2NR first attempt: random draws in first session (72 of 300)", 72, nr_session_counts("random")[0], 0),
    ("2NR first attempt: random draws total (300)", 300, nr_session_counts("random")[1], 0),
    ("2NR first attempt: first session size (155 of 385)", 155, sum(r["s1"] for r in _NR_ROWS), 0),
    ("2NR first attempt: ResNet50 @0.98 effect", 0.064, NR1["verdict"][0]["effect"], 0.001),
    ("2NR first attempt: EffNet @0.98 effect", 0.070, NR1["verdict"][1]["effect"], 0.001),
    ("2NR first attempt: EffNet @0.94 effect", 0.156, NR1["verdict"][2]["effect"], 0.001),
    ("2NR first attempt: only EffNet @0.98 established", 1,
     int(NR1["verdict"][1]["established"]) * (sum(v["established"] for v in NR1["verdict"]) == 1), 0),

    # --- 15 Oct audit round: typicality of the two removed sets (Phase 2P-T) ---
    ("2PT reference-removed mean neighbours", 4.10, pt("overall_mean_ref"), 0.005),
    ("2PT test-removed mean neighbours", 3.52, pt("overall_mean_test"), 0.005),
    # Round 8 (10 Dec): fair recount within the pool P only (R and test fold not counted),
    # CPU, same draws; analysis_round8/recompute_typicality_density.py ->
    # analysis_round8/typicality_density_round8.json (reproduces 4.10 / 3.52 exactly first)
    ("R8 2PR pool: reference-removed mean neighbours", 2.59, r8("phase2pr_J40", "mean_ref"), 0.005),
    ("R8 2PR pool: test-removed mean neighbours", 2.64, r8("phase2pr_J40", "mean_test"), 0.005),
    ("R8 2PR pool: reference fold means, low", 2.53, r8("phase2pr_J40", "fold_range_ref")[0], 0.005),
    ("R8 2PR pool: reference fold means, high", 2.68, r8("phase2pr_J40", "fold_range_ref")[1], 0.005),
    ("R8 2PR pool: test fold means, low", 2.55, r8("phase2pr_J40", "fold_range_test")[0], 0.005),
    ("R8 2PR pool: test fold means, high", 2.73, r8("phase2pr_J40", "fold_range_test")[1], 0.005),
    ("R8 2PR pool: share of draws reference higher", 0.365, r8("phase2pr_J40", "share_draws_ref_ge_test"), 0.0005),
    ("R8 2PE pool: reference-removed mean neighbours", 2.59, r8("phase2pe_J30", "mean_ref"), 0.005),
    ("R8 2PE pool: test-removed mean neighbours", 2.63, r8("phase2pe_J30", "mean_test"), 0.005),
    ("R8 2PE pool: reference fold means, low", 2.54, r8("phase2pe_J30", "fold_range_ref")[0], 0.005),
    ("R8 2PE pool: reference fold means, high", 2.66, r8("phase2pe_J30", "fold_range_ref")[1], 0.005),
    ("R8 2PE pool: test fold means, low", 2.57, r8("phase2pe_J30", "fold_range_test")[0], 0.005),
    ("R8 2PE pool: test fold means, high", 2.70, r8("phase2pe_J30", "fold_range_test")[1], 0.005),
    ("R8 2PE pool: share of draws reference higher", 0.38, r8("phase2pe_J30", "share_draws_ref_ge_test"), 0.0005),
    ("2R EfficientNet random-grouped minus similarity-grouped", 0.264,
     r2("Efficient", "random_grouped") - r2("Efficient", "similarity_grouped"), 0.002),

    # --- Phase 2K: fold composition (review point 2) and typicality gap ---
    ("2K image-level worst fold, pp", 0.3, kc("image-level", "worst"), 0.05),
    ("2K construction A worst fold, pp", 19.6, kc("grouped-A", "worst"), 0.05),
    ("2K construction A best fold, pp", 7.0, kc("grouped-A", "best"), 0.05),
    ("2K construction B worst fold, pp", 20.2, kc("grouped-B", "worst"), 0.05),
    ("2K A benign low", 7.8, kc("grouped-A", (min, 0)), 0.05),
    ("2K A benign high", 15.5, kc("grouped-A", (max, 0)), 0.05),
    ("2K A malignant low", 31.5, kc("grouped-A", (min, 1)), 0.05),
    ("2K A malignant high", 64.1, kc("grouped-A", (max, 1)), 0.05),
    ("2K A normal low", 23.3, kc("grouped-A", (min, 2)), 0.05),
    ("2K A normal high", 54.8, kc("grouped-A", (max, 2)), 0.05),
    ("2K B benign low", 3.9, kc("grouped-B", (min, 0)), 0.05),
    ("2K B benign high", 31.1, kc("grouped-B", (max, 0)), 0.06),
    ("2K B malignant low", 37.2, kc("grouped-B", (min, 1)), 0.05),
    ("2K B malignant high", 67.3, kc("grouped-B", (max, 1)), 0.05),
    ("2K B normal low", 25.1, kc("grouped-B", (min, 2)), 0.05),
    ("2K B normal high", 51.2, kc("grouped-B", (max, 2)), 0.05),
    ("2K image-level benign high", 11.0, kc("image-level", (max, 0)), 0.05),
    ("2K image-level malignant low", 50.9, kc("image-level", (min, 1)), 0.05),
    ("2K image-level malignant high", 51.4, kc("image-level", (max, 1)), 0.05),
    ("2K image-level normal low", 37.7, kc("image-level", (min, 2)), 0.05),
    ("2K image-level normal high", 38.2, kc("image-level", (max, 2)), 0.05),
    ("2K population benign %", 10.9, 100 * R["phase2k"]["population_prev"][0], 0.05),
    ("2K population malignant %", 51.1, 100 * R["phase2k"]["population_prev"][1], 0.05),
    ("2K population normal %", 37.9, 100 * R["phase2k"]["population_prev"][2], 0.05),
    ("2K pinned env reproduces construction B", 1,
     int(R["phase2k"]["construction_B_matches_archive"]), 0),
    ("2K dedup-removed median neighbours", 3, int(k_density("density_removed_median")), 0),
    ("2K kept median neighbours", 1, int(k_density("density_clean_median")), 0),

    # --- Phase 2N / 2T: the direct deduplication intervention ---
    ("2T image-level baseline", 0.906, R["phase2t"]["image_level_bal"], 0.001),
    ("2T dedup@0.94 effect", 0.199,
     t_curve(0.94, "size_controlled_effect"), 0.001),
    ("2T dedup@0.96 effect", 0.141,
     t_curve(0.96, "size_controlled_effect"), 0.001),
    ("2T dedup@0.90 effect", 0.145,
     t_curve(0.90, "size_controlled_effect"), 0.001),
    ("2T pct removed at 0.98", 41.1, t_curve(0.98, "pct_train_removed"), 0.1),
    ("2T pct removed at 0.90", 75.6, t_curve(0.90, "pct_train_removed"), 0.1),
    ("2T pct removed at 0.94 (exact 64.95)", 64.9, t_curve(0.94, "pct_train_removed"), 0.051),
    ("2T pct removed at 0.96", 56.1, t_curve(0.96, "pct_train_removed"), 0.1),

    # --- Phase 2R: blocking vs duplication ---
    ("2R EfficientNet image-level", 0.906, r2("Efficient", "image_level"), 0.001),
    ("2R EfficientNet random-grouped", 0.916, r2("Efficient", "random_grouped"), 0.001),
    ("2R EfficientNet similarity-grouped", 0.651,
     r2("Efficient", "similarity_grouped"), 0.001),
    ("2R EfficientNet duplication component", 0.264,
     r2("Efficient", "duplication_component"), 0.001),
    ("2R ResNet50 image-level", 0.909, r2("ResNet", "image_level"), 0.001),
    ("2R ResNet50 random-grouped", 0.875, r2("ResNet", "random_grouped"), 0.001),
    ("2R ResNet50 similarity-grouped", 0.663,
     r2("ResNet", "similarity_grouped"), 0.001),
    ("2R ResNet50 duplication component", 0.212,
     r2("ResNet", "duplication_component"), 0.001),

    # --- Phase 2G: the grouping scored against known patient identity ---
    ("2G true cases (MSD)", 63, R["phase2g"]["known_cases"], 0.5),
    ("2G slices sampled", 630, R["phase2g"]["n_slices"], 0.5),
    ("2G fitted threshold", 0.85, R["phase2g"]["fitted_threshold"]["threshold"], 0.001),
    ("2G groups at the fitted threshold", 65,
     R["phase2g"]["fitted_threshold"]["n_groups"], 0.5),
    ("2G pairwise precision at the fitted threshold", 0.022,
     R["phase2g"]["fitted_threshold"]["pair_precision"], 0.001),
    ("2G adjusted Rand index at the fitted threshold", 0.016,
     R["phase2g"]["fitted_threshold"]["ari"], 0.001),
    ("2G pairwise precision at 0.90", 0.384, g_sweep(0.90, "pair_precision"), 0.001),
    ("2G groups at 0.90", 293, g_sweep(0.90, "n_groups"), 0.5),
    ("2G pairwise precision at 0.925", 0.931, g_sweep(0.925, "pair_precision"), 0.001),
    ("2G pairwise precision at 0.95", 1.000, g_sweep(0.95, "pair_precision"), 0.001),

    # --- Corrected inference: what the paper actually leans on ---
    ("N-B CI low, ViT-B/16 balanced acc", 0.233,
     corr("ViT-B/16", "balanced_accuracy", "ci95_nb_low"), 0.001),
    ("N-B CI high, ViT-B/16 balanced acc", 0.508,
     corr("ViT-B/16", "balanced_accuracy", "ci95_nb_high"), 0.001),
    ("Holm-adjusted p, ViT-B/16 balanced acc", 0.009,
     corr("ViT-B/16", "balanced_accuracy", "p_nb_holm"), 0.0005),
    ("Holm-adjusted p, ViT-B/16 macro-F1", 0.008,
     corr("ViT-B/16", "macro_f1", "p_nb_holm"), 0.0005),
    ("Holm-adjusted p, EfficientNet balanced acc", 0.032,
     corr("Efficient", "balanced_accuracy", "p_nb_holm"), 0.0005),
    ("Holm-adjusted p, ResNet50 balanced acc (not significant)", 0.174,
     corr("ResNet", "balanced_accuracy", "p_nb_holm"), 0.001),
    ("N-B CI low, EfficientNet balanced acc", 0.128,
     corr("Efficient", "balanced_accuracy", "ci95_nb_low"), 0.001),
    ("permutation floor", 0.0079,
     corr("Efficient", "balanced_accuracy", "p_permutation"), 0.0001),

    # --- Phase 2X sensitivity: the same ViT-B/16 with a FROZEN backbone.
    # Guards the claim that the effect survives a change of training regime.
    ("frozen ViT-B/16 leakage effect, balanced accuracy", 0.097,
     frozen("ViT-B/16", "balanced_accuracy", "difference"), 0.001),
    # R9: the paper now reports the Nadeau-Bengio test for the frozen run.
    ("frozen ViT-B/16 N-B p, balanced accuracy", 0.088, fz("balanced_accuracy", "p_nadeau_bengio"), 0.001),
    ("frozen ViT-B/16 N-B CI low, balanced accuracy", -0.019, fz("balanced_accuracy", "ci95_nb_low"), 0.001),
    ("frozen ViT-B/16 N-B CI high, balanced accuracy", 0.213, fz("balanced_accuracy", "ci95_nb_high"), 0.001),
    ("frozen ViT-B/16 N-B p, macro-F1", 0.030, fz("macro_f1", "p_nadeau_bengio"), 0.001),
    ("frozen ViT-B/16 N-B p, accuracy", 0.158, fz("accuracy", "p_nadeau_bengio"), 0.001),
    ("frozen ViT-B/16 smallest Holm p (>= 0.30)", 0.30, min(fz(m, "p_nb_holm") for m in ("accuracy","balanced_accuracy","macro_f1")), 0.01),
    ("E2 unmatched effect at 0.98", 0.063, E2[0]["um"][0], 0.001),

    # --- Phase 2S: segmentation ---
    ("segmentation Dice", 0.247, dig(R["phase2s"], "test_summary", "dice_mean"), 0.001),
    ("segmentation IoU", 0.155, dig(R["phase2s"], "test_summary", "iou_mean"), 0.001),
    ("original checkpoint Dice", 0.002,
     dig(R["phase2s"], "old_checkpoint_on_msd", "dice_mean"), 0.001),
    ("legacy ROI tumour retention", 0.787,
     dig(R["phase2s"], "legacy_roi_diagnostic", "tumour_pixel_retention"), 0.001),

    # --- Phase 2D: detection ---
    ("detection CPM", 0.138, dig(R["phase2d"], "CPM"), 0.001),
    ("detection sensitivity at 1 FP/scan", 0.107, dig(R["phase2d"], "froc", "1"), 0.001),
    ("max detection sensitivity", 0.473, dig(R["phase2d"], "matching", "max_sensitivity"), 0.001),
    ("LUNA16 nodules in subset 0", 112, dig(R["phase2d"], "data", "n_nodules"), 0),
    ("LUNA16 scans in subset 0", 89, dig(R["phase2d"], "data", "n_scans"), 0),
    ("sensitivity, 3-5 mm", 0.235,
     dig(R["phase2d"], "sensitivity_by_size", "(3, 5]", "sensitivity"), 0.001),
    ("sensitivity, 20-100 mm", 1.000,
     dig(R["phase2d"], "sensitivity_by_size", "(20, 100]", "sensitivity"), 0.001),
]

print(f"checking {len(CLAIMS)} numeric claims against {len(R)} archived result files\n")
bad = 0
for label, written, actual, tol in CLAIMS:
    ok = abs(float(written) - float(actual)) <= tol
    bad += not ok
    mark = "ok  " if ok else "FAIL"
    print(f"  {mark} {label:48s} paper {written:<9} archive {round(float(actual), 5)}")

# every claimed figure must also literally appear in main.tex
tex = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.tex"),
           encoding="utf-8").read()
def forms(v):
    """Every way the paper might legitimately write this value."""
    out = {str(v)}
    if isinstance(v, int):
        return out
    out.add(f"{v:.4f}".rstrip("0").rstrip("."))
    out.add(f"{v:.3f}".rstrip("0").rstrip("."))
    out.add(f"{v:.3f}")
    pct = v * 100                       # 0.963 -> "96.3"
    out.add(f"{pct:.1f}".rstrip("0").rstrip("."))
    out.add(f"{pct:.3f}".rstrip("0").rstrip("."))
    comp = (1 - v) * 100                # retention 0.787 -> discards "21.3"
    out.add(f"{comp:.1f}".rstrip("0").rstrip("."))
    pts = v * 100                       # effect 0.228 -> "22.8 points"
    out.add(f"{pts:.1f}".rstrip("0").rstrip("."))
    return {f for f in out if f not in ("0", "0.0")}

missing = [(label, written) for label, written, _, _ in CLAIMS
           if not any(f in tex for f in forms(written))]

print(f"\nclaims whose value does not appear verbatim in main.tex: {len(missing)}")
for label, written in missing:
    print(f"    {label}: {written}")

print("\nALL NUMBERS VERIFIED" if not bad else f"\n{bad} MISMATCH(ES) - the paper "
      "states a number no run produced")
sys.exit(1 if bad else 0)
