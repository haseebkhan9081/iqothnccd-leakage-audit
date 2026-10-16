# iqothnccd-leakage-audit

Code and frozen artefacts for a study of **near-duplicate leakage in the
IQ-OTH/NCCD lung cancer benchmark**, and of a segmentation-then-classification
pipeline built on it.

Headline findings, each reproduced by a notebook below:

- Under the image-level partition conventional on this benchmark, **41% of the
  training set is a near-duplicate (cosine ≥ 0.98) of some test image**.
- Deleting those images from training alone, with the test folds held
  byte-identical, costs more balanced accuracy than an equally sized random
  deletion (20 draws per fold) in every fold of three conditions: **0.081 for
  EfficientNet-B0 at 0.98 (95% CI 0.053 to 0.109)** and **0.149 at 0.94 (0.042
  to 0.256)**, both established after correction for fold dependence and
  multiple testing, and 0.054 for ResNet50 at 0.98, not established. All runs
  in one execution session (a first attempt, resumed across sessions, is
  described in the paper).
- For ResNet50 at 0.98, deleting near-duplicates of an *unscored* held-out set
  drawn like the test fold has no detectable cost (-0.009, 95% CI -0.033 to
  0.016), even though those images are slightly more typical, which leaves a
  cost specific to the scored set of **0.067 (95% CI 0.034 to 0.100)** over 40
  reference sets per fold. This control was run on a condition whose
  deduplication cost is not itself established. The paper describes its
  overall result as *consistent with* near-duplicate leakage.
- The 24 to 37 point gap between image-level and grouped evaluation is an
  observed difference between two evaluation settings, which also differ in
  class composition, not the size of the leakage effect.
- **A recovered group count matching a documented case count is almost no
  evidence that patients were recovered**: scored against real identity on MSD
  Task06_Lung, the procedure returns 65 groups against 63 true cases at 0.022
  pairwise precision.

## Notebooks

Each is self-contained and runs on a free Kaggle or Colab T4.

| notebook | what it does |
|---|---|
| `FYP_Phase0_Baseline.ipynb` | Stage-by-stage evaluation of the deployed pipeline; similarity grouping; near-duplicate counts |
| `FYP_Phase2C_Classification.ipynb` | Classification ablation under the grouped split |
| `FYP_Phase2S_Segmentation.ipynb` | U-Net retrained on MSD Task06_Lung; per-volume 3D Dice |
| `FYP_Phase2D_Detection.ipynb` | Transfer to LUNA16 subset 0; FROC and CPM |
| `FYP_Phase2X_CrossValidation.ipynb` | Five architectures × two partition protocols × five folds |
| `FYP_Phase2G_GroupingValidation.ipynb` | Scores the grouping against **known** patient identity on MSD |
| `FYP_Phase2R_RandomGroupControl.ipynb` | Random size-matched blocks: is the effect the blocking? |
| `FYP_Phase2N_DedupArm.ipynb` | Deletes near-duplicates from training only, test folds fixed |
| `FYP_Phase2T_DedupSweep.ipynb` | The same, swept across similarity thresholds |
| `FYP_Phase2P_TypicalityControl.ipynb` | Reference-set control: leakage, or just typical images? |

### Revision, October 2026

Added in response to an expert review. The two training experiments, 2N v2 and
2P v2, state their analysis rules in the notebook and were committed here, with
those rules, before they were run (commit `3f5db75`). The single-session 2N v2
rerun that the paper reports was pre-registered in commit `d0e2fe1`. 2K is a CPU-only
measurement with no training, and was run before that commit. 2P-T, also
CPU-only, was added after the runs at a reviewer audit's request, to measure
how typical the two removed sets are.

| notebook | what it does |
|---|---|
| `FYP_Phase2K_FoldComposition.ipynb` | CPU only. Class composition of every fold construction; feasibility of a density-matched control |
| `FYP_Phase2NR_DedupRepeated.ipynb` | Phase 2N with 20 random deletions and 5 dedup seeds per fold, so the size control is a distribution |
| `FYP_Phase2PR_TypicalityPowered.ipynb` | Phase 2P redesigned (R held out in every condition) and powered: 40 reference sets per fold |
| `FYP_Phase2PT_TypicalityCheck.ipynb` | CPU only. Re-creates the exact 2P v2 draws and measures how typical the images each arm removes are |

`split_seed42.csv` is the frozen partition the IQ-OTH/NCCD notebooks read for
class labels and group membership. Note that Phase 2X draws its own five-fold
partitions from it rather than using its stored splits, and Phase 2G runs on MSD
and does not read it at all. Columns:
`file`, `label`, `y`, `group`, `split`, `split_grouped`.

## Releases

- **`weights-v1`**: original final-year-project weights (U-Net + ViT classifier)
- **`msd-unet-v2`**: U-Net retrained on MSD Task06_Lung

## A note on the name

This repository was previously called `LViT_Vision_Transformer`. That name was
inherited from the original project, which referred to its patch classifier as
"LViT" after a language-conditioned segmentation model of the same name. The
classifier here contains no language modality and no text-guided attention; it
is a conventional Vision Transformer patch classifier. The repository was
renamed so that neither system is misrepresented.

## Reproducing

Notebooks fetch the dataset from Kaggle (`hamdallak/the-iqothnccd-lung-cancer-dataset`)
and read `split_seed42.csv` from this repository, so results are comparable
across runs. Expect GPU non-determinism of a few points on individual folds;
the effects reported in the paper are stated with intervals for that reason.
