# iqothnccd-leakage-audit

Code, frozen splits and archived results for the preprint **"Near-Duplicate
Leakage in the IQ-OTH/NCCD Lung CT Benchmark: A Fixed-Test Audit"** (version 3,
Zenodo concept DOI [10.5281/zenodo.22932024](https://doi.org/10.5281/zenodo.22932024),
which always resolves to the latest version).

The paper is the authoritative statement of every result, its interval and its
scope. In brief, as stated in its abstract:

- Under the image-level split, **41% of training images have a near-duplicate
  in the test set** (thumbnail cosine >= 0.98).
- Deleting these near-duplicates from training only, with the test folds held
  fixed, costs more balanced accuracy, in point estimate, than the average
  equally sized random deletion in every fold of three conditions
  (EfficientNet-B0 at two thresholds, ResNet50 at one). For EfficientNet-B0 the
  cost at 0.98 (0.081) is established by a corrected parametric test and
  survives a class-matched control, but its typicality control is
  inconclusive. For ResNet50, deleting the test fold's near-duplicates costs
  0.067 more than deleting a never-scored held-out set's, but its own deletion
  cost is not established (p = 0.12 before or after Holm correction).
- **No architecture passes both the Holm-corrected deletion test and the
  typicality control at 0.98**, the only threshold at which the control was
  run, so the results are consistent with leakage, not proof of it.
- On MSD Task06_Lung, where identity is known, the count-matched threshold
  gave 65 groups for 63 cases, but pairwise precision was 0.022. A matching
  group count is not evidence that patients were recovered.

## What is here

| path | contents |
|---|---|
| `FYP_*.ipynb` | One notebook per experiment phase (tables below) |
| `split_seed42.csv` | Frozen partition the IQ-OTH/NCCD notebooks read |
| `results_archive/` | Archived result files written by the notebooks (`phase*.json`, per-run `*_rows.csv`), plus corrected statistics (`*_corrected_stats.json`) |
| `colab_e2/dl/` | Class-matched control (Phase 2NC): per-run rows and summary |
| `phase2pe_merged/` | Typicality control (Phase 2PE): both shards merged, with the analysis output |
| `merge_phase2pe.py` | Merges the two Phase 2PE shards and runs the notebook's own analysis |
| `paper/` | Scripts that recompute the paper's statistics from the archived files, the figure scripts and figures, and the paper's LaTeX text |

## Checking the numbers

Every number in the paper, apart from figures quoted from cited sources, is
computed from the files above. To check them:

```
cd paper
python verify_numbers.py                 # compares every claimed figure with the archive; prints ALL NUMBERS VERIFIED
python recompute_stats.py                # protocol comparison statistics (Section 7, Appendix D)
python dedup_stats.py                    # deletion-test statistics
cd analysis_round17 && python protocol_tests_df4.py          # protocol tests with k-1 = 4 degrees of freedom
cd ../analysis_round22 && python classmatched_first_session.py  # class-matched control, first session only
```

`analysis_round8/recompute_typicality_density.py` recomputes the typicality
density check; it needs the dataset images, so its output is stored beside it.
Each `analysis_round*` folder holds its script's saved output for comparison.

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

### Version 3, December 2026

Added for version 3. As the paper states, the class-matched and typicality
controls were not committed here before they were run; they are published now
so every result can be traced. 2E and 2F are CPU measurements with no training.

| notebook / file | what it does |
|---|---|
| `FYP_Phase2E_NearDuplicateAudit.ipynb` | CPU only. Share of training images with a near-duplicate in the test fold, example near-duplicate pairs, and a second similarity measure (`results_archive/phase2e.json`) |
| `FYP_Phase2F_FileOrderCheck.ipynb` | CPU only. Rebuilds the file-order blocks of a public repository and measures their near-duplicate contact (`phase2f.json`) |
| `FYP_Phase2NC_colab_full.ipynb` | Class-matched random control for the deletion test, run on Colab (`colab_e2/dl/`) |
| `FYP_Phase2PE_shardA.ipynb`, `FYP_Phase2PE_colab_shardB.ipynb` | Typicality control in two shards (Kaggle, Colab), merged with `merge_phase2pe.py` (`phase2pe_merged/`) |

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
