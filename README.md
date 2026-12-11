# Segmentation of Pediatric Brain Lesions Associated with Focal Cortical Dysplasia (CHOC)

UC Irvine Master of Data Science Capstone, Group 3, in collaboration with the Children's Hospital of Orange County (CHOC).
Under the direction of Ricardo Aguilar and Louis Ehwerhemuepha.

**Team:** Akshaya Bharadhwaj, Tao Chen, Keegan Manion, Shri Prasanna, Rong Qiu, Sophia Thompson

This repository contains the code for a 3D deep-learning pipeline that segments focal cortical dysplasia (FCD) type II lesions on FLAIR MRI using [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet). It covers the baseline, two targeted improvements (a longer, lower-oversampling training run and HD-BET skull stripping), 5-fold cross-validation, and a Swin UNETR comparison model.

> **Research use only.** This is a student research project. It is not a medical device and must not be used for clinical decisions.

---

## Contents

- [Data](#data)
- [What was run](#what-was-run)
- [Results summary](#results-summary)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Reproducing the splits](#reproducing-the-splits)
- [Evaluation](#evaluation)
- [Known limitations](#known-limitations)
- [References](#references)

---

## Data

We use the open-access presurgical MRI dataset on OpenNeuro, [ds004199](https://openneuro.org/datasets/ds004199) (Schuch et al., 2023): 85 patients with FCD type II and 85 healthy controls, with T1-weighted and FLAIR scans and expert-drawn lesion masks (ROIs) for the patients.

**The data is not included in this repo.** The notebook downloads the FLAIR scans and masks directly from OpenNeuro (no account needed):

```bash
aws s3 sync --no-sign-request s3://openneuro.org/ds004199/ ./ds004199/ \
  --exclude "*" --include "participants.tsv" --include "dataset_description.json" --include "*FLAIR*"
```

**Filtering.** Seven FCD patients have 2D FLAIR acquisitions and are excluded, leaving **163 participants (78 FCD, 85 healthy controls)**. Only 3D FLAIR is used as model input. Healthy controls get an all-zero lesion mask.

## What was run

All nnU-Net experiments use the `3d_fullres` configuration with a single FLAIR input channel, binary labels (0 = background, 1 = lesion) and nnU-Net's default Dice + cross-entropy loss. Seed is 42 throughout.

| Experiment | nnU-Net dataset ID | Trainer | What changes |
|---|---|---|---|
| Baseline | 501 | `nnUNetTrainer_250epochs` | nnU-Net defaults (250 epochs, 33% foreground oversampling) |
| Fine-tuned | 501 | `nnUNetTrainer_FCD_300ep_fg20` | 300 epochs, 20% foreground oversampling |
| Skull-stripped | 503 | `nnUNetTrainer_250epochs` | HD-BET brain extraction (mask dilated by 3 voxels), otherwise same as baseline |
| 5-fold CV | 501 | `nnUNetTrainer_FCD_CV300_fg20` | Fine-tuned settings on 5 stratified folds of the 138 development subjects |
| Swin UNETR | n/a (MONAI) | n/a | 20 epochs, 96³ patches, learning rate 1e-4, same split as nnU-Net |

The two improvements were tested separately against the baseline. They were **not combined** into one model. Only the fine-tuned configuration was carried into cross-validation.

## Results summary

All numbers are on FLAIR only. Test set = 12 FCD patients + 13 healthy controls (never used for training).

**Held-out test set (default settings: probability threshold 0.5, no cluster filtering)**

| | Baseline | Fine-tuned | Skull-stripped |
|---|---|---|---|
| Macro Dice (FCD) | 0.26 | 0.35 | 0.23 |
| Lesions detected | 5/12 | 7/12 | 5/12 |
| Healthy-control specificity | 77% | 77% | 92% |
| False-positive clusters / patient | 0.28 | 0.24 | 0.12 |

**5-fold cross-validation (fine-tuned configuration, 138 subjects: 66 FCD, 72 healthy controls)**

| Metric | Result |
|---|---|
| Lesions detected (patient level) | 41/66 (62%) |
| Macro Dice (mean over folds) | 0.32 |
| Micro Dice (mean over folds) | 0.37 |
| Healthy-control specificity | 33/72 (46%) |

**Candidate-model comparison (same test set, default settings, no tuning)**

| Model | Mean Dice | Lesions detected | Control specificity |
|---|---|---|---|
| 3D SegResNet | 0.117 | 4/12 | 0% |
| Swin UNETR | 0.049 | 3/12 | 15.4% |
| nnU-Net (3D full-res) | 0.260 | 5/12 | 77% |

With about 13 FCD patients per fold and 12 in the test set, these estimates are noisy. 

## Repository layout

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── nnUNet_SWIN_UNetR_FCD_Exploration.ipynb   # data prep, nnU-Net runs, CV, Swin UNETR
│   └── preliminary_models/                        # 3D U-Net, 3D SegResNet, etc. (TODO: add)
├── splits/
│   ├── splits.csv                                 # subject -> train / val / test
│   └── cv5_fold_assignments.csv                   # subject -> CV fold (0-4)
├── results/                                       # small CSVs and figures only
└── docs/                                          # report and poster (optional)
```

The notebook is organized into these sections, in order:

1. Install libraries and download data
2. Config
3. Find 3D FLAIR images and masks
4. Participant split (train / val / test)
5. Convert to nnU-Net format
6. nnU-Net planning and preprocessing
7. Train baseline, predict, evaluate
8. Fine-tuning experiments (PPV-focused evaluation, 300-epoch / 20% oversampling run, HD-BET skull stripping)
9. Final evaluation report for all runs
10. 5-fold cross-validation
11. Swin UNETR

## Setup

**Hardware.** A CUDA GPU is required for training. The notebook was developed in Google Colab. Per the notebook's comments, the 300-epoch run took about 2.5 hours (about 30 s/epoch) and the skull-stripped run about 2 hours. Cross-validation trains five models, so budget roughly five times a single run.

**Software.** Python 3.10+ with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## How to run

### Option A: Google Colab (recommended)

1. Open `notebooks/nnUNet_SWIN_UNetR_FCD_Exploration.ipynb` in Colab (Runtime > Change runtime type > GPU).
2. Mount Google Drive when prompted. Training outputs are backed up there so you can resume after a disconnect.
3. Run the cells top to bottom. The first cell installs the libraries and downloads the data.
4. Training cells resume automatically if a checkpoint exists (`--c`).

### Option B: Local machine

1. Install the requirements and download the data with the `aws s3 sync` command above.
2. In the notebook's **Config** cell, change `DATA_ROOT` and `WORK` to local paths. The notebook also sets the three environment variables nnU-Net needs:
   ```python
   os.environ["nnUNet_raw"]          = str(WORK / "nnUNet_raw")
   os.environ["nnUNet_preprocessed"] = str(WORK / "nnUNet_preprocessed")
   os.environ["nnUNet_results"]      = str(WORK / "nnUNet_results")
   ```
3. Remove or change the cells that mount Google Drive (`from google.colab import drive`), and update the `MyDrive/...` backup and CV paths.

### Notes on running

- **Run order matters.** Later sections reuse variables from earlier ones (`df`, `splits`, `DATASET_DIR`). The Swin UNETR section reuses the nnU-Net dataset folder, so run the data-conversion cells first.
- **Custom trainers.** nnU-Net finds trainers by scanning its own package folder, so the notebook writes `nnUNetTrainer_FCD.py` and `nnUNetTrainer_FCD_CV.py` into the installed `nnunetv2` package. If you restart the runtime after reinstalling nnU-Net, rerun those cells.
- **Cross-validation overwrites `splits_final.json`.** The CV section replaces the one-fold split with five folds and keeps the original as `splits_final_original_trainval.json`. To rerun the single-split experiments afterward, restore that backup.
- **Smoke test.** The CV section defines `nnUNetTrainer_FCD_CVSmoke` (2 epochs) so you can check the pipeline end to end before committing to a full run.

## Reproducing the splits

- **Test split.** A stratified random split by group (FCD vs healthy control) with `train_test_split(..., random_state=42)` holds out 25 participants (12 FCD, 13 healthy controls). The remaining 138 (66 FCD, 72 healthy controls) form the development set. Splitting is by participant, so no individual appears in more than one partition.
- **Cross-validation folds.** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 138 development subjects. Folds contain 28, 28, 28, 27 and 27 participants, with 14, 13, 13, 13 and 13 FCD patients.

Scikit-learn's behavior can differ between versions, so use the committed `splits/splits.csv` and `splits/cv5_fold_assignments.csv` as the source of truth rather than regenerating the splits.

## Evaluation

All metrics are computed on predictions mapped back to the original scan space.

| Metric | Definition |
|---|---|
| Dice (macro) | Overlap between predicted and expert lesion, computed per FCD patient and averaged |
| Dice (micro) | Overlap computed after pooling voxels across all FCD patients |
| Voxel sensitivity / PPV | Share of the true lesion that is found / share of the prediction that is truly lesion |
| Lesion detected | An FCD patient counts as detected if any predicted cluster overlaps the expert ROI (26-connectivity) |
| Healthy-control specificity | Share of healthy controls with no predicted lesion at all |
| FP clusters / patient | Mean number of predicted clusters that do not touch the ROI |

The evaluation cells also scan post-processing settings (probability threshold, minimum cluster size, keep only the most confident cluster) and report both the default setting and a setting chosen on validation data. Pick settings on validation only, then read the test set once.

## Known limitations

- The dataset has adult participants only (age is given as ranges, not exact values), includes only FCD type II, and comes from a single hospital.
- Lesion masks are hand-drawn, so voxel-level labels are imperfect.
- The model uses FLAIR only; T1 was not used.
- There is no external validation on other scanners or sites.
- Evaluation sets are small (12 FCD patients in the test set, about 13 per CV fold), so differences of a patient or two are within noise.

## References

- Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18, 203-211. https://doi.org/10.1038/s41592-020-01008-z
- Isensee, F., Schell, M., Pflueger, I., et al. (2019). Automated brain extraction of multisequence MRI using artificial neural networks. *Human Brain Mapping*, 40(17), 4952-4964. https://doi.org/10.1002/hbm.24750
- Schuch, F., Walger, L., Schmitz, M., et al. (2023). An open presurgery MRI dataset of people with epilepsy and focal cortical dysplasia type II. *Scientific Data*, 10, 475. https://doi.org/10.1038/s41597-023-02386-7
- MONAI Consortium. MONAI: Medical Open Network for AI. https://monai.io

