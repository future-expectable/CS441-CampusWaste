# CampusWaste: Evaluating Cross-Domain Generalization of Waste Classification Models on the UIUC Campus

**UIUC CS 441: Applied Machine Learning — Final Project**

- **GitHub Repository:** https://github.com/future-expectable/CS441-CampusWaste
- **Source Training Data (Kaggle):** https://www.kaggle.com/datasets/mostafaabla/garbage-classification
- **UIUC Test Data Card:** [`DATA_CARD.md`](https://github.com/future-expectable/CS441-CampusWaste/blob/main/DATA_CARD.md)
- **Final Report (PDF):** [`report/CampusWaste_Final_Report.pdf`](report/CampusWaste_Final_Report.pdf)
- **Demo Video (5–6 Min):** https://drive.google.com/file/d/1IzGf4gijRA_ZZekUdFaXJeihm9gTytUv/view?usp=sharing

---

## 1. Project Overview & Intended Application

**CampusWaste** is a proof-of-concept mobile waste-sorting assistant designed for **UIUC students and campus staff** who are unsure which bin to use in dormitories, dining halls, or academic buildings. A user captures a single RGB smartphone photograph of a waste item, and the ML component predicts one of three UIUC disposal categories (`Recycle`, `Compost`, or `Landfill`) to reduce recycling and compost contamination ("wishcycling").

Rather than evaluating models solely on in-domain web images, this project rigorously benchmarks cross-domain generalization on a self-collected, convenience-sampled **80-item / 240-image UIUC campus test set** labeled via **independent dual annotation** and third-party arbitration. Our findings are consistent with both **background dependence (Domain Shift)** and **source-to-target label-policy mismatch (Label/Policy Shift)**, while demonstrating that current experiments do not isolate their individual causal effects.

---

## 2. Repository Structure & Transparency Artifacts

```text
CampusWaste/
├── README.md                              # Project overview, reproduction guide, and results
├── DATA_CARD.md                           # Detailed dataset audit, policy rules, and 3-class conventions
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Ignores raw image archives and model weights
├── annotations/
│   ├── dual_annotations.csv               # Independent dual annotations for all 80 items (Jiaxuan & Jiayang)
│   ├── contingency_table.csv              # 3x3 inter-annotator contingency table
│   ├── compute_kappa.py                   # Reproduces exact agreement (63.75%) and Cohen's kappa (0.3979)
│   └── arbitration_log.csv                # Full 29-item third-party arbitration log with policy basis
├── data_splits/
│   └── kaggle_train_val_split.csv         # Train/val split manifest for all 2,955 balanced Kaggle images
├── predictions/
│   ├── test_predictions.csv               # Per-image predictions (240 rows) for Baseline, v1, and v2
│   └── bootstrap_results.json             # Paired cluster bootstrap summary (B=10,000, 80 item clusters)
├── scripts/
│   ├── prepare_kaggle_dataset.py          # Coarse-grained Kaggle-to-3-class mapping (excludes glass & battery)
│   ├── balance_dataset.py                 # Random undersampling (seed=441) to 1:1:1 balance (2,955 images)
│   ├── sort_and_package_testset.py        # Sorts 240 campus photos by arbitrated labels into Colab-ready test.zip
│   └── bootstrap_analysis.py              # Paired cluster bootstrap (item-group level, B=10,000, seed=441)
├── notebooks/
│   └── CampusWaste_Experiments.ipynb      # End-to-end training, evaluation, and visualization notebook
├── figures/
│   ├── confusion_matrices.png             # Test confusion matrices: Baseline vs. MobileNetV3 v1
│   ├── error_analysis.png                 # 6 representative real-world failure cases of MobileNetV3 v1
│   └── cm_v2_aug.png                      # Test confusion matrix: MobileNetV3 v2 (combined config variant)
└── report/
    └── CampusWaste_Final_Report.pdf       # Final CS 441 report formatted to the official FA26 template
```

---

## 3. Environment & Reproduction Steps

```bash
pip install -r requirements.txt
```

1. **Prepare & Balance Kaggle Training Data:** Download `archive.zip` from [Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) and run:
   ```bash
   python scripts/prepare_kaggle_dataset.py
   python scripts/balance_dataset.py
   ```
2. **Verify Inter-Annotator Agreement:**
   ```bash
   python annotations/compute_kappa.py
   ```
3. **Train & Evaluate Models:** Run [`notebooks/CampusWaste_Experiments.ipynb`](notebooks/CampusWaste_Experiments.ipynb) in Google Colab (T4 GPU). All models train exclusively on Kaggle data (no campus test images are used in training) and are evaluated using final-epoch weights. MobileNetV3 v2 is an exploratory follow-up combined configuration variant designed after inspecting v1's test errors.
4. **Run Paired Cluster Bootstrap (Item-Group Level, B=10,000):**
   ```bash
   python scripts/bootstrap_analysis.py
   ```

---

## 4. Core Experimental Results (240 Images / 80 Item Clusters)

| Model | Val Macro F1 (Kaggle) | Test Macro F1 (UIUC) [95% CI] | Test Accuracy | Compost F1 (Rec) | Landfill F1 (Rec) | Recycle F1 (Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Baseline (All Landfill)** | — | 0.2331 `[0.1988, 0.2626]` | **53.75%** | 0.0000 (0.00%) | 0.6992 (100.00%) | 0.0000 (0.00%) |
| **Baseline (RGB Hist + LR)** | 0.6915 | **0.4023** `[0.3162, 0.4731]` | 50.42% | 0.3265 (38.10%) | 0.6384 (75.97%) | 0.2419 (16.67%) |
| **MobileNetV3-Small v1 (No Aug)** | 0.9641 | 0.3983 `[0.2959, 0.4920]` | 49.17% | 0.2727 (28.57%) | 0.6143 (69.77%) | 0.3077 (24.44%) |
| **MobileNetV3-Small v2 (Combined Variant)** | **0.9681** | 0.3896 `[0.2802, 0.5002]` | 44.58% | 0.2500 (19.05%) | 0.4661 (42.64%) | **0.4528 (53.33%)** |

**Paired Cluster Bootstrap Differences (B=10,000, seed=441, 80 item clusters):**
- `v1 − Baseline`: `-0.0040` (`95% CI: [-0.0988, +0.0835]`) — crosses 0 (not statistically significant)
- `v2 − v1`: `-0.0086` (`95% CI: [-0.0897, +0.0750]`) — crosses 0 (not statistically significant)
- `v2 − Baseline`: `-0.0127` (`95% CI: [-0.1208, +0.1004]`) — crosses 0 (not statistically significant)
- All three learned models exceed the Majority-Class baseline with 95% CIs excluding 0 (`+0.1566` to `+0.1692`), underscoring why Macro F1 is essential over raw accuracy.

---

## 5. Team Contributions & Acknowledgments

- **Cece Guo (`ceceguo2`):** Dataset preprocessing and balancing pipeline, Baseline & MobileNetV3 (v1/v2) training and evaluation, paired cluster bootstrap and error analysis, final report writing, and GitHub repository organization.
- **Jiayang Liu (`jl299`) & Jiaxuan Li (`li271`):** Real-world campus waste photography (80 items / 240 images), independent dual annotation, presentation slides, and 5–6 minute demo video recording.
- **Tools & AI Usage:** Built with PyTorch, torchvision, scikit-learn, and Google Colab; AI assistance was used for code refactoring, English editing, and document formatting, with all data, metrics, and analyses verified by the team.

---

## 6. References

1. UIUC Facilities & Services (F&S) — Waste Management & Recycling: https://fs.illinois.edu/waste-management-recycling/
2. UIUC iSEE — Compost Collection Program: https://isee.illinois.edu/campus-sustainability/get-involved/compost-collection-program/
3. Howard et al. (2019). *Searching for MobileNetV3*. IEEE/CVF ICCV.
4. Mohamed, M. (2020). *Garbage Classification (12 Classes)*. Kaggle: https://www.kaggle.com/datasets/mostafaabla/garbage-classification
