# CampusWaste: Evaluating Cross-Domain Generalization of Waste Classification Models on the UIUC Campus

**UIUC CS 441: Applied Machine Learning — Final Project**

- **Final Report (PDF):** [`report/CampusWaste_Final_Report.pdf`](report/CampusWaste_Final_Report.pdf)
- **Demo Video (5–6 Min):** `[5-6 Min Demo Video Link]`

---

## 1. Project Overview

Open-source waste classification models routinely achieve >95% validation accuracy on curated web datasets (such as Kaggle's Garbage Classification benchmark), yet their real-world reliability on university campuses remains largely unverified.

**CampusWaste** investigates whether models trained on standard web datasets generalize to real-world waste streams at the **University of Illinois Urbana-Champaign (UIUC)**. To evaluate real-world deployment rigorously, we constructed a **240-image, 80-item real-world UIUC campus test set** labeled via **double-blind annotation** and **third-party arbitration** strictly aligned with official UIUC waste policies:
- **UIUC Facilities & Services (F&S) Recycling Guidelines:** Accepts only clean, dry paper, cardboard, #1 & #2 plastic *bottles*, and aluminum cans. Explicitly rejects non-bottle plastics (cups, tubs, pouches), steel/tin cans, Tetra Paks, and glass.
- **UIUC iSEE Compost Collection Program:** Accepts food scraps, food-soiled 100% pure paper products, and BPI-certified compostable ware. Explicitly rejects plastics, Styrofoam, wrappers, Tetra Paks, thermal receipts, and facial tissues (Kleenex).

Our controlled experiments expose two fundamental deployment failure modes:
1. **Domain Shift (Background Shortcut Learning):** Fine-tuned MobileNetV3-Small v1 achieves **0.9641** Macro F1 on the Kaggle validation split but collapses to **0.3983** on real UIUC campus photos—slightly *worse* than a 48-dim RGB color-histogram Logistic Regression baseline (**0.4023**).
2. **Label / Policy Shift:** Adding strong data augmentation and freezing early layers (MobileNetV3-Small v2) successfully breaks background shortcuts—**more than doubling `Recycle` recall from 24.44% to 53.33%**—but exposes a deeper conflict: Kaggle labels all plastic cups, tin cans, and cartons as `Recycle`, whereas UIUC F&S classifies them as `Landfill`.

---

## 2. Repository Structure

```text
CampusWaste/
├── README.md                              # Project documentation and reproduction guide
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Excludes large raw data, archives, and checkpoints
├── scripts/
│   ├── prepare_kaggle_dataset.py          # Maps Kaggle classes to UIUC 3-class taxonomy (excludes glass & battery)
│   ├── balance_dataset.py                 # Random undersampling (seed=441) to 1:1:1 class balance (2,955 images)
│   └── sort_and_package_testset.py        # Sorts 240 real campus photos by arbitrated labels into Colab-ready test.zip
├── notebooks/
│   └── CampusWaste_Experiments.ipynb      # End-to-end training, evaluation, ablation study, and figure generation
├── figures/
│   ├── confusion_matrices.png             # Test-set confusion matrices: Baseline vs. MobileNetV3 v1
│   ├── error_analysis.png                 # 6 representative real-world failure cases of MobileNetV3 v1
│   └── cm_v2_aug.png                      # Test-set confusion matrix: MobileNetV3 v2 (Augmentation + Partial Freeze)
└── report/
    └── CampusWaste_Final_Report.pdf       # Final CS 441 academic/engineering project report
```

---

## 3. Environment & Dependencies

- **Python:** 3.10+
- **Hardware:** Google Colab T4 GPU (recommended for MobileNetV3 training; ~1–2 minutes per run)

Install dependencies locally:
```bash
pip install -r requirements.txt
```

---

## 4. Dataset Description

### 4.1 Training & Validation Set (Kaggle Web Images)
- **Source:** Kaggle Garbage Classification dataset (12 raw classes).
- **Label Mapping:** `cardboard`, `paper`, `metal`, `plastic` → `Recycle`; `biological` → `Compost`; `trash`, `clothes`, `shoes` → `Landfill`; `battery`, `brown-glass`, `green-glass`, `white-glass` → *excluded* under UIUC policy.
- **Balancing:** Random undersampling (`seed=441`) yields a balanced **2,955-image** dataset (**985 images per class**), split 80% train / 20% validation.
- **Known Dataset Biases:** >90% of Kaggle `Landfill` images depict clothes and shoes, while `Recycle` images predominantly feature clean, studio-style white backgrounds.

### 4.2 Real-World UIUC Campus Test Set (Double-Blind Protocol)
- **Collection:** 80 distinct campus waste items photographed from 3 angles/settings each (**240 images total**).
- **Double-Blind Annotation:** Two annotators independently labeled all 80 items (`R`, `C`, or `L`), achieving **51/80 (63.75%)** initial agreement (**Cohen's Kappa = 0.3979**)—demonstrating that even human students struggle with local UIUC waste rules.
- **Third-Party Arbitration:** The 29 disputed items were arbitrated strictly against UIUC F&S and iSEE guidelines (**27 → `L`**, **2 → `C`**, **0 → `R`**).
- **Final Natural Distribution:**
  - `Landfill`: 43 groups / **129 images** (53.75%)
  - `Recycle`: 30 groups / **90 images** (37.50%)
  - `Compost`: 7 groups / **21 images** (8.75%)

Because the real-world test set is naturally imbalanced, **Macro F1** is used as the primary evaluation metric alongside Accuracy and per-class Precision/Recall/F1.

---

## 5. Reproduction Steps

1. **Prepare & Balance Kaggle Training Data:**
   Place Kaggle's `archive.zip` in the repository root and run:
   ```bash
   python scripts/prepare_kaggle_dataset.py
   python scripts/balance_dataset.py
   ```
   Compress the resulting `train/` directory into `train.zip`.

2. **Sort & Package UIUC Real-World Test Data:**
   ```bash
   python scripts/sort_and_package_testset.py \
       --zip <path_to_raw_campus_photos.zip> \
       --xlsx <path_to_arbitrated_labels.xlsx> \
       --out-dir ./test \
       --out-zip ./test.zip
   ```
   *(All zip entries are written using POSIX forward slashes `/` for seamless Google Colab extraction.)*

3. **Run Training, Evaluation & Ablation Study:**
   Upload `train.zip` and `test.zip` to Google Drive (`/content/drive/MyDrive/`) and execute [`notebooks/CampusWaste_Experiments.ipynb`](notebooks/CampusWaste_Experiments.ipynb) in Google Colab.

---

## 6. Experimental Results

| Model | Val Macro F1 (Kaggle) | Test Macro F1 (UIUC) | Test Accuracy | Compost F1 (Rec) | Landfill F1 (Rec) | Recycle F1 (Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (RGB Hist + LR)** | 0.6915 | **0.4023** | **50.42%** | 0.3265 (38.10%) | 0.6384 (75.97%) | 0.2419 (16.67%) |
| **MobileNetV3-Small v1 (No Aug)** | 0.9641 | 0.3983 | 49.17% | 0.2727 (28.57%) | 0.6143 (69.77%) | 0.3077 (24.44%) |
| **MobileNetV3-Small v2 (Aug + Freeze)** | **0.9681** | 0.3896 | 44.58% | 0.2500 (19.05%) | 0.4661 (42.64%) | **0.4528 (53.33%)** |

### Key Takeaways
- **v1 Failure (Domain Shift):** Misclassified **63/90 (70.0%)** true `Recycle` items as `Landfill` whenever clean bottles or cardboard appeared on dark wood desks, carpets, or sofas instead of white studio backgrounds.
- **v2 Ablation (Policy/Label Shift):** Augmentation + freezing `features[:8]` broke background shortcuts and lifted `Recycle` recall from **24.44% → 53.33%**, but predicted **69/129** true `Landfill` items as `Recycle` because Kaggle's generic material labels conflict with UIUC's strict local exclusions.

---

## 7. Team Contributions

- **Member Cece Guo:** Dataset preprocessing pipeline, Baseline & MobileNetV3 (v1/v2) training and evaluation, qualitative error analysis, final report writing, and GitHub repository organization.
- **Member Jiayang Liu & Member Jiaxuan Li:** Real-world campus waste photography (80 groups / 240 images), independent double-blind annotation, presentation slides, and 5–6 minute demo video recording.

---

## 8. References

1. UIUC Facilities & Services (F&S) — Waste Management & Recycling Guidelines: https://fs.illinois.edu/waste-management-recycling/
2. UIUC Institute for Sustainability, Energy, and Environment (iSEE) — Compost Collection Program: https://isee.illinois.edu/campus-sustainability/get-involved/compost-collection-program/
3. Howard, A., Sandler, M., Chu, G., et al. (2019). *Searching for MobileNetV3*. IEEE/CVF International Conference on Computer Vision (ICCV).
