# CampusWaste Data Card

This document describes both the open-source training corpus and the self-collected University of Illinois Urbana-Champaign (UIUC) real-world campus test set used in **CampusWaste** (CS 441: Applied Machine Learning).

---

## 1. Source Training & Validation Dataset (Kaggle Web Images)

- **Dataset Name:** Garbage Classification (12 Classes)
- **Public URL:** https://www.kaggle.com/datasets/mostafaabla/garbage-classification
- **Role in Project:** Used **exclusively** for model training and in-domain validation. Zero self-collected campus images were used for training.
- **Coarse-Grained Source Label Mapping:** Raw Kaggle categories were mapped into our 3-class taxonomy (`Recycle`, `Compost`, `Landfill`) as a *coarse-grained source-domain mapping* (`cardboard`, `paper`, `metal`, `plastic` -> `Recycle`; `biological` -> `Compost`; `trash`, `clothes`, `shoes` -> `Landfill`). Four raw classes (`battery`, `brown-glass`, `green-glass`, `white-glass`; 2,956 images total) were excluded because they are outside standard UIUC 3-bin campus streams. Because Kaggle's `plastic` and `metal` folders group together items accepted and rejected by UIUC F&S (e.g., non-bottle plastics and tin/steel cans), this source mapping does **not** perfectly match target UIUC campus recycling policy.
- **Class Balancing & Exact Subclass Audit:** Deterministic random undersampling (`seed = 441`) reduced each merged class to the smallest class count (`985` images), yielding **2,955 balanced images** (80% train / 20% val; exact split manifest in [`data_splits/kaggle_train_val_split.csv`](data_splits/kaggle_train_val_split.csv)):

| Merged Class | Raw Kaggle Pool | Balanced `train/` Count | Exact Subclass Breakdown in Balanced `train/` |
| :--- | :---: | :---: | :--- |
| **Compost** | 985 | 985 (33.33%) | `biological`: 985 (100.00%) |
| **Landfill** | 7,999 | 985 (33.33%) | `clothes`: 664 (**67.41%**), `shoes`: 219 (**22.23%**), `trash`: 102 (**10.36%**) — `clothes + shoes` = **883/985 (89.64%)** (raw pool: 7,302/7,999 = **91.29%**) |
| **Recycle** | 3,575 | 985 (33.33%) | `paper`: 313 (31.78%), `cardboard`: 248 (25.18%), `plastic`: 214 (21.73%), `metal`: 210 (21.32%) |
| **Excluded** | 2,956 | 0 | `battery`: 945, `white-glass`: 775, `green-glass`: 629, `brown-glass`: 607 |

---

## 2. Target Evaluation Dataset (UIUC Real-World Campus Test Set)

- **Data Availability:** Raw smartphone photographs (240 images) are retained privately by the authors; complete dataset metadata, class counts, independent dual annotations, arbitration rationale, and per-image model predictions are openly published in `annotations/` and `predictions/`.
- **Collection Protocol:** 80 distinct everyday campus waste items photographed by team members in UIUC residential, dining, and study environments. Each item was captured from 3 different angles, lighting conditions, and partial-occlusion settings, yielding **240 images** (80 independent item groups, **not** 240 independent samples).
- **Sampling Property:** The class mix reflects a **convenience-sampled distribution** rather than a statistically representative audit of the entire UIUC campus waste stream:
  - `Landfill`: 43 item groups / **129 images** (53.75%)
  - `Recycle`: 30 item groups / **90 images** (37.50%)
  - `Compost`: 7 item groups / **21 images** (8.75%)

---

## 3. Independent Dual Annotation, Policy Alignment & Arbitration

- **Independent Dual Annotation:** Two annotators (`Jiaxuan Li` and `Jiayang Liu`) independently assigned `R`, `C`, or `L` to all 80 item groups without seeing each other's labels or any model predictions.
- **Inter-Annotator Reliability:** Initial exact agreement was **51/80 (63.75%)**, with expected chance agreement $p_e = 0.3980$ and **Cohen's $\kappa = 0.3979$** (reproducible via [`annotations/compute_kappa.py`](annotations/compute_kappa.py); full records in [`annotations/dual_annotations.csv`](annotations/dual_annotations.csv) and [`annotations/contingency_table.csv`](annotations/contingency_table.csv)).
- **Distinguishing Official UIUC Policy vs. 3-Class Project Conventions:**
  - *Official UIUC Guidelines:* UIUC Facilities & Services (F&S) campus recycling bins accept clean, dry paper, cardboard, #1 & #2 plastic *bottles*, and aluminum cans, and exclude non-bottle plastics, steel/tin cans, Tetra Paks, glass, and soiled paper. UIUC iSEE campus compost bins accept food scraps, food-soiled 100% pure paper, untreated wood, and BPI-certified compostable ware, and exclude plastics, Styrofoam, wrappers, Tetra Paks, thermal receipts, and facial tissues (Kleenex).
  - *Project 3-Class Mapping Convention:* Because our prototype outputs a single 3-bin decision (`Recycle` / `Compost` / `Landfill`), items not accepted in standard campus recycling or compost bins—including non-bottle plastics, steel/tin cans, composite packaging, textiles, unseparated mixed waste, and special-handling items such as batteries, glass, or small appliances that in practice may have dedicated drop-off channels—are mapped to `Landfill` for 3-class evaluation.
- **Third-Party Arbitration & Label Integrity:** All 29 disputed items were arbitrated uniformly against the fixed policy and 3-class mapping rules (**27 -> `L`**, **2 -> `C`**, **0 -> `R`**; full item-level rationale in [`annotations/arbitration_log.csv`](annotations/arbitration_log.csv)). Any label verification follows fixed written rules globally and is version-controlled; labels are never cherry-picked or modified based on model errors.
