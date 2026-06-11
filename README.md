<div align="center">

# Diabetic Retinopathy Detection

**A Multi-Phase Deep Learning Pipeline for Automated DR Grading**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Overview

This repository presents a **three-phase research pipeline** for automated diabetic retinopathy (DR) severity grading. The system fuses a multi-backbone vision ensemble with lesion-level clinical features extracted from a U-Net++ segmentation model, culminating in an XGBoost meta-learner that achieves a **Quadratic Weighted Kappa (QWK) of 0.9221** on 115,241 fundus images across three public datasets.

The pipeline is designed for **reproducibility** and **clinical interpretability**, with SHAP-based explanations for every prediction.

---

## Authors

**Alok Kumar** · **Sabnur Samiha** · **Samriddhi Bagchi** · **Aashish Kumar** 

*Supervised by* **Dr. Subhalaxmi Chakraborty**

Dept. of Computer Science and Technology, University of Engineering and Management, Kolkata, India

`alok.kumar2023@iem.edu.in, sabnur.samiha2023@iem.edu.in, samriddhi.bagchi2023@iem.edu.in, aashish.kumar2023@iem.edu.in, ` · `subhalaxmi.chakraborty@uem.edu.in`

---

## Pipeline Architecture

```
Phase 1 ─ Vision Ensemble (5-Fold CV)
│
├── ConvNeXt-Base
├── Swin Transformer-Base
└── EfficientNet-B3
        │
        ▼
   OOF Probability Vectors (N × 5)
        │                              Phase 2 ─ Lesion Segmentation
        │                              │
        │                              ├── U-Net++ (EfficientNet-B3 encoder)
        │                              │   └── 4-channel output:
        │                              │       MA · HE · EX · SE
        │                              │
        │                              ▼
        │                     Clinical Feature Extraction
        │                     (area, count, ratios per lesion)
        │                              │
        ▼                              ▼
┌──────────────────────────────────────────────┐
│     Phase 3 ─ XGBoost Fusion Meta-Learner    │
│     80 features · 5-Fold Stratified CV       │
└──────────────────────────────────────────────┘
                    │
                    ▼
          DR Grade (0–4) + SHAP Explanation
```

---

## Results

### Fusion Model — OOF Performance (5-Fold Stratified CV)

| DR Grade | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| No DR (0) | 0.891 | 0.971 | 0.930 | 55,162 |
| Mild (1) | 0.902 | 0.778 | 0.835 | 18,470 |
| Moderate (2) | 0.868 | 0.783 | 0.823 | 24,198 |
| Severe (3) | 0.953 | 0.955 | 0.954 | 7,936 |
| Proliferative (4) | 0.944 | 0.937 | 0.941 | 9,475 |
| **Overall** | **—** | **—** | **Accuracy: 0.897** | **115,241** |

| Metric | Value |
|---|---|
| Quadratic Weighted Kappa (QWK) | **0.9221 ± 0.0027** |
| Overall Accuracy | **89.69%** |
| Macro F1-Score | **0.8966** |

### U-Net++ Segmentation — Best Validation Dice

| Channel | Dice Score |
|---|---|
| Microaneurysms (MA) | 0.212 |
| Haemorrhages (HE) | 0.496 |
| Exudates (EX) | 0.575 |
| Soft Exudates (SE) | 0.475 |
| **Mean Dice** | **0.510** |

---

## Datasets

| Dataset | Role | Images |
|---|---|---|
| [EyePACS](https://www.kaggle.com/c/diabetic-retinopathy-detection) | Vision backbone training | ~88,000 |
| [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection) | Vision backbone training | ~3,600 |
| [Messidor-2](https://www.adcis.net/en/third-party/messidor2/) | Vision backbone training | ~1,700 |
| [IDRiD](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) | Lesion segmentation & clinical features | 516 |

Combined and augmented to **115,241 images** for classification training.

---

## Repository Structure

```
├── dr-research-pt-1-convnext-5-fold-cv.ipynb         # ConvNeXt backbone (5-fold CV)
├── dr-research-pt-2-swin-transformer-5-fold.ipynb     # Swin Transformer backbone (5-fold CV)
├── dr-research-pt-3-efficientnet-5-fold-cv.ipynb      # EfficientNet-B3 backbone (5-fold CV)
├── dr-research-pt-4-phase-1-u-net.ipynb               # U-Net++ lesion segmentation (Phase 2)
├── dr-research-pt-5-phase-2-feature-extraction.ipynb   # Clinical biomarker extraction
├── dr-researchpt-6-final-fusion-model.ipynb            # XGBoost fusion & evaluation (Phase 3)
├── LICENSE
└── README.md
```

> **Notebooks are designed to run sequentially on Kaggle with GPU acceleration.** Each notebook's output is consumed as input by subsequent notebooks.

---

## Key Technical Details

### Phase 1 — Vision Ensemble
- **Backbones**: ConvNeXt-Base, Swin Transformer-Base, EfficientNet-B3 (all via `timm`)
- **Validation**: 5-Fold Stratified Cross-Validation with out-of-fold (OOF) prediction extraction
- **Loss**: Focal Loss to address severe class imbalance
- **Augmentation**: Albumentations (horizontal/vertical flip, rotation, brightness/contrast, CLAHE)

### Phase 2 — Lesion Segmentation & Feature Extraction
- **Architecture**: U-Net++ with EfficientNet-B3 encoder (`segmentation-models-pytorch`)
- **Output**: 4-channel mask — Microaneurysms, Haemorrhages, Hard Exudates, Soft Exudates
- **Loss**: Focal Tversky + BCE composite
- **Features extracted**: 66 clinical biomarkers (lesion area, count, density ratios, inter-eye symmetry)

### Phase 3 — XGBoost Meta-Fusion
- **Input**: 80 features (5 vision probabilities + 6 derived + 66 clinical + 3 interaction terms)
- **Interpretability**: SHAP TreeExplainer with per-grade beeswarm plots and group attribution analysis
- **Feature attribution**: Vision Prob 78.0% · Derived Vision 14.5% · Interaction 4.0% · Clinical 3.5%

---

## Getting Started

### Prerequisites

```
Python ≥ 3.10
PyTorch ≥ 2.0
CUDA-compatible GPU (recommended)
```

### Installation

```bash
pip install torch torchvision timm albumentations segmentation-models-pytorch \
            xgboost shap scikit-learn pandas opencv-python kagglehub
```

### Running the Pipeline

1. Upload notebooks to [Kaggle](https://www.kaggle.com) and enable **GPU T4 ×2** accelerator
2. Run notebooks **in order** (Part 1 → 6), adding each notebook's output as input data to the next
3. Phase 3 (Notebook 6) produces the final metrics, confusion matrices, and SHAP visualisations

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.