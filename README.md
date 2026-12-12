# Binary Image Classification with Support Vector Machines: HOG Descriptors & PCA Dimensionality Reduction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Domain](https://img.shields.io/badge/Domain-Computer%20Vision%20%26%20ML-red.svg)]()
[![Optimization](https://img.shields.io/badge/Tuning-Optuna%20%26%20GridSearchCV-brightgreen.svg)]()
[![Technical Report](https://img.shields.io/badge/Report-PDF%20Available-00629B.svg)](./paper/technical_report.pdf)

> **Full Technical Report (Spanish):** Detailed experimental methodology, PCA variance analysis, and dataset quality audit are available in [`paper/technical_report.pdf`](./paper/technical_report.pdf).

---

## Overview

Training Support Vector Machines (SVMs) directly on high-dimensional raw image tensors incurs prohibitive computational overhead and suffers from background and illumination noise.

This repository presents an end-to-end **Computer Vision & Machine Learning benchmark** on a balanced **10,028-image dataset** (`8,005` training / `2,023` validation-test images). The pipeline systematically contrasts **Raw RGB Pixel vectors** against **Histogram of Oriented Gradients (HOG)** structural descriptors, **Principal Component Analysis (PCA)** dimensionality reduction ($d = 256$), and **Bayesian hyperparameter tuning (`Optuna` TPE)** across **RBF** and **Polynomial (`poly`)** kernels.

---

## Experimental Pipeline

1. **Exploratory Data & Resolution Audit:**
   * Statistical profiling of raw image dimensions ($\mu_{\text{height}} = 360.51 \pm 96.95\text{ px}$, $\mu_{\text{width}} = 404.00 \pm 108.75\text{ px}$, up to $768 \times 1050\text{ px}$) and class balance verification.
2. **Dual Feature Engineering Pipelines:**
   * **Pipeline A (Raw Pixels):** Spatial resizing to $64 \times 64 \times 3$ ($12,288$ features) + Z-score standardization (`StandardScaler`).
   * **Pipeline B (Structural HOG):** Grayscale conversion + `skimage.feature.hog` (`9` orientations, $8 \times 8$ pixels per cell, $2 \times 2$ cells per block $\rightarrow 1,764$ geometric gradient features) + Z-score standardization.
3. **Orthogonal Dimensionality Reduction (`PCA`):**
   * Compression to $d = 256$ principal components, retaining **87.73%** explained variance on raw pixels and **77.24%** on HOG descriptors.
4. **Hyperparameter Optimization:**
   * Preliminary kernel screening (`linear`, `poly`, `sigmoid`, `rbf`) via `GridSearchCV` and `Optuna`, followed by full-dataset Bayesian tuning (`TPESampler`) for `RBF` ($C, \gamma, \text{tol}$) and `Polynomial` ($C, \text{degree}, \text{coef0}, \text{tol}$) kernels.

---

## Benchmark Results

| Feature Pipeline | Kernel | Total Accuracy | Class 0 (Cats) Acc. | Class 1 (Dogs) Acc. | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw Pixels ($12,288\text{D}$) | RBF | 67.33% | 70.72% | 63.93% | 8,345.37 s |
| Raw Pixels ($12,288\text{D}$) | Poly | 67.33% | 64.79% | 69.86% | 6,661.39 s |
| Raw Pixels + PCA ($256\text{D}$) | RBF | 66.73% | 67.16% | 66.30% | 7.73 s |
| Raw Pixels + PCA ($256\text{D}$) | Poly | 67.97% | 67.85% | 68.08% | 7.66 s |
| HOG Descriptors ($1,764\text{D}$) | RBF | 75.98% | 78.04% | 73.91% | 51.62 s |
| HOG Descriptors ($1,764\text{D}$) | Poly | 75.88% | 76.26% | 75.49% | 44.91 s |
| **HOG + PCA ($256\text{D}$)** | **RBF** | **77.61%** | **77.84%** | **77.37%** | **8.51 s** |
| HOG + PCA ($256\text{D}$) | Poly | 76.67% | 76.26% | 77.08% | **7.44 s** |

### Key Takeaways
* **99.9% Training Speedup via PCA:** Projecting raw pixel tensors onto $256$ principal components reduced SVM training time from **8,345.37 s** (~2.3 hours) down to **7.66 s** while slightly improving classification accuracy (`67.97%`).
* **+10.28% Accuracy Gain with HOG + PCA:** Replacing raw pixel intensities with HOG gradient descriptors + PCA (`RBF` kernel, $C = 531.72, \gamma = 0.000692$) boosted overall accuracy to **77.61%** in **8.51 s**, eliminating single-class bias (`77.84%` vs. `77.37%`).

---

## Repository Structure

```text
.
├── notebooks/
│   └── svm_hog_pca_benchmark.ipynb     # Full executed Jupyter Notebook with EDA, Optuna tuning & plots
├── paper/
│   └── technical_report.pdf            # 4-page technical report with methodology & error analysis
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## Setup & Execution

1. **Clone the repository and install dependencies:**

```bash
git clone https://github.com/arinabilan/svm-hog-pca-image-classification.git
cd svm-hog-pca-image-classification
pip install -r requirements.txt
```

2. **Dataset layout:**
   * Place `training_set/` (`cats/`, `dogs/`) and `valid_set/` (`cats/`, `dogs/`) in the notebook working directory and run `notebooks/svm_hog_pca_benchmark.ipynb`.

---

## Author

**Arina Bilan**  
Department of Informatics Engineering — Universidad de Santiago de Chile (USACH)  
Santiago, Chile · `arina.bilan@usach.cl`