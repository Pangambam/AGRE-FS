# AGRE-FS: Adaptive Golden Ratio Elimination for Scalable and Efficient Feature Selection

Official MATLAB implementation of **AGRE-FS (Adaptive Golden Ratio Elimination for Feature Selection)**.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![MATLAB](https://img.shields.io/badge/MATLAB-R2023b%2B-blue.svg)](https://www.mathworks.com/products/matlab.html)

---

## 📌 Overview

**AGRE-FS** is a deterministic, parameter-light wrapper feature selection framework that dynamically modulates its elimination rate using a mathematically principled hierarchy of inverse Golden Ratio powers ($\phi \approx 1.6180$). 

Instead of relying on a static pruning rate or computationally expensive population-based metaheuristics (e.g., GA, PSO), AGRE-FS monitors the local cross-validated accuracy gradient ($\Delta\alpha_k = \alpha_k - \alpha_{k-1}$) between consecutive iterations to select from three algebraically coupled elimination regimes:

- 🚀 **Aggressive Regime ($\phi^{-2} \approx 38.2\%$ retained, $61.8\%$ eliminated):** Activated when accuracy is improving ($\Delta\alpha_k > \delta^{+}$). Rapidly eliminates large blocks of uninformative features.
- ⚖️ **Moderate Regime ($\phi^{-1} \approx 61.8\%$ retained, $38.2\%$ eliminated):** Activated on accuracy plateaus ($|\Delta\alpha_k| \le \delta^{+}$). Provides balanced, steady reduction.
- 🛡️ **Conservative Regime ($1 - \phi^{-3} \approx 76.4\%$ retained, $23.6\%$ eliminated):** Activated when accuracy declines ($\Delta\alpha_k < -\delta^{+}$). Safeguards informative features and prevents overshoot near the optimum.

The two primary retention rates satisfy the exact algebraic identity $\phi^{-1} + \phi^{-2} = 1$, rooted in the self-similarity $\phi^2 = \phi + 1$ of the Golden Ratio.

---

## 🚀 Key Advantages

- **Logarithmic Convergence:** Terminates in $O(\log d)$ iterations regardless of regime activations, with a worst-case bound of $\lceil\log_{1.309} d\rceil$ and a best-case bound of $\lceil\log_{2.618} d\rceil$.
- **High Computational Efficiency:** Achieves **$16.1\times$ speedup** over Standard RFE, **$18.2\times$** over GA, and **$43.0\times$** over PSO on benchmark datasets.
- **High-Dimensional Scalability:** The only evaluated wrapper-class method tractable at $d = 10{,}000$ (Arcene) and $d = 5{,}000$ (Gisette).
- **Superior Subset Parsimony:** Selects **$163.0$ features on average**, delivering a **$34.9\%$ reduction** in subset size compared to static Golden Ratio elimination while maintaining peak accuracy ($91.09\%$).
- **Strictly Deterministic:** Requires no random seed fixation; produces identical feature subsets across repeated runs.

---

## 📁 Repository Structure

```text
AGRE-FS/
├── Algorithms/                     # Feature selection algorithms
│   ├── agre_fs.m                   # Proposed AGRE-FS algorithm
│   ├── fixed_rate_rfe.m            # Fixed-rate RFE baseline (Ablation)
│   ├── standard_rfe.m              # Standard step-by-step RFE
│   ├── lasso_fs.m                  # Lasso embedded feature selection
│   ├── mrmr_fs.m                   # Minimum Redundancy Maximum Relevance (Filter)
│   ├── relieff_fs.m                # ReliefF algorithm (Filter)
│   ├── dt_fs.m                     # Decision Tree Gini importance
│   ├── ga_fs.m                     # Genetic Algorithm wrapper
│   └── pso_fs.m                    # Particle Swarm Optimization wrapper
├── Data/                           # Benchmark UCI datasets (.mat format)
│   ├── arcene.mat                  # Mass spectrometry (d = 10,000)
│   ├── arrhythmia.mat              # Cardiology (d = 278)
│   ├── breast_cancer.mat           # Oncology (d = 30)
│   ├── creditapproval.mat          # Finance (d = 1,174)
│   ├── gisette.mat                 # Handwriting (d = 5,000)
│   ├── ionosphere.mat              # Radar (d = 34)
│   ├── Isolet.mat                  # Speech recognition (d = 617, 26 classes)
│   ├── liver.mat                   # Medical (d = 6)
│   ├── madelon.mat                 # Synthetic XOR interactions (d = 500)
│   ├── mushroom.mat                # Biology (d = 116)
│   ├── qsar.mat                    # Chemistry (d = 41)
│   ├── sonar.mat                   # Acoustics (d = 60)
│   ├── spambase.mat                # Text classification (d = 57)
│   └── wine.mat                    # Chemistry (d = 13)
├── Helpers/                        # Auxiliary evaluation utilities
│   ├── evaluate_classifier.m       # 5-fold CV RBF-SVM evaluation engine
│   └── cd_diagram.m                # Critical Difference (CD) diagram generator
├── Preprocessing/                  # Dataset normalization and conversion tools
│   ├── prepare_categorical_dataset.m
│   └── preprocessSMOTE.m
├── master_experiment.m             # Main benchmark script across all algorithms & datasets
├── ablation_experiment.m           # Script to reproduce the 5-strategy ablation study
├── generate_paper_figures.m        # Script to generate Figures 1–4 from paper
├── README.md                       # Documentation
└── LICENSE                         # MIT License
```

---

## 💻 System Requirements

- **MATLAB:** Version R2023b or later (tested on R2023b and R2026a).
- **Required Toolboxes:**
  - *Statistics and Machine Learning Toolbox* (for `fitcsvm`, `fitcecoc`, `crossval`, and `kfoldLoss`).
- **Hardware:** Intel Core i5/i7 (or equivalent) with 16 GB RAM recommended.

---

## ⚡ Quick Start & Usage

### 1. Setup Path in MATLAB
Open MATLAB, navigate to the repository directory, and run:
```matlab
% Add all subfolders to MATLAB search path
addpath(genpath(pwd));
```

### 2. Run Main Benchmark Comparison
To reproduce the comparative benchmark across all 14 datasets and 8 algorithms (Table 4 & Table 6 in paper):
```matlab
master_experiment
```
*Results will display in the MATLAB command window and save to `comparison_results.mat`.*

### 3. Run Ablation Study
To compare the adaptive AGRE-FS hierarchy against the four fixed-rate baselines (Fixed-30%, Fixed-38.2%, Fixed-50%, Fixed-61.8%):
```matlab
ablation_experiment
```
*Output tables and metric breakdowns will be saved automatically.*

### 4. Generate Publication Figures
To regenerate Figures 1, 2, 3, and 4 (Runtime Scaling, Pareto Trade-off, Nemenyi CD diagram, Ablation Panels):
```matlab
generate_paper_figures
```

---

## 📊 Benchmark Datasets Summary

| # | Dataset | Samples ($n$) | Features ($d$) | Classes ($C$) | Domain | Scale |
|---|---|---|---|---|---|---|
| 1 | **Arcene** | 200 | 10,000 | 2 | Mass spectrometry | Very high-$d$ |
| 2 | **Arrhythmia** | 452 | 278 | 2 | Cardiology | High-$d$ |
| 3 | **Breast Cancer** | 569 | 30 | 2 | Oncology | Low-$d$ |
| 4 | **Credit Approval** | 690 | 1,174 | 2 | Finance | High-$d$ |
| 5 | **Gisette** | 7,000 | 5,000 | 2 | Handwriting | Very high-$d$ |
| 6 | **Ionosphere** | 351 | 34 | 2 | Radar | Low-$d$ |
| 7 | **Isolet** | 7,797 | 617 | 26 | Speech recognition | High-$d$ |
| 8 | **Liver Disorders**| 345 | 6 | 2 | Medical | Very low-$d$ |
| 9 | **Madelon** | 2,600 | 500 | 2 | Synthetic (XOR) | High-$d$ |
| 10| **Mushroom** | 8,124 | 116 | 2 | Biology | Medium-$d$ |
| 11| **QSAR** | 1,055 | 41 | 2 | Chemistry | Low-$d$ |
| 12| **Sonar** | 208 | 60 | 2 | Acoustics | Low-$d$ |
| 13| **Spambase** | 4,601 | 57 | 2 | Text classification | Low-$d$ |
| 14| **Wine** | 178 | 13 | 3 | Chemistry | Very low-$d$ |

---

## 📖 Citation

If you use AGRE-FS or these benchmark scripts in your research, please cite our paper:

```bibtex
@article{Singh2026AGREFS,
  title     = {{AGRE-FS}: Adaptive Golden Ratio Elimination for Scalable and Efficient Feature Selection},
  author    = {Singh, Pangambam Sendash and Maurya, Shubham and Kumar, Suneel and Prajapati, Anubha and Yadav, Ravi},
  journal   = {Manuscript Under Review},
  year      = {2026}
}
```

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
