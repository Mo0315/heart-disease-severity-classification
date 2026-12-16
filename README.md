# Heart Disease Classification Using Decision Trees

**Author:** Mohamed Marzougue  
**University:** Wright State University  
**Course:** Intro to Machine Learning — Spring 2026

## Project Overview

This academic project investigates five-class heart disease classification using Decision Trees, with particular attention to class imbalance, feature engineering, hyperparameter optimization, and model interpretability.

## Dataset

The [UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) contains 303 patient records, 13 original predictors, and five target classes (0–4). The largest class contains 164 records, while the smallest contains only 13.

## Methodology

- Exploratory data analysis: class distributions, pair plots, and correlation analysis.
- Missing-value imputation and EDA-guided feature removal.
- Feature engineering: `vessel_thal_score` and `thalach_per_age`.
- Stratified 80/20 train/test split and five-fold stratified cross-validation for sequential hyperparameter tuning.
- Decision Tree tuning, cost-complexity pruning experiments, SMOTE-Tomek resampling, and Frank & Hall ordinal decomposition.
- Evaluation using macro-F1, balanced accuracy, Cohen's kappa, confusion matrices, and feature importance.

## Experimental Results

Reported test-set results (61 samples):

| Configuration | Macro-F1 | Balanced accuracy | Cohen's kappa |
|---|---:|---:|---:|
| Baseline Decision Tree | 0.272 | 0.253 | 0.155 |
| Tuned Decision Tree | **0.347** | **0.359** | **0.299** |
| Tuned + SMOTE-Tomek | 0.216 | 0.221 | 0.135 |
| Ordinal decomposition | 0.254 | 0.255 | 0.196 |

## Key Findings

- Sequential tuning improved observed macro-F1 by approximately 27.6% relative to the baseline.
- Neither resampling nor ordinal decomposition improved the tuned model's observed test performance.
- The engineered `vessel_thal_score` had the highest impurity-based feature importance (0.223).
- Severe class imbalance and overlapping feature distributions remain substantial challenges.

## Repository Contents

- [Project report (PDF)](Project_Report.pdf)
- [Python implementation (Jupyter Notebook)](Machine%20Learning%20Project.ipynb)

## Installation and Usage

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jupyter
jupyter notebook "Machine Learning Project.ipynb"
```

Run the notebook cells in order. Internet access is required to retrieve the dataset from UCI.

## Limitations and Future Work

The final model has modest predictive performance and correctly classified none of the three class-4 test samples. The original workflow used full-dataset exploratory analysis and preprocessing before splitting, which introduces leakage risks. The reported test set was also used to compare experimental stages, so an independent evaluation is needed. Future work should fit preprocessing within training folds, use independent validation, and investigate cost-sensitive methods and larger datasets.

This project is for academic purposes and is not a clinically validated diagnostic tool.

## References

- [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- [Scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [Frank and Hall: A Simple Approach to Ordinal Classification](https://doi.org/10.1007/3-540-44795-4_13)
