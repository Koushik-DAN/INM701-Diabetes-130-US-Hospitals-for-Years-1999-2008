# INM701 Coursework - Predicting 30-day readmission of diabetic patients (Group 13)

Dataset: Diabetes 130-US Hospitals for Years 1999-2008 (Strack et al., 2014), UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/296 (CC BY 4.0). Put `diabetic_data.csv` and `IDS_mapping.csv` in `data/`.

## Setup
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# The pinned versions need Python 3.11-3.12. With Python 3.13, install the current versions instead:
# pip install numpy pandas scipy scikit-learn imbalanced-learn tensorflow matplotlib seaborn jupyter ipykernel nbconvert
jupyter notebook
```

## Run order
| Notebook | Stage | Author |
|---|---|---|
| `notebooks/eda.ipynb` | Exploratory data analysis, data quality table | Moath |
| `notebooks/unsupervised_exploration.ipynb` | Stage 1: PCA, k-means, GMM | Moath (setup cell: Koushik) |
| `notebooks/progressive_model_screening.ipynb` | Stage 2: leakage proof, 8-model screening, ablations, imbalance study | Koushik (imbalanced-learn note: Moath) |
| `notebooks/random_forest_tuning.ipynb` | Stage 3A: Random Forest tuning, sensitivity, permutation importance, shallow tree, MDI vs permutation | Moath |
| `notebooks/keras_mlp_tuning.ipynb` | Stage 3B: Keras MLP tuning (writes `results/mlp_best_config.json`) | Koushik |
| `notebooks/robustness_and_errors.ipynb` | Seed stability, leave-out curves, subgroup errors, literature table (needs `results/rf_best_params.json` and `results/mlp_best_config.json`) | Moath |

Shared code in `src/` (preprocessing, grouped split, evaluation, plotting, Keras MLP): Koushik.

All notebooks use the same locked patient-grouped 80/20 split (`results/split_indices.json`) and the same
`StratifiedGroupKFold(5, shuffle=True, random_state=42)` folds on the development set. The test set is only used in the final notebooks.

The slow notebooks (`random_forest_tuning`, `robustness_and_errors`) save every result to `results/` as soon as it is computed,
so if they are interrupted, running them again continues where they stopped. Delete the matching CSV files to recompute from scratch.
