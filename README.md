# Datheon Machine Learning & Data Science Internship

**Intern:** Kashi Raj Kafle
**Application ID:** DT-2026-9EQO5 (Batch 01)
**Programme:** Machine Learning & Data Science Internship — Datheon
**Status:** Completed & Verified — certified (November–December 2026)
**GitHub:** [kashikafle](https://github.com/kashikafle)
**Repository:** https://github.com/kashikafle/Datheon_Machine_Learning_-_Data_Science_Internship

This repository contains the internship deliverables: three Jupyter notebooks, each a complete, executed end-to-end analysis with markdown explanations, code, outputs and charts embedded. The internship requires 2 of 4 tasks; three are completed here.

**Skills demonstrated:** Python · pandas · NumPy · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · Seaborn/Matplotlib · leak-free preprocessing pipelines · cross-validation and hyperparameter tuning · model evaluation (accuracy, F1, ROC-AUC, RMSE, MAE, R²)

## Tasks

### Task 1 — Multi-Class Benchmark Classification Pipeline (Iris) — Beginner
`task1/Task1_Iris_Classification.ipynb`

Loads the Iris dataset, explores it with Seaborn pairplots and boxplots, scales features with `StandardScaler`, splits 80/20 (stratified), and benchmarks **Logistic Regression** vs **Decision Tree**.

- **Dataset:** https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv (150 rows, 3 balanced classes)
- **Results (test set, n = 30):**

  | Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
  |---|---|---|---|---|
  | Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
  | Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 |

- Both models get 28/30 right; the only errors are versicolor ↔ virginica confusions. Logistic Regression is preferred for its interpretability. Includes confusion-matrix heatmaps and a decision-boundary plot (petal length vs petal width).

### Task 2 — Real Estate Housing Price Prediction (Ridge & Lasso) — Beginner
`task2/Task2_Housing_Price_Prediction.ipynb`

Predicts California median house values from the California Housing dataset. Imputes the 207 missing `total_bedrooms` values (median), engineers ratio features (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`), drops the raw size counts that caused multicollinearity, standardises continuous variables and one-hot encodes `ocean_proximity` — all inside a leak-free `Pipeline`/`ColumnTransformer`. Compares **OLS**, **Ridge (L2)** and **Lasso (L1)**, tuning Ridge and Lasso with 5-fold `GridSearchCV` over alpha.

- **Dataset:** https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv (20,640 rows)
- **Results (test set, n = 4,128):**

  | Model | RMSE | MAE | R² | Best alpha (CV RMSE) |
  |---|---|---|---|---|
  | OLS (Linear Regression) | $76,530.60 | $53,132.66 | 0.55 | — |
  | Lasso (L1) | $76,530.92 | $53,133.63 | 0.55 | 1.0 ($70,628.68) |
  | Ridge (L2) | $76,537.80 | $53,139.61 | 0.55 | 1.0 ($70,627.97) |

- All three models are essentially tied (within ~$10 RMSE); OLS is marginally best on test, so regularisation's gain here is coefficient stability rather than a large RMSE drop. Median income is the strongest predictor. Includes correlation heatmaps (before/after engineering), predicted-vs-actual and residual-distribution plots, and standardised coefficients. Note: the $500,001 price cap in the source data limits achievable R².

### Task 3 — Predictive Customer Churn Classifier (Random Forest & XGBoost) — Intermediate
`task3/Task3_Customer_Churn_Classifier.ipynb`

Predicts telecom customer churn from the IBM Telco dataset. Converts `TotalCharges` to numeric (11 blank values for tenure-0 customers, median-imputed in the pipeline), one-hot encodes categoricals, and handles the 26.5% churn rate with **SMOTE inside the pipeline** (applied only to training folds, never to the test set). Compares **Random Forest** and **XGBoost** with 5-fold stratified cross-validation.

- **Dataset:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv (7,043 rows, 26.5% churn)
- **Results (test set, n = 1,409):**

  | Model | ROC-AUC | Accuracy | Precision | Recall | F1-score | CV ROC-AUC |
  |---|---|---|---|---|---|---|
  | XGBoost | **0.8374** | 0.7814 | 0.5833 | 0.6176 | 0.6000 | 0.8437 ± 0.0095 |
  | Random Forest | 0.8303 | 0.7786 | 0.5764 | 0.6257 | 0.6000 | 0.8326 ± 0.0101 |

- Both models clear the 0.80 ROC-AUC target; XGBoost is best. Top drivers of churn: month-to-month contract, short tenure, high total/monthly charges, no online security, fibre-optic internet, electronic-cheque payment. Includes ROC curves, confusion matrices and top-10 feature-importance plots for both models.

## How to run the notebooks

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the pinned dependencies
pip install -r requirements.txt

# 3. Open Jupyter and run the notebooks, or re-execute from the command line:
jupyter notebook
# — or —
jupyter nbconvert --to notebook --execute task1/Task1_Iris_Classification.ipynb --output Task1_Iris_Classification.ipynb --output-dir task1
jupyter nbconvert --to notebook --execute task2/Task2_Housing_Price_Prediction.ipynb --output Task2_Housing_Price_Prediction.ipynb --output-dir task2
jupyter nbconvert --to notebook --execute task3/Task3_Customer_Churn_Classifier.ipynb --output Task3_Customer_Churn_Classifier.ipynb --output-dir task3
```

The notebooks load their datasets directly from the URLs listed above, so an internet connection is needed. All three notebooks were executed end-to-end in this environment (Python 3.12.3) with no errors or warnings; outputs and charts are embedded in the committed files.

`build_notebooks.py` is the script that generated the notebook files (structure, markdown and code) before they were executed — kept for reproducibility.

## Repository structure

```
Datheon_Machine_Learning_-_Data_Science_Internship/
├── README.md
├── .gitignore
├── requirements.txt
├── build_notebooks.py
├── task1/
│   └── Task1_Iris_Classification.ipynb
├── task2/
│   └── Task2_Housing_Price_Prediction.ipynb
└── task3/
    └── Task3_Customer_Churn_Classifier.ipynb
```

## Environment

Python 3.12.3 · scikit-learn 1.9.1 · pandas 3.1.1 · numpy 2.5.5 · matplotlib 3.11.2 · seaborn 0.13.2 · xgboost 3.4.1 · imbalanced-learn 0.14.2 · jupyter 1.1.1 (see `requirements.txt` for the full pinned list).
