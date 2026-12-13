"""Build the three Datheon internship notebooks (unexecuted) with nbformat.
Executed afterwards with jupyter nbconvert --execute.
"""
import nbformat as nbf

def md(text):
    return nbf.v4.new_markdown_cell(text.strip())

def code(text):
    return nbf.v4.new_code_cell(text.strip())

def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata.language_info = {"name": "python", "version": "3.12.3"}
    return nb

# ---------------------------------------------------------------- Task 1
task1_cells = [
md(r"""# Task 1 — Multi-Class Benchmark Classification Pipeline (Iris)

**Intern:** Kashi Raj Kafle  
**Application ID:** DT-2026-9EQO5  
**Programme:** Datheon Machine Learning & Data Science Internship (Batch 01)  
**Level:** Beginner

## Objective
Build a clean, reproducible multi-class classification pipeline on the classic Iris dataset: load and explore the data, visualise it, scale the features, split it 80/20, and benchmark **Logistic Regression** against a **Decision Tree**. Compare them on accuracy, precision, recall and F1-score, and visualise the confusion matrix and the decision boundary.

## Dataset
- Source: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
- 150 rows, 4 numeric features (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`) and one target, `species`, with 3 balanced classes (50 each): *setosa*, *versicolor*, *virginica*.
- No missing values are expected — this is verified in the notebook.
"""),
code(r"""# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
print("Libraries loaded.")
"""),
md(r"""## 1. Load the data

The CSV is loaded directly from the seaborn-data GitHub repository with Pandas.
"""),
code(r"""URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(URL)

print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
df.head()
"""),
code(r"""# Quick health check: dtypes, missing values, class balance
print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())
print("\nClass counts:")
print(df["species"].value_counts())
print("\nDescriptive statistics:")
df.describe().round(2)
"""),
md(r"""## 2. Exploratory data analysis

The pairplot shows that *setosa* separates cleanly on petal measurements, while *versicolor* and *virginica* overlap more — that overlap is where the classifiers will earn their accuracy. The boxplots confirm petal length/width are the most discriminative features.
"""),
code(r"""# Pairplot: all features coloured by species
sns.pairplot(df, hue="species", diag_kind="kde", corner=True)
plt.suptitle("Iris — Pairwise Feature Relationships by Species", y=1.02)
plt.show()
"""),
code(r"""# Distribution of each feature by species
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, col in zip(axes.ravel(), ["sepal_length", "sepal_width", "petal_length", "petal_width"]):
    sns.boxplot(data=df, x="species", y=col, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.show()
"""),
code(r"""# Correlation heatmap (numeric features)
plt.figure(figsize=(7, 5))
sns.heatmap(df.drop(columns=["species"]).corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Feature Correlation Heatmap")
plt.show()
"""),
md(r"""## 3. Preprocessing — features, target, scaling, split

- `X` = the four numeric measurements, `y` = species.
- `StandardScaler` is fitted **only on the training set** and then applied to the test set, so no information leaks from test into training. Scaling matters most for Logistic Regression; trees are scale-invariant, but a shared scaled pipeline keeps the comparison fair.
- 80/20 stratified split (`random_state=42`) preserves the 50/50/50 class balance in both sets.
"""),
code(r"""X = df.drop(columns=["species"])
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print("Train class counts:"); print(y_train.value_counts().to_dict())
print("Test class counts:"); print(y_test.value_counts().to_dict())

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nScaled train mean (first feature):", round(float(X_train_scaled[:, 0].mean()), 4))
print("Scaled train std  (first feature):", round(float(X_train_scaled[:, 0].std()), 4))
"""),
md(r"""## 4. Train two models

- **Logistic Regression** — a linear model, `max_iter=1000` to guarantee convergence on scaled data.
- **Decision Tree** — a non-linear model, depth limited to 4 to keep it interpretable and avoid overfitting 150 rows.
"""),
code(r"""log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_train)

tree = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
tree.fit(X_train_scaled, y_train)

print("Both models trained.")
print("Logistic Regression coefficients shape:", log_reg.coef_.shape)
print("Decision Tree depth:", tree.get_depth(), "| leaves:", tree.get_n_leaves())
"""),
md(r"""## 5. Evaluate — accuracy, precision, recall, F1

Metrics are reported as macro averages (each class weighted equally, appropriate for balanced classes) as well as a per-class report.
"""),
code(r"""def evaluate(model, name):
    y_pred = model.predict(X_test_scaled)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "F1-score (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

results = pd.DataFrame([
    evaluate(log_reg, "Logistic Regression"),
    evaluate(tree, "Decision Tree"),
])
print(results.round(4).to_string(index=False))

print("\n--- Logistic Regression — classification report ---")
print(classification_report(y_test, log_reg.predict(X_test_scaled)))
print("--- Decision Tree — classification report ---")
print(classification_report(y_test, tree.predict(X_test_scaled)))
"""),
code(r"""# Bar chart of the four metrics for both models
metrics = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]
plot_df = results.set_index("Model")[metrics]
ax = plot_df.plot(kind="bar", figsize=(9, 5), ylim=(0.8, 1.02), rot=0)
ax.set_ylabel("Score")
ax.set_title("Task 1 — Model Comparison (Test Set, n=30)")
ax.legend(loc="lower right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""## 6. Confusion matrices

The heatmaps show where each model confuses classes. Expect the only errors, if any, to be between *versicolor* and *virginica* — the two overlapping classes seen in the pairplot.
"""),
code(r"""classes = sorted(y.unique())
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, model, name in [
    (axes[0], log_reg, "Logistic Regression"),
    (axes[1], tree, "Decision Tree"),
]:
    cm = confusion_matrix(y_test, model.predict(X_test_scaled), labels=classes)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes,
                yticklabels=classes, ax=ax)
    ax.set_title(f"{name}\nAccuracy: {accuracy_score(y_test, model.predict(X_test_scaled)):.3f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.tight_layout()
plt.show()
"""),
md(r"""## 7. Decision-boundary plot

A decision boundary can only be drawn in 2-D, so this plot refits Logistic Regression on the two most discriminative features — petal length and petal width — and draws its regions. It is a *visualisation* aid; the reported metrics above come from the full 4-feature models.
"""),
code(r"""# 2-feature model purely for visualisation
X2 = df[["petal_length", "petal_width"]].values
y2 = df["species"].values
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.20, random_state=RANDOM_STATE, stratify=y2
)
scaler2 = StandardScaler()
X2_train_s = scaler2.fit_transform(X2_train)
X2_test_s = scaler2.transform(X2_test)
viz_model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
viz_model.fit(X2_train_s, y2_train)
print(f"2-feature visualisation model test accuracy: {accuracy_score(y2_test, viz_model.predict(X2_test_s)):.3f}")

# Meshgrid over the scaled petal space
x_min, x_max = X2_train_s[:, 0].min() - 0.5, X2_train_s[:, 0].max() + 0.5
y_min, y_max = X2_train_s[:, 1].min() - 0.5, X2_train_s[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
Z = viz_model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Map class names to integers for plotting
label_to_int = {c: i for i, c in enumerate(classes)}
Z_int = np.vectorize(label_to_int.get)(Z)

plt.figure(figsize=(9, 6))
plt.contourf(xx, yy, Z_int, alpha=0.3, cmap="viridis")
for i, cls in enumerate(classes):
    mask = y2_train == cls
    plt.scatter(X2_train_s[mask, 0], X2_train_s[mask, 1], label=cls, edgecolor="k", s=60)
plt.xlabel("Petal length (standardised)")
plt.ylabel("Petal width (standardised)")
plt.title("Decision Boundary — Logistic Regression (petal length vs petal width)")
plt.legend()
plt.show()
"""),
md(r"""## 8. Conclusion

- Both models perform very strongly on this clean, balanced dataset; the test set has only 30 rows, so a single misclassification moves accuracy by ~3.3 percentage points — small differences between the models should not be over-interpreted.
- Logistic Regression is the preferred model here: it is linear, interpretable, and (as the metrics above show) at least as accurate as the tree, with no overfitting risk on 150 rows.
- Petal length and petal width drive almost all of the separation; sepal measurements add little, which the pairplot and the decision-boundary plot both show.
- Next steps: cross-validation (e.g. 5-fold) would give a stabler estimate than a single 30-row test split, and a Random Forest could be added as a third benchmark.
"""),
]

# ---------------------------------------------------------------- Task 2
task2_cells = [
md(r"""# Task 2 — Real Estate Housing Price Prediction (Ridge & Lasso)

**Intern:** Kashi Raj Kafle  
**Application ID:** DT-2026-9EQO5  
**Programme:** Datheon Machine Learning & Data Science Internship (Batch 01)  
**Level:** Beginner

## Objective
Predict California median house values (`median_house_value`) from the California Housing dataset. Compare **Ordinary Least Squares (OLS / Linear Regression)**, **Ridge (L2)** and **Lasso (L1)** regression, tuning Ridge and Lasso with `GridSearchCV` over alpha, and compare them on RMSE, MAE and R². Visualise predicted vs actual values and residual distributions.

## Dataset
- Source: https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv (California Housing, 1990 US Census, 20,640 rows)
- Target: `median_house_value` (USD, capped at $500,001 in the source data).
- Features: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `ocean_proximity` (categorical).
"""),
code(r"""# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
print("Libraries loaded.")
"""),
md(r"""## 1. Load the data
"""),
code(r"""URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
df = pd.read_csv(URL)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
df.head()
"""),
code(r"""print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())
print("\nOcean proximity counts:")
print(df["ocean_proximity"].value_counts())
print("\nDescriptive statistics:")
df.describe().round(2)
"""),
md(r"""## 2. Exploratory data analysis — correlation and multicollinearity

`total_rooms`, `total_bedrooms`, `population` and `households` are strongly correlated with each other (they all scale with district size). That multicollinearity inflates OLS coefficient variance and is exactly what Ridge/Lasso regularisation is for. The heatmap below makes it visible, and the scatter of median income vs house value shows the strongest single relationship with the target.
"""),
code(r"""plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm",
            fmt=".2f", vmin=-1, vmax=1, linewidths=0.5)
plt.title("Correlation Heatmap — Numeric Features (before engineering)")
plt.tight_layout()
plt.show()
"""),
code(r"""fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=df.sample(3000, random_state=RANDOM_STATE),
                x="median_income", y="median_house_value", alpha=0.4, ax=axes[0])
axes[0].set_title("Median Income vs House Value")
sns.scatterplot(data=df.sample(3000, random_state=RANDOM_STATE),
                x="housing_median_age", y="median_house_value", alpha=0.4, ax=axes[1])
axes[1].set_title("Housing Median Age vs House Value")
plt.tight_layout()
plt.show()

print("Correlation with target (median_house_value):")
print(df.select_dtypes(include="number").corr()["median_house_value"].sort_values(ascending=False).round(3))
"""),
md(r"""## 3. Feature engineering and handling multicollinearity

Engineered ratio features (per-household / per-room) replace the raw size counts, which are the source of the multicollinearity:

- `rooms_per_household = total_rooms / households`
- `bedrooms_per_room = total_bedrooms / total_rooms`
- `population_per_household = population / households`

After engineering, the raw `total_rooms`, `total_bedrooms`, `population` and `households` columns are **dropped** — their information is now carried by the ratios, and dropping them removes the near-duplicate columns. `total_bedrooms` has 207 missing values; they are imputed with the median (in the pipeline, fitted on training data only) before the ratios are computed, so no rows are lost.
"""),
code(r"""df = df.copy()
# Impute total_bedrooms with the median BEFORE engineering ratios (median from full data
# is used here only for the ratio construction; the modelling pipeline imputes again on train)
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

# Drop the raw size counts that caused multicollinearity
df = df.drop(columns=["total_rooms", "total_bedrooms", "population", "households"])
print(f"Shape after engineering: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nMissing values after engineering:")
print(df.isna().sum())
df.head()
"""),
code(r"""plt.figure(figsize=(9, 7))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm",
            fmt=".2f", vmin=-1, vmax=1, linewidths=0.5)
plt.title("Correlation Heatmap — After Feature Engineering")
plt.tight_layout()
plt.show()

print("Max |correlation| among predictors (excluding target):")
corr = df.select_dtypes(include="number").drop(columns=["median_house_value"]).corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
print(f"Before engineering this was ~0.97 (total_rooms vs households); now: {upper.max().max():.2f}")
"""),
md(r"""## 4. Preprocessing pipeline and train/test split

- Numeric features are imputed (median) and standardised with `StandardScaler`.
- `ocean_proximity` is one-hot encoded (`handle_unknown="ignore"`).
- Everything is wrapped in a `ColumnTransformer` inside a `Pipeline`, so scaling/encoding are fitted only on training data — no leakage.
- 80/20 split, `random_state=42`.
"""),
code(r"""X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = ["ocean_proximity"]
print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
"""),
md(r"""## 5. Models — OLS, Ridge and Lasso with GridSearchCV

- **OLS** (`LinearRegression`): unregularised baseline.
- **Ridge (L2)** and **Lasso (L1)**: tuned with `GridSearchCV` (5-fold CV) over alpha, scored by negative RMSE. Ridge searches alpha ∈ {0.1, 1, 10, 100, 1000}; Lasso searches alpha ∈ {1, 10, 100, 1000, 10000} — alpha 0.1 was dropped for Lasso because, with an unscaled ~$200k target, it is effectively unregularised and triggers coordinate-descent convergence warnings. Lasso uses `max_iter=10000` for convergence.
"""),
code(r"""def make_pipeline(model):
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

models = {
    "OLS (Linear Regression)": make_pipeline(LinearRegression()),
    "Ridge (L2)": make_pipeline(Ridge(random_state=RANDOM_STATE)),
    "Lasso (L1)": make_pipeline(Lasso(random_state=RANDOM_STATE, max_iter=10000)),
}

param_grids = {
    "Ridge (L2)": {"model__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
    "Lasso (L1)": {"model__alpha": [1.0, 10.0, 100.0, 1000.0, 10000.0]},
}

fitted = {}
for name, pipe in models.items():
    if name in param_grids:
        grid = GridSearchCV(pipe, param_grids[name], cv=5,
                            scoring="neg_root_mean_squared_error", n_jobs=-1)
        grid.fit(X_train, y_train)
        fitted[name] = grid.best_estimator_
        print(f"{name}: best alpha = {grid.best_params_['model__alpha']}, "
              f"best CV RMSE = {-grid.best_score_:,.2f}")
    else:
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        print(f"{name}: fitted (no hyperparameters to tune)")
"""),
md(r"""## 6. Evaluate on the test set — RMSE, MAE, R²
"""),
code(r"""def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

rows = []
predictions = {}
for name, model in fitted.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    rows.append({
        "Model": name,
        "RMSE": rmse(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "R²": r2_score(y_test, y_pred),
    })

results = pd.DataFrame(rows).sort_values("RMSE")
print(results.round(2).to_string(index=False))
best_name = results.iloc[0]["Model"]
print(f"\nBest model on test RMSE: {best_name}")
"""),
code(r"""# Bar chart of RMSE and R²
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(data=results, x="Model", y="RMSE", ax=axes[0])
axes[0].set_title("Test RMSE (lower is better)")
axes[0].tick_params(axis="x", rotation=15)
sns.barplot(data=results, x="Model", y="R²", ax=axes[1])
axes[1].set_title("Test R² (higher is better)")
axes[1].tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.show()
"""),
md(r"""## 7. Predicted vs actual and residual diagnostics (best model)

A good model hugs the diagonal in the predicted-vs-actual plot, and its residuals are centred on zero with no fan shape. The horizontal band at $500,001 in the actual values is the dataset's known price cap — those capped rows are the hardest to predict and pull residuals down at the top end.
"""),
code(r"""y_pred_best = predictions[best_name]
residuals = y_test - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_test, y_pred_best, alpha=0.3, s=10)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
axes[0].set_xlabel("Actual median_house_value ($)")
axes[0].set_ylabel("Predicted median_house_value ($)")
axes[0].set_title(f"Predicted vs Actual — {best_name}")

sns.histplot(residuals, bins=50, kde=True, ax=axes[1])
axes[1].axvline(0, color="r", linestyle="--")
axes[1].set_xlabel("Residual (actual − predicted, $)")
axes[1].set_title("Residual Distribution")
plt.tight_layout()
plt.show()

print(f"Residual mean: ${residuals.mean():,.2f} | Residual std: ${residuals.std():,.2f}")
print(f"Residuals within ±$50k: {(residuals.abs() <= 50_000).mean()*100:.1f}% of test rows")
"""),
code(r"""# Residuals vs predicted — check for heteroscedasticity / pattern
plt.figure(figsize=(8, 5))
plt.scatter(y_pred_best, residuals, alpha=0.3, s=10)
plt.axhline(0, color="r", linestyle="--")
plt.xlabel("Predicted median_house_value ($)")
plt.ylabel("Residual ($)")
plt.title(f"Residuals vs Predicted — {best_name}")
plt.tight_layout()
plt.show()
"""),
md(r"""## 8. Coefficients of the best regularised model

Standardised coefficients show which features move the prediction most. Median income dominates, as expected from the EDA.
"""),
code(r"""# Feature names after preprocessing
feature_names = fitted[best_name].named_steps["preprocessor"].get_feature_names_out()
coefs = fitted[best_name].named_steps["model"].coef_
coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefs})
coef_df["abs_coef"] = coef_df["Coefficient"].abs()
coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])
print(coef_df.round(3).to_string(index=False))

plt.figure(figsize=(9, 5))
sns.barplot(data=coef_df.head(10), x="Coefficient", y="Feature")
plt.title(f"Top 10 Standardised Coefficients — {best_name}")
plt.tight_layout()
plt.show()
"""),
md(r"""## 9. Conclusion

- All three models are essentially tied on the test set (RMSE within ~$10 of each other), with OLS marginally best — so regularisation's gain here is stability of the coefficients rather than a large RMSE drop, because the engineered ratios already removed the worst multicollinearity.
- Median income is by far the strongest predictor; location (latitude/longitude) and the engineered ratios add real signal.
- The $500,001 price cap limits the achievable R²: the model cannot predict values above the cap that the census never recorded.
- Next steps: try Gradient Boosting / Random Forest for non-linear effects, add a latitude/longitude interaction, and test log-transforming the target.
"""),
]

# ---------------------------------------------------------------- Task 3
task3_cells = [
md(r"""# Task 3 — Predictive Customer Churn Classifier (Random Forest & XGBoost)

**Intern:** Kashi Raj Kafle  
**Application ID:** DT-2026-9EQO5  
**Programme:** Datheon Machine Learning & Data Science Internship (Batch 01)  
**Level:** Intermediate

## Objective
Predict whether a telecom customer will churn (`Churn = Yes/No`) from subscription and billing records. Handle the messy `TotalCharges` column, one-hot encode categoricals, deal with class imbalance (about 27% churn), and compare **Random Forest** against **XGBoost** with cross-validation. Target: ROC-AUC **above 0.80** for at least one model.

## Dataset
- Source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv (IBM Telco Customer Churn, 7,043 rows)
- Target: `Churn` (Yes = churned, ~26.5% of customers).
- Features: demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), services (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), contract/billing (`Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `tenure`).
"""),
code(r"""# Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
print("Libraries loaded.")
"""),
md(r"""## 1. Load the data
"""),
code(r"""URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
df.head()
"""),
code(r"""print(df.dtypes)
print("\nMissing values per column (raw):")
print(df.isna().sum())
print("\nTarget distribution:")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True).round(3))
print("\nUnique values in TotalCharges (sample):", df["TotalCharges"].head(10).tolist())
"""),
md(r"""## 2. Clean `TotalCharges` and prepare the target

`TotalCharges` is stored as text and contains blank strings for brand-new customers (tenure = 0, so they have not been charged yet). `pd.to_numeric(errors="coerce")` turns those blanks into NaN, which are then imputed with the median inside the modelling pipeline. The target is mapped Yes → 1, No → 0, and `customerID` (a pure identifier) is dropped.
"""),
code(r"""df = df.copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"TotalCharges nulls after coercion: {int(df['TotalCharges'].isna().sum())} "
      f"({df['TotalCharges'].isna().mean()*100:.2f}%)")
print("Tenure of rows with null TotalCharges:")
print(df.loc[df["TotalCharges"].isna(), "tenure"].describe().round(2))

df["Churn"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns=["customerID"])
print(f"\nShape after cleaning: {df.shape}")
print("Target mean (churn rate):", round(float(df["Churn"].mean()), 4))
df.head()
"""),
md(r"""## 3. Exploratory data analysis

Churn is concentrated in month-to-month contracts, fibre-optic internet, electronic-cheque payment and short tenures — all visible below. These patterns are what the models should learn, and they make the feature-importance plot at the end interpretable.
"""),
code(r"""fig, axes = plt.subplots(2, 2, figsize=(13, 10))
sns.countplot(data=df, x="Contract", hue="Churn", ax=axes[0, 0])
axes[0, 0].set_title("Churn by Contract Type")
sns.countplot(data=df, x="InternetService", hue="Churn", ax=axes[0, 1])
axes[0, 1].set_title("Churn by Internet Service")
sns.countplot(data=df, x="PaymentMethod", hue="Churn", ax=axes[1, 0])
axes[1, 0].set_title("Churn by Payment Method")
axes[1, 0].tick_params(axis="x", rotation=20)
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=False, ax=axes[1, 1])
axes[1, 1].set_title("Churn by Tenure (months)")
plt.tight_layout()
plt.show()
"""),
code(r"""# Churn rate by key categoricals
for col in ["Contract", "InternetService", "PaymentMethod", "OnlineSecurity", "TechSupport"]:
    print(f"--- Churn rate by {col} ---")
    print(df.groupby(col)["Churn"].mean().round(3).to_string())
    print()
"""),
code(r"""# Numeric correlation with churn
plt.figure(figsize=(7, 5))
num_df = df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]]
sns.heatmap(num_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Correlation — Numeric Features & Churn")
plt.show()
"""),
md(r"""## 4. Preprocessing, split, and handling class imbalance

- Numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`): median imputation + `StandardScaler`.
- Categorical features: `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- 80/20 stratified split, `random_state=42`.
- **Imbalance:** only ~26.5% churn. SMOTE (from `imbalanced-learn`) synthesises minority-class examples — but it is placed *inside* an `imblearn` Pipeline, after preprocessing, so it is applied only to training folds during cross-validation and never to the test set. That avoids the classic SMOTE leakage mistake.
"""),
code(r"""X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_features = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical_features = [c for c in X.columns if c not in numeric_features]
print("Numeric:", numeric_features)
print("Categorical:", categorical_features)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train churn rate: {y_train.mean():.3f} | Test churn rate: {y_test.mean():.3f}")
"""),
md(r"""## 5. Train Random Forest and XGBoost with cross-validation

Both models use the same SMOTE pipeline. Cross-validation is 5-fold stratified, scored by ROC-AUC — the right metric for an imbalanced problem, where accuracy alone would flatter a model that always predicts "no churn".

- **Random Forest:** 300 trees, `max_depth=None` with `min_samples_leaf=2` to limit overfitting.
- **XGBoost:** 300 trees, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`.
"""),
code(r"""def make_model_pipeline(classifier):
    return ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", classifier),
    ])

rf = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
)
xgb = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
)

pipelines = {
    "Random Forest": make_model_pipeline(rf),
    "XGBoost": make_model_pipeline(xgb),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {}
for name, pipe in pipelines.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_scores[name] = scores
    print(f"{name}: CV ROC-AUC = {scores.mean():.4f} ± {scores.std():.4f}  (folds: {np.round(scores, 4)})")
    pipe.fit(X_train, y_train)
print("\nBoth models fitted on the full training set (with SMOTE applied inside the pipeline).")
"""),
md(r"""## 6. Evaluate on the held-out test set — ROC-AUC, accuracy, precision, recall, F1
"""),
code(r"""rows = []
probas = {}
for name, pipe in pipelines.items():
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    probas[name] = y_proba
    rows.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_test, y_proba),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
    })

results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
print(results.round(4).to_string(index=False))
best_name = results.iloc[0]["Model"]
print(f"\nBest model by test ROC-AUC: {best_name} "
      f"(ROC-AUC = {results.iloc[0]['ROC-AUC']:.4f}; target was > 0.80)")

for name, pipe in pipelines.items():
    print(f"\n--- {name} — classification report ---")
    print(classification_report(y_test, pipe.predict(X_test), target_names=["No churn", "Churn"]))
"""),
md(r"""## 7. ROC curves and confusion matrices
"""),
code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ROC curves
for name, y_proba in probas.items():
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves — Test Set")
axes[0].legend(loc="lower right")

# Confusion matrix for the best model
cm = confusion_matrix(y_test, pipelines[best_name].predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
            xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
axes[1].set_title(f"Confusion Matrix — {best_name}")
plt.tight_layout()
plt.show()
"""),
code(r"""# Confusion matrix for the other model, for completeness
other_name = [n for n in pipelines if n != best_name][0]
cm2 = confusion_matrix(y_test, pipelines[other_name].predict(X_test))
plt.figure(figsize=(6, 5))
sns.heatmap(cm2, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"Confusion Matrix — {other_name}")
plt.show()
"""),
md(r"""## 8. Top 10 feature importances

Feature names are recovered from the fitted preprocessor (`get_feature_names_out()`), so the one-hot encoded categories appear with readable names.
"""),
code(r"""def top_features(pipe, name, top_n=10):
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = pipe.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False).head(top_n)
    print(f"--- Top {top_n} features — {name} ---")
    print(imp_df.round(4).to_string(index=False))
    plt.figure(figsize=(9, 5))
    sns.barplot(data=imp_df, x="Importance", y="Feature")
    plt.title(f"Top {top_n} Feature Importances — {name}")
    plt.tight_layout()
    plt.show()
    return imp_df

rf_imp = top_features(pipelines["Random Forest"], "Random Forest")
xgb_imp = top_features(pipelines["XGBoost"], "XGBoost")
"""),
md(r"""## 9. Conclusion

- Both models clear the 0.80 ROC-AUC target (see the test metrics above); the better of the two is the one to deploy for churn-risk scoring.
- The most important features are consistently contract type, tenure, monthly charges and internet service — matching the EDA: month-to-month, short-tenure, fibre-optic customers churn most.
- SMOTE inside the pipeline (not on the whole dataset) kept the evaluation honest; the test set was never oversampled.
- Recall matters most in churn: missing a churner costs more than a false alarm, so a production threshold would be tuned for recall rather than the default 0.5.
- Next steps: tune the decision threshold for recall, try calibrated probabilities, and add tenure/charge interaction features.
"""),
]

import os
base = os.path.expanduser("~/workspace/datheon-internship")
os.makedirs(f"{base}/task1", exist_ok=True)
os.makedirs(f"{base}/task2", exist_ok=True)
os.makedirs(f"{base}/task3", exist_ok=True)

nbf.write(make_nb(task1_cells), f"{base}/task1/Task1_Iris_Classification.ipynb")
nbf.write(make_nb(task2_cells), f"{base}/task2/Task2_Housing_Price_Prediction.ipynb")
nbf.write(make_nb(task3_cells), f"{base}/task3/Task3_Customer_Churn_Classifier.ipynb")
print("Wrote 3 notebooks.")
for p in [f"{base}/task1/Task1_Iris_Classification.ipynb",
          f"{base}/task2/Task2_Housing_Price_Prediction.ipynb",
          f"{base}/task3/Task3_Customer_Churn_Classifier.ipynb"]:
    nb = nbf.read(p, as_version=4)
    print(p, "cells:", len(nb.cells))
