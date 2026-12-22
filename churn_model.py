import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, roc_curve, precision_recall_curve)


BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(BASE_DIR, "churn_clean.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "model_plots")
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.joblib")
TARGET = "churn"
RANDOM_STATE = 42
SHOW_PLOTS = False

os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_show(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{name}.png"), dpi=120)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def best_threshold(y_true, proba):
    """Probability threshold that maximizes F1 (selected ONLY on validation)."""
    thresholds = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y_true, proba >= t) for t in thresholds]
    return thresholds[int(np.argmax(scores))]


def evaluate(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


# ------------------------------------------------------------------
# 1. DATA LOADING AND SPLITTING INTO TRAIN / VALIDATION / TEST (60 / 20 / 20)
# ------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=TARGET)
y = df[TARGET]
print("Dataset:", X.shape, "| churn rate:", round(y.mean(), 3))

# First, separate the test set (20%), then split the remaining data:
# validation = 25% of 80% = 20% of the entire dataset.
# stratify=y preserves the same churn rate across all three datasets.
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE)

for name, part in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{name:<11}: {len(part):>5} rows, churn rate {part.mean():.3f}")

# ------------------------------------------------------------------
# 2. BASELINE MODEL: LOGISTIC REGRESSION
# ------------------------------------------------------------------
# The scaler inside the pipeline is fitted only on the training set,
# preventing data leakage.
baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
baseline.fit(X_train, y_train)
base_val_proba = baseline.predict_proba(X_val)[:, 1]
print("\n[Baseline] Validation ROC-AUC:", round(roc_auc_score(y_val, base_val_proba), 4))

# ------------------------------------------------------------------
# 3. BOOSTING HYPERPARAMETER TUNING USING VALIDATION
# ------------------------------------------------------------------
grid = {
    "learning_rate": [0.03, 0.1],
    "max_depth": [3, 5],
    "max_iter": [100, 300],
    "min_samples_leaf": [20, 50],
}
results = []
for values in itertools.product(*grid.values()):
    params = dict(zip(grid.keys(), values))
    m = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)
    m.fit(X_train, y_train)
    auc = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
    results.append({**params, "val_roc_auc": auc})

results = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False)
print("\nTop 5 hyperparameter combinations (by validation ROC-AUC):")
print(results.head(5).to_string(index=False))

best_params = results.iloc[0].drop("val_roc_auc").to_dict()
best_params["max_depth"] = int(best_params["max_depth"])
best_params["max_iter"] = int(best_params["max_iter"])
best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
print("\nBest parameters:", best_params)

model = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **best_params)
model.fit(X_train, y_train)

# ------------------------------------------------------------------
# 4. CLASSIFICATION THRESHOLD OPTIMIZATION (using validation)
# ------------------------------------------------------------------
val_proba = model.predict_proba(X_val)[:, 1]
threshold = best_threshold(y_val, val_proba)
base_threshold = best_threshold(y_val, base_val_proba)
print(f"\nBoosting threshold (maximum F1 on validation): {threshold:.2f}")

# ------------------------------------------------------------------
# 5. MODEL EVALUATION: TRAIN vs VALIDATION vs TEST
# ------------------------------------------------------------------
train_proba = model.predict_proba(X_train)[:, 1]
test_proba = model.predict_proba(X_test)[:, 1]
base_test_proba = baseline.predict_proba(X_test)[:, 1]

summary = pd.DataFrame({
    "train": evaluate(y_train, train_proba, threshold),
    "validation": evaluate(y_val, val_proba, threshold),
    "test": evaluate(y_test, test_proba, threshold),
}).T.round(4)
print("\n=== Boosting: Metrics Across Datasets ===")
print(summary)
print("\n(If training performance is significantly better than validation/test performance, the model is overfitting.)")

print("\n=== Model Comparison on TEST ===")
compare = pd.DataFrame({
    "Logistic Regression": evaluate(y_test, base_test_proba, base_threshold),
    "Gradient Boosting": evaluate(y_test, test_proba, threshold),
}).T.round(4)
print(compare)

test_pred = (test_proba >= threshold).astype(int)
print("\n=== Classification Report (test, boosting) ===")
print(classification_report(y_test, test_pred, target_names=["Stayed (0)", "Churned (1)"]))

# ------------------------------------------------------------------
# 6. VISUALIZATIONS
# ------------------------------------------------------------------

# 6.1 Confusion Matrix
cm = confusion_matrix(y_test, test_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (test), threshold {threshold:.2f}")
save_show("01_confusion_matrix")

# 6.2 ROC Curve
plt.figure(figsize=(6, 5))
for label, p in [("Gradient Boosting", test_proba), ("Logistic Regression", base_test_proba)]:
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random Guessing")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (test)")
plt.legend()
save_show("02_roc_curve")

# 6.3 Precision-Recall Curve
plt.figure(figsize=(6, 5))
for label, p in [("Gradient Boosting", test_proba), ("Logistic Regression", base_test_proba)]:
    prec, rec, _ = precision_recall_curve(y_test, p)
    plt.plot(rec, prec, label=f"{label} (AP={average_precision_score(y_test, p):.3f})")
plt.axhline(y_test.mean(), color="k", linestyle="--", label="Churn Rate (Random Baseline)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (test)")
plt.legend()
save_show("03_precision_recall_curve")

# 6.4 Distribution of Predicted Probabilities
plt.figure(figsize=(7, 4))
sns.histplot(x=test_proba, hue=y_test.map({0: "Stayed", 1: "Churned"}), bins=30,
             stat="density", common_norm=False, element="step")
plt.axvline(threshold, color="k", linestyle="--", label="Threshold")
plt.xlabel("Predicted Churn Probability")
plt.title("Churn Probability Distribution by Class (test)")
save_show("04_probability_distribution")

# 6.5 Feature Importance (permutation importance on validation)
imp = permutation_importance(model, X_val, y_val, scoring="roc_auc",
                             n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
imp_df = (pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean,
                        "std": imp.importances_std})
          .sort_values("importance", ascending=False))
print("\nTop 10 Most Important Features (ROC-AUC decrease after shuffling):")
print(imp_df.head(10).round(4).to_string(index=False))

top = imp_df.head(15).iloc[::-1]
plt.figure(figsize=(7, 6))
plt.barh(top["feature"], top["importance"], xerr=top["std"], color="steelblue")
plt.xlabel("Decrease in ROC-AUC")
plt.title("Feature Importance (Permutation Importance, validation)")
save_show("05_feature_importance")

# 6.6 Lift: What proportion of churned customers can be identified
# by contacting the top N% of customers with the highest predicted risk?
order = np.argsort(-test_proba)
y_sorted = y_test.values[order]
share = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
captured = np.cumsum(y_sorted) / y_sorted.sum()
plt.figure(figsize=(6, 5))
plt.plot(share, captured, label="Model")
plt.plot([0, 1], [0, 1], "k--", label="Random Selection")
plt.xlabel("Proportion of Customers Selected by Risk")
plt.ylabel("Proportion of Churned Customers Identified")
plt.title("Cumulative Gains Curve (test)")
plt.legend()
save_show("06_cumulative_gain")
top20 = captured[int(0.2 * len(captured)) - 1]
print(f"\nBy selecting the 20% of customers with the highest churn risk, we identify {top20:.0%} of all churned customers.")

# ------------------------------------------------------------------
# 7. MODEL SAVING
# ------------------------------------------------------------------

joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns)}, MODEL_PATH)
print("\nModel saved to:", MODEL_PATH)
print("Plots saved to:", PLOTS_DIR)
