"""
Предсказание оттока клиентов (churn): обучение, подбор параметров и оценка модели.

Основная модель: градиентный бустинг (HistGradientBoostingClassifier)
Базовая модель для сравнения: логистическая регрессия

Запуск: python churn_model.py
Файл churn_clean.csv (результат cleaning_and_eda.py) должен лежать рядом со скриптом.
Нужны: pandas, numpy, matplotlib, seaborn, scikit-learn, joblib
"""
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

# ============================ НАСТРОЙКИ ============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(BASE_DIR, "churn_clean.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "model_plots")
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.joblib")
TARGET = "churn"
RANDOM_STATE = 42
SHOW_PLOTS = False   # True - дополнительно открывать окна с графиками (их нужно закрывать)
# ===================================================================

os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_show(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, f"{name}.png"), dpi=120)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def best_threshold(y_true, proba):
    """Порог вероятности, максимизирующий F1 (подбирается ТОЛЬКО на validation)."""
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
# 1. ЗАГРУЗКА И РАЗДЕЛЕНИЕ НА TRAIN / VALIDATION / TEST (60 / 20 / 20)
# ------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=TARGET)
y = df[TARGET]
print("Данные:", X.shape, "| доля оттока:", round(y.mean(), 3))

# Сначала отделяем test (20%), потом из оставшегося - validation (25% от 80% = 20% от всего).
# stratify=y сохраняет долю оттока одинаковой во всех трёх выборках.
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RANDOM_STATE)

for name, part in [("train", y_train), ("validation", y_val), ("test", y_test)]:
    print(f"{name:<11}: {len(part):>5} строк, доля оттока {part.mean():.3f}")

# ------------------------------------------------------------------
# 2. БАЗОВАЯ МОДЕЛЬ: ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ
# ------------------------------------------------------------------
# Скейлер внутри pipeline обучается только на train, поэтому утечки данных нет.
baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
baseline.fit(X_train, y_train)
base_val_proba = baseline.predict_proba(X_val)[:, 1]
print("\n[Baseline] ROC-AUC на validation:", round(roc_auc_score(y_val, base_val_proba), 4))

# ------------------------------------------------------------------
# 3. ПОДБОР ГИПЕРПАРАМЕТРОВ БУСТИНГА ПО VALIDATION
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
print("\nТоп-5 комбинаций параметров (по ROC-AUC на validation):")
print(results.head(5).to_string(index=False))

best_params = results.iloc[0].drop("val_roc_auc").to_dict()
best_params["max_depth"] = int(best_params["max_depth"])
best_params["max_iter"] = int(best_params["max_iter"])
best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
print("\nЛучшие параметры:", best_params)

model = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **best_params)
model.fit(X_train, y_train)

# ------------------------------------------------------------------
# 4. ПОДБОР ПОРОГА КЛАССИФИКАЦИИ (по validation)
# ------------------------------------------------------------------
val_proba = model.predict_proba(X_val)[:, 1]
threshold = best_threshold(y_val, val_proba)
base_threshold = best_threshold(y_val, base_val_proba)
print(f"\nПорог для бустинга (макс. F1 на validation): {threshold:.2f}")

# ------------------------------------------------------------------
# 5. ОЦЕНКА: TRAIN vs VALIDATION vs TEST
# ------------------------------------------------------------------
train_proba = model.predict_proba(X_train)[:, 1]
test_proba = model.predict_proba(X_test)[:, 1]
base_test_proba = baseline.predict_proba(X_test)[:, 1]

summary = pd.DataFrame({
    "train": evaluate(y_train, train_proba, threshold),
    "validation": evaluate(y_val, val_proba, threshold),
    "test": evaluate(y_test, test_proba, threshold),
}).T.round(4)
print("\n=== Бустинг: метрики по выборкам ===")
print(summary)
print("\n(Если train заметно лучше validation/test - модель переобучена.)")

print("\n=== Сравнение моделей на TEST ===")
compare = pd.DataFrame({
    "Логистическая регрессия": evaluate(y_test, base_test_proba, base_threshold),
    "Градиентный бустинг": evaluate(y_test, test_proba, threshold),
}).T.round(4)
print(compare)

test_pred = (test_proba >= threshold).astype(int)
print("\n=== Отчёт классификации (test, бустинг) ===")
print(classification_report(y_test, test_pred, target_names=["остался (0)", "ушёл (1)"]))

# ------------------------------------------------------------------
# 6. ГРАФИКИ
# ------------------------------------------------------------------
# 6.1 Confusion matrix
cm = confusion_matrix(y_test, test_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["остался", "ушёл"], yticklabels=["остался", "ушёл"])
plt.xlabel("Предсказание")
plt.ylabel("Факт")
plt.title(f"Confusion matrix (test), порог {threshold:.2f}")
save_show("01_confusion_matrix")

# 6.2 ROC-кривая
plt.figure(figsize=(6, 5))
for label, p in [("Бустинг", test_proba), ("Логистическая регрессия", base_test_proba)]:
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Случайное угадывание")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-кривая (test)")
plt.legend()
save_show("02_roc_curve")

# 6.3 Precision-Recall кривая
plt.figure(figsize=(6, 5))
for label, p in [("Бустинг", test_proba), ("Логистическая регрессия", base_test_proba)]:
    prec, rec, _ = precision_recall_curve(y_test, p)
    plt.plot(rec, prec, label=f"{label} (AP={average_precision_score(y_test, p):.3f})")
plt.axhline(y_test.mean(), color="k", linestyle="--", label="Доля оттока (случайно)")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall кривая (test)")
plt.legend()
save_show("03_precision_recall_curve")

# 6.4 Распределение предсказанных вероятностей
plt.figure(figsize=(7, 4))
sns.histplot(x=test_proba, hue=y_test.map({0: "остался", 1: "ушёл"}), bins=30,
             stat="density", common_norm=False, element="step")
plt.axvline(threshold, color="k", linestyle="--", label="порог")
plt.xlabel("Предсказанная вероятность ухода")
plt.title("Вероятности ухода по классам (test)")
save_show("04_probability_distribution")

# 6.5 Важность признаков (permutation importance на validation)
imp = permutation_importance(model, X_val, y_val, scoring="roc_auc",
                             n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
imp_df = (pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean,
                        "std": imp.importances_std})
          .sort_values("importance", ascending=False))
print("\nТоп-10 важных признаков (падение ROC-AUC при перемешивании):")
print(imp_df.head(10).round(4).to_string(index=False))

top = imp_df.head(15).iloc[::-1]
plt.figure(figsize=(7, 6))
plt.barh(top["feature"], top["importance"], xerr=top["std"], color="steelblue")
plt.xlabel("Падение ROC-AUC")
plt.title("Важность признаков (permutation importance, validation)")
save_show("05_feature_importance")

# 6.6 Lift: какую долю уходящих клиентов ловим, если обзвонить топ-N% по риску
order = np.argsort(-test_proba)
y_sorted = y_test.values[order]
share = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
captured = np.cumsum(y_sorted) / y_sorted.sum()
plt.figure(figsize=(6, 5))
plt.plot(share, captured, label="Модель")
plt.plot([0, 1], [0, 1], "k--", label="Случайный выбор")
plt.xlabel("Доля клиентов, отобранных по риску")
plt.ylabel("Доля пойманных уходящих клиентов")
plt.title("Кривая накопленного выигрыша (test)")
plt.legend()
save_show("06_cumulative_gain")
top20 = captured[int(0.2 * len(captured)) - 1]
print(f"\nЕсли взять 20% клиентов с самым высоким риском, поймаем {top20:.0%} всех уходящих.")

# ------------------------------------------------------------------
# 7. СОХРАНЕНИЕ МОДЕЛИ
# ------------------------------------------------------------------
joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns)}, MODEL_PATH)
print("\nМодель сохранена:", MODEL_PATH)
print("Графики сохранены в:", PLOTS_DIR)
