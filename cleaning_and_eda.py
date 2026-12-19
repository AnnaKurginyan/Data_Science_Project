"""
Очистка данных + EDA для датасета churn_dataset.csv
Запуск: python cleaning_and_eda.py   (CSV должен лежать рядом со скриптом)
Нужны: pandas, numpy, matplotlib, seaborn, scikit-learn
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ============================ НАСТРОЙКИ ============================
# Папка, рядом с которой лежит скрипт (в Jupyter/Colab - текущая рабочая папка)
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CSV_PATH = os.path.join(BASE_DIR, "churn_dataset.csv")
MISSING_STRATEGY = "drop"   # "drop" - удалить строки с пропусками, "zero" - заполнить нулями
SCALER = "standard"         # "standard" (среднее 0, std 1) или "minmax" (от 0 до 1)
SHOW_PLOTS = False          # False - только сохранять графики в файлы; True - ещё и открывать окна
                            # (при True каждое окно нужно закрыть, чтобы скрипт пошёл дальше)
PLOTS_DIR = os.path.join(BASE_DIR, "eda_plots")     # сюда сохранятся графики
OUT_PATH = os.path.join(BASE_DIR, "churn_clean.csv")
PREP_PATH = os.path.join(BASE_DIR, "preprocessing.joblib")   # параметры обработки (нужны для предсказаний)
# ===================================================================

os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_show(name):
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{name}.png", dpi=120)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ------------------------------------------------------------------
# 1. ЗАГРУЗКА И ПЕРВЫЙ ВЗГЛЯД
# ------------------------------------------------------------------
# "None" в internet_service - это настоящая категория (нет интернета), а не пропуск,
# поэтому отключаем автоматическое распознавание "None" как NaN
df = pd.read_csv(CSV_PATH, keep_default_na=False, na_values=[""])
print("Размер:", df.shape)
print("\nТипы данных:\n", df.dtypes)
print("\nПервые строки:\n", df.head())
print("\nПропуски по колонкам:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nДубликаты:", df.duplicated().sum())
print("\nОписательная статистика:\n", df.describe().T)

# График пропусков
miss = df.isna().sum()
miss = miss[miss > 0]
if not miss.empty:
    miss.sort_values().plot(kind="barh", color="tomato", figsize=(6, 3))
    plt.title("Количество пропусков")
    save_show("01_missing_values")

# ------------------------------------------------------------------
# 2. ОЧИСТКА
# ------------------------------------------------------------------
df = df.drop_duplicates()
df = df.drop(columns=["customer_id"])           # идентификатор модели не нужен

# 2.1 Единый регистр в текстовых колонках (male/Male -> Male)
df["gender"] = df["gender"].str.strip().str.capitalize()

# 2.2 Выбросы: обрезаем по правилу IQR (значения за границами заменяются на границу)
CLIP_BOUNDS = {}   # запоминаем границы, чтобы применять их к новым клиентам

def clip_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    CLIP_BOUNDS[s.name] = (float(low), float(high))
    return s.clip(low, high)

# Боксплоты до обработки выбросов
num_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
            "support_calls", "late_payments", "data_usage_gb"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, col in zip(axes.ravel(), num_cols):
    sns.boxplot(y=df[col], ax=ax, color="skyblue")
    ax.set_title(col)
axes.ravel()[-1].axis("off")
plt.suptitle("Боксплоты ДО обработки выбросов")
save_show("02_boxplots_before")

for col in ["monthly_charges", "total_charges", "data_usage_gb"]:
    df[col] = clip_iqr(df[col])

# 2.3 Пропуски
cat_cols_with_na = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].isna().any()]
if MISSING_STRATEGY == "drop":
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"\nУдалено строк с пропусками: {before - len(df)} ({(before - len(df)) / before:.1%})")
elif MISSING_STRATEGY == "zero":
    # числа -> 0, категории -> "Unknown" (ноль для текста не имеет смысла)
    num_na = df.select_dtypes(include="number").columns
    df[num_na] = df[num_na].fillna(0)
    df[cat_cols_with_na] = df[cat_cols_with_na].fillna("Unknown")
else:
    raise ValueError("MISSING_STRATEGY должен быть 'drop' или 'zero'")

print("Пропусков после очистки:", df.isna().sum().sum())
df["age"] = df["age"].astype(int)

# ------------------------------------------------------------------
# 3. EDA (на очищенных данных, ещё до масштабирования - оси читаемые)
# ------------------------------------------------------------------
print("\nДоля оттока:\n", df["churn"].value_counts(normalize=True))

# 3.1 Баланс классов
plt.figure(figsize=(4, 4))
sns.countplot(x="churn", data=df, palette="Set2", hue="churn", legend=False)
plt.title("Баланс классов (0 - остался, 1 - ушёл)")
save_show("03_class_balance")

# 3.2 Распределения числовых признаков
df[num_cols].hist(bins=30, figsize=(14, 8), color="steelblue", edgecolor="white")
plt.suptitle("Распределения числовых признаков")
save_show("04_numeric_distributions")

# 3.3 Числовые признаки в разрезе оттока
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), num_cols):
    sns.kdeplot(data=df, x=col, hue="churn", common_norm=False, fill=True, ax=ax)
    ax.set_title(col)
axes.ravel()[-1].axis("off")
plt.suptitle("Распределения признаков: ушли vs остались")
save_show("05_numeric_by_churn")

# 3.4 Категориальные признаки: доля оттока по категориям
cat_cols = ["gender", "region", "contract_type", "internet_service",
            "tech_support", "paperless_billing", "payment_method"]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), cat_cols):
    rate = df.groupby(col)["churn"].mean().sort_values()
    sns.barplot(x=rate.values, y=rate.index, ax=ax, color="salmon")
    ax.set_title(f"Доля оттока по: {col}")
    ax.set_xlabel("churn rate")
    ax.set_ylabel("")
axes.ravel()[-1].axis("off")
save_show("06_churn_rate_by_category")

# 3.5 Отток по стажу (бины)
df["tenure_bin"] = pd.cut(df["tenure_months"], [0, 6, 12, 24, 48, 72])
df.groupby("tenure_bin", observed=True)["churn"].mean().plot(kind="bar", color="mediumpurple", figsize=(6, 4))
plt.title("Доля оттока по стажу клиента (мес.)")
plt.ylabel("churn rate")
plt.xticks(rotation=0)
save_show("07_churn_by_tenure")
df = df.drop(columns="tenure_bin")

# ------------------------------------------------------------------
# 4. КОДИРОВАНИЕ КАТЕГОРИЙ В ЧИСЛА
# ------------------------------------------------------------------
# 4.1 Бинарные признаки -> 0/1
binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
for col in ["gender", "tech_support", "paperless_billing"]:
    df[col] = df[col].map(binary_map)

# 4.2 Остальные категории -> one-hot (отдельная 0/1 колонка на каждую категорию)
df = pd.get_dummies(df, columns=["region", "contract_type", "internet_service", "payment_method"],
                    dtype=int)

# ------------------------------------------------------------------
# 5. НОРМАЛИЗАЦИЯ ЧИСЛОВЫХ ПРИЗНАКОВ
# ------------------------------------------------------------------
# Сначала сохраняем корреляции на немасштабированных данных (масштабирование их не меняет,
# но так проще читать), затем масштабируем только непрерывные колонки.
plt.figure(figsize=(14, 11))
sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=False, linewidths=.3)
plt.title("Матрица корреляций (все признаки в числовом виде)")
save_show("08_correlation_heatmap")

corr_target = df.corr()["churn"].drop("churn").sort_values()
plt.figure(figsize=(7, 8))
corr_target.plot(kind="barh", color=np.where(corr_target > 0, "tomato", "seagreen"))
plt.title("Корреляция признаков с churn")
save_show("09_correlation_with_target")
print("\nТоп-5 положительных корреляций с churn:\n", corr_target.tail(5))
print("\nТоп-5 отрицательных корреляций с churn:\n", corr_target.head(5))

scale_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
              "support_calls", "late_payments", "data_usage_gb"]
scaler = StandardScaler() if SCALER == "standard" else MinMaxScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# ------------------------------------------------------------------
# 6. СОХРАНЕНИЕ
# ------------------------------------------------------------------
df.to_csv(OUT_PATH, index=False)
joblib.dump({"scaler": scaler, "scale_cols": scale_cols, "clip_bounds": CLIP_BOUNDS,
             "binary_map": binary_map}, PREP_PATH)
print(f"\nГотово! Итоговая таблица: {df.shape}")
print("Таблица сохранена:", OUT_PATH)
print("Графики сохранены в:", PLOTS_DIR)
print("Параметры обработки сохранены:", PREP_PATH)
print("Все колонки числовые:", all(np.issubdtype(t, np.number) for t in df.dtypes))
print(df.head())

# Дальше: X = df.drop(columns="churn"); y = df["churn"]