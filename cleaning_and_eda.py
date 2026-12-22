import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CSV_PATH = os.path.join(BASE_DIR, "churn_dataset.csv")
MISSING_STRATEGY = "drop"   # "drop" - delete rows with missing values, "zero" - fill with 0
SCALER = "standard"         # "standard" (avg 0, std 1) or "minmax" (from 0 to 1)
SHOW_PLOTS = False          # False - only save plots in files; True - open them as well
PLOTS_DIR = os.path.join(BASE_DIR, "eda_plots")     # where plots ae saved
OUT_PATH = os.path.join(BASE_DIR, "churn_clean.csv")
PREP_PATH = os.path.join(BASE_DIR, "preprocessing.joblib")   # prepocessing parametres, needed for predictions
# ===================================================================

os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def save_show(name):
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{name}.png", dpi=120)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# downloading and first analysis
df = pd.read_csv(CSV_PATH, keep_default_na=False, na_values=[""])
print("Размер:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissings in columns:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDuplicates:", df.duplicated().sum())
print("\nDescriptive statistics:\n", df.describe().T)


# CLEANING
df = df.drop_duplicates()
df = df.drop(columns=["customer_id"])          

# all words have the same register (male/Male -> Male)
df["gender"] = df["gender"].str.strip().str.capitalize()

# 2.2 Выбросы: обрезаем по правилу IQR (значения за границами заменяются на границу)
CLIP_BOUNDS = {}   # запоминаем границы, чтобы применять их к новым клиентам

def clip_iqr(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    CLIP_BOUNDS[s.name] = (float(low), float(high))
    return s.clip(low, high)


num_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
            "support_calls", "late_payments", "data_usage_gb"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, col in zip(axes.ravel(), num_cols):
    sns.boxplot(y=df[col], ax=ax, color="skyblue")
    ax.set_title(col)
axes.ravel()[-1].axis("off")
plt.suptitle("Boxplots before outliers processing")
save_show("02_boxplots_before")

for col in ["monthly_charges", "total_charges", "data_usage_gb"]:
    df[col] = clip_iqr(df[col])



# MISSINGS
cat_cols_with_na = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].isna().any()]
if MISSING_STRATEGY == "drop":
    before = len(df)
    df = df.dropna().reset_index(drop=True)
elif MISSING_STRATEGY == "zero":
    # numbers -> 0, categories -> "Unknown" 
    num_na = df.select_dtypes(include="number").columns
    df[num_na] = df[num_na].fillna(0)
    df[cat_cols_with_na] = df[cat_cols_with_na].fillna("Unknown")
else:
    raise ValueError("MISSING_STRATEGY must be 'drop' or 'zero'")

df["age"] = df["age"].astype(int)



# EDA (cleaned data)
print("\nChurned:\n", df["churn"].value_counts(normalize=True))

# Classes 
plt.figure(figsize=(4, 4))
sns.countplot(x="churn", data=df, palette="Set2", hue="churn", legend=False)
plt.title("0 - stayed, 1 - churned")
save_show("03_class_balance")

# Distributions of numerical features
df[num_cols].hist(bins=30, figsize=(14, 8), color="steelblue", edgecolor="white")
plt.suptitle("Distributions of numerical features")
save_show("04_numeric_distributions")

# Numerical features in terms of churn
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), num_cols):
    sns.kdeplot(data=df, x=col, hue="churn", common_norm=False, fill=True, ax=ax)
    ax.set_title(col)
axes.ravel()[-1].axis("off")
plt.suptitle("Distributions of features: churned VS stayed")
save_show("05_numeric_by_churn")

# 3.4 Categorical features
cat_cols = ["gender", "region", "contract_type", "internet_service",
            "tech_support", "paperless_billing", "payment_method"]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.ravel(), cat_cols):
    rate = df.groupby(col)["churn"].mean().sort_values()
    sns.barplot(x=rate.values, y=rate.index, ax=ax, color="salmon")
    ax.set_title(f"Churn rate for: {col}")
    ax.set_xlabel("churn rate")
    ax.set_ylabel("")
axes.ravel()[-1].axis("off")
save_show("06_churn_rate_by_category")

# 3.5 Churn rate by customer tenure
df["tenure_bin"] = pd.cut(df["tenure_months"], [0, 6, 12, 24, 48, 72])
df.groupby("tenure_bin", observed=True)["churn"].mean().plot(kind="bar", color="mediumpurple", figsize=(6, 4))
plt.title("Churn rate by customer tenure (months)")
plt.ylabel("churn rate")
plt.xticks(rotation=0)
save_show("07_churn_by_tenure")
df = df.drop(columns="tenure_bin")

# ENCODING CATEGORIES INTO NUMBERS

# Binar features -> 0/1
binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
for col in ["gender", "tech_support", "paperless_billing"]:
    df[col] = df[col].map(binary_map)

# 4.2 Rest categories -> one-hot (отдельная 0/1 колонка на каждую категорию)
df = pd.get_dummies(df, columns=["region", "contract_type", "internet_service", "payment_method"],
                    dtype=int)



# 5. Normalization of numerical features
plt.figure(figsize=(14, 11))
sns.heatmap(df.corr(), cmap="coolwarm", center=0, annot=False, linewidths=.3)
plt.title("Correlation matrix")
save_show("08_correlation_heatmap")

corr_target = df.corr()["churn"].drop("churn").sort_values()
plt.figure(figsize=(7, 8))
corr_target.plot(kind="barh", color=np.where(corr_target > 0, "tomato", "seagreen"))
plt.title("Features correlation with churn")
save_show("09_correlation_with_target")

scale_cols = ["age", "tenure_months", "monthly_charges", "total_charges",
              "support_calls", "late_payments", "data_usage_gb"]
scaler = StandardScaler() if SCALER == "standard" else MinMaxScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# SAVING
df.to_csv(OUT_PATH, index=False)
joblib.dump({"scaler": scaler, "scale_cols": scale_cols, "clip_bounds": CLIP_BOUNDS,
             "binary_map": binary_map}, PREP_PATH)
print(f"\nDone! Final table: {df.shape}")
print(df.head())
