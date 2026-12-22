# Customer Churn Prediction

An end-to-end data science project: predicting which telecom customers are likely to leave (churn). The project covers data cleaning, preprocessing, exploratory data analysis (EDA), model training and evaluation, and a ready-to-use script that returns a churn probability for a new customer.

> **Note:** the dataset is **synthetic** (generated with realistic relationships and added noise). It contains no real customer data, so the results illustrate the workflow and should not be applied to real customers.


## Problem

Winning a new customer usually costs more than keeping an existing one. If a company can identify customers who are about to leave, it can contact them first (for example, with an offer for a longer contract).

**Task:** binary classification. Predict `churn` (1 = the customer left, 0 = the customer stayed) and output the **probability of leaving**, so customers can be ranked by risk.

## Dataset

`churn_dataset.csv`: 5,000 customers, 16 columns. About 37% of customers churn.

| Column | Type | Description |
|---|---|---|
| `customer_id` | ID | Unique customer ID (dropped before modeling) |
| `age` | numeric | Customer age |
| `gender` | categorical | Male / Female |
| `region` | categorical | Центр, Север, Юг, Восток, Запад |
| `contract_type` | categorical | Month-to-month, One year, Two year |
| `tenure_months` | numeric | Months with the company |
| `internet_service` | categorical | Fiber, DSL, None |
| `tech_support` | binary | Yes / No |
| `paperless_billing` | binary | Yes / No |
| `payment_method` | categorical | Card, Bank transfer, Electronic check, Cash |
| `monthly_charges` | numeric | Monthly payment |
| `total_charges` | numeric | Total amount paid |
| `support_calls` | numeric | Number of calls to support |
| `late_payments` | numeric | Number of late payments |
| `data_usage_gb` | numeric | Monthly data usage |
| `churn` | **target** | 1 = left, 0 = stayed |

The data is intentionally slightly "dirty" to practice cleaning:

- missing values in `age` (2%), `region` (1%), `total_charges` (1.5%) and `data_usage_gb` (3%);
- 15 outliers in `monthly_charges`;
- inconsistent letter case in `gender` (`male` vs `Male`).

## Project Workflow

1. **Data collection:** synthetic dataset of 5,000 customers.
2. **Data cleaning** (`cleaning_and_eda.py`):
   - drop `customer_id` and duplicates;
   - unify text case in `gender`;
   - cap outliers with the IQR rule;
   - handle missing values: rows are dropped (364 rows, 7.3%, leaving 4,636) or filled with 0, depending on the `MISSING_STRATEGY` setting.
3. **EDA and visualization:** class balance, distributions, distributions by churn, churn rate by category and tenure, correlation heatmap. Plots are saved to `eda_plots/`.
4. **Preprocessing:**
   - binary features to 0/1;
   - one-hot encoding for `region`, `contract_type`, `internet_service`, `payment_method`;
   - standard scaling of numeric features (`SCALER = "minmax"` is also available).
   - Result: `churn_clean.csv` with 25 numeric features plus the target. The scaler and outlier limits are saved to `preprocessing.joblib`.
5. **Data split** (`churn_model.py`): train / validation / test = 60 / 20 / 20 (2,781 / 927 / 928 rows), stratified by `churn`.
6. **Modeling and evaluation:** hyperparameters and the decision threshold are chosen on the validation set. The test set is used once for the final evaluation.
7. **Deployment:** the trained model, threshold and preprocessing are saved, and `predict_churn.py` scores new customers.

## Models and Evaluation

| Model | Role | Why |
|---|---|---|
| Logistic Regression | Baseline | Simple, fast, interpretable |
| Gradient Boosting (`HistGradientBoostingClassifier`) | Main model | Strong on tabular data, captures non-linear effects. 16 hyperparameter combinations compared on the validation set |

**Metrics:** ROC-AUC (how well customers are ranked by risk), recall (share of leaving customers found), precision (share of correct alerts), F1 (balance of the two), plus the confusion matrix, ROC and precision-recall curves. Accuracy alone is not enough because the classes are imbalanced (37% churn).

**Threshold:** instead of the default 0.5, the threshold that maximizes F1 on the validation set is used (0.33). This catches more leaving customers at the cost of more false alarms.

**Feature importance** is computed with permutation importance on the validation set.

## Results

Test set (928 customers, threshold 0.33):

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.792 | 0.78 | 0.58 | 0.67 |
| Gradient Boosting | 0.789 | 0.81 | 0.56 | 0.66 |

- The model finds about **81%** of the customers who leave.
- Taking the **20% of customers with the highest predicted risk** captures about **40%** of all churners.
- There is no strong overfitting: train ROC-AUC is about 0.80 and test ROC-AUC is 0.79.
- The simple logistic regression performs as well as gradient boosting. This is expected here, because the synthetic data was generated with near-linear relationships. On real data with more complex interactions, boosting is likely to gain more.
- **Main churn drivers:** month-to-month contract, short tenure, many support calls, high monthly charges, Fiber internet and late payments. Two-year contracts and tech support reduce churn.

<p align="center">
  <img src="model_plots/02_roc_curve.png" width="45%" alt="ROC curve">
  <img src="model_plots/05_feature_importance.png" width="45%" alt="Feature importance">
</p>

## Project Structure

```
.
├── churn_dataset.csv        # raw synthetic data
├── cleaning_and_eda.py      # cleaning, preprocessing, EDA
├── churn_model.py           # split, training, tuning, evaluation
├── predict_churn.py         # predictions for new customers
├── churn_clean.csv          # (generated) cleaned, encoded, scaled data
├── preprocessing.joblib     # (generated) scaler, outlier limits, encodings
├── churn_model.joblib       # (generated) trained model, threshold, columns
├── eda_plots/               # (generated) EDA figures
└── model_plots/             # (generated) evaluation figures
```
