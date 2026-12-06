# 💎 High-Value Customer Next Month — Classification

**Supervised Learning Assignment · Tuwaiq Academy — AI Model Building & Development Bootcamp**
**Author:** Hattan Almudhi

Predict **which customers will be high-value next month**, compare **7 classification algorithms**, and pick the best one.

---

## 1. Problem Statement

The marketing team has a limited budget for VIP offers and wants to send them to customers who will spend the most next month.

| | |
|---|---|
| Problem type | Supervised **binary classification** |
| Prediction moment | end of **2026-09-30** |
| Target (y) | `high_value = 1` if **October 2026 net spend ≥ 250 SAR** (median of the training customers), else `0` |
| Why the median? | balanced classes, "above vs below the typical customer", learned from training data only |
| Why not "will they buy?" | 88 % of customers buy in October → very imbalanced and less useful for VIP targeting |

## 2. Dataset Description

Two raw files from the bootcamp (Unit 3 · Day 5). The modelling table is built from scratch.

| File | Rows | 1 row = | Content |
|---|---|---|---|
| `data/customer_profiles_challenge.csv` | 420 | customer | city, loyalty tier, age, household size, income, join date, channel, opt-in |
| `data/customer_transactions_challenge.csv` | 4,887 | order | date, channel, category, quantity, subtotal, discount, shipping, refund, status, payment, promo |

Joined on `customer_id` (one customer → many orders). Period: June → October 2026.

## 3. EDA — key findings

* Duplicate orders, "twin" transaction IDs, 3 date formats and missing dates.
* The same label written many ways — 18 spellings for 6 cities.
* Impossible values: ages −3 and 145, households of 0 and 18, negative and 22,000-SAR subtotals.
* High-value customers already spend more, have bigger baskets and bought more recently — but the groups **overlap** a lot.
* Money columns are strongly right-skewed → `log1p` transform.

![Features by class](images/features_by_class.png)
![Log transform](images/log_transform.png)

## 4. Data Preprocessing

| Step | Decision |
|---|---|
| Duplicates | drop exact copies; for twin IDs keep the lower shipping fee |
| Dates | parse each pattern with its own format; drop orders with no date |
| Labels | strip + title case; `Al Madinah` → `Madinah` |
| Impossible sales | remove negative, free-but-delivered and > 10,000-SAR orders |
| Net order spend | `items − discount + shipping − refund`, never below 0; cancelled = 0 |
| Impossible ages / households | set to missing → **median of the training set** |
| Scaling / encoding | `log1p` + `StandardScaler` for money, `StandardScaler` for other numbers, one-hot for `city` and `preferred_channel` — all inside a `Pipeline` |

![Class balance](images/class_balance.png)

## 5. Feature Engineering

Many orders → **one row per customer**, using orders **≤ 2026-09-30 only**.

| Group | Features |
|---|---|
| RFM | `days_since_last_order`, `paid_orders`, `total_spend` |
| Basket | `basket_mean`, `basket_median`, `basket_max`, `basket_std`, `items_per_order` |
| Promotions | `discount_share`, `promo_share` |
| After-sale | `return_share`, `cancel_share` |
| Variety | `n_categories`, `app_share` |
| Time windows | `spend_last_30d`, `spend_prev_30d`, `orders_last_30d` |
| Ratio | `recent_share` (last-30-days spend ÷ total spend) |
| Profile | `loyalty_level`, `age`, `household_size`, `annual_income_sar`, `tenure_days`, `marketing_opt_in`, `city`, `preferred_channel` |
| Transform | `log1p` on the 8 money columns |

**Leakage removed:** `app_sessions_30d` (its window overlaps October) and `support_tickets_90d` (unknown window).

## 6. Model Implementation

80 / 20 split (`random_state = 42`). Every model is a `Pipeline(preprocessing → model)` tuned with **GridSearchCV (stratified 5-fold, F1)**.

| Model | Tuned hyperparameters | Best values |
|---|---|---|
| Logistic Regression | `C` | 0.01 |
| KNN Classifier | `n_neighbors`, `weights` | 45, uniform |
| Decision Tree | `max_depth`, `min_samples_leaf` | 3, 20 |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` | 5, 10, 0.5 |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` | 200, 0.1, 1 |
| SVC (RBF) | `C`, `gamma` | 1, 0.003 |
| Naive Bayes (Gaussian) | `var_smoothing` | 0.1 |

## 7. Model Comparison & Evaluation Results

CV = stratified 5-fold × 3 repeats on the training set · Test = 84 unseen customers.

| Model | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Naive Bayes** 🏆 | **0.672** | **0.702** | **0.619** | 0.743 | **0.675** | **0.780** |
| Random Forest | 0.670 | 0.643 | 0.558 | 0.686 | 0.615 | 0.738 |
| SVC | 0.664 | 0.679 | 0.600 | 0.686 | 0.640 | 0.753 |
| Logistic Regression | 0.660 | 0.679 | 0.600 | 0.686 | 0.640 | 0.760 |
| Gradient Boosting | 0.659 | 0.655 | 0.575 | 0.657 | 0.613 | 0.725 |
| KNN Classifier | 0.650 | 0.667 | 0.581 | 0.714 | 0.641 | 0.749 |
| Decision Tree | 0.631 | 0.643 | 0.549 | **0.800** | 0.651 | 0.748 |
| Baseline (majority class) | — | 0.583 | — | — | 0.000 | 0.500 |

![Model comparison](images/model_comparison.png)
![Confusion matrices](images/confusion_matrices.png)
![ROC curves](images/roc_curves.png)

## 8. Best Model — Gaussian Naive Bayes

**Highest F1 in repeated cross-validation, and best Accuracy, Precision, F1 and ROC-AUC on the test set.**
It found **26 of 35** high-value customers, and **62 %** of the customers it flags are truly high-value (random = 42 %).

1. **Simple model for small data:** only a mean and variance per feature per class → low variance with 336 training customers.
2. **The log transform fits its assumption:** after `log1p`, money features are close to the bell shape Gaussian NB expects.
3. **Many weak signals added together:** basket size, recency, recent spend, returns and cancellations each add a little evidence.

Notes: the race is close (Random Forest 0.670 CV F1). Gradient Boosting looked best during tuning (0.697) but dropped to 0.659 in repeated CV — single-split tuning scores can be optimistic.

![Feature importance](images/best_model_feature_importance.png)

## 9. Conclusion

* The **simplest model won** because the data is small and the features were prepared well.
* **Past behaviour** (basket size, recency, last-30-days spend) drives the prediction; demographics add little.
* Accuracy alone hides the business cost — precision, recall and the confusion matrix show missed VIPs vs wasted offers.
* Next steps: more months of history, a threshold tuned to the marketing budget, probability calibration.

---

## Repository Structure

```
high-value-customer-classification/
├── data/                 raw CSV files (unchanged)
├── notebooks/
│   └── high_value_customer_classification.ipynb   full project, executed with outputs
├── src/
│   └── data_pipeline.py  cleaning, net-spend rule, features (commented)
├── images/               charts used in this README
├── results/
│   └── classification_results.csv
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/high_value_customer_classification.ipynb
```
