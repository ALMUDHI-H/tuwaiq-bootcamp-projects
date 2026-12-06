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
| Scaling | `log1p` + `StandardScaler` for money columns, `StandardScaler` for the rest — inside a `Pipeline` |

![Class balance](images/class_balance.png)

## 5. Feature Engineering

Many orders → **one row per customer**, using orders **≤ 2026-09-30 only** → 26 candidate features.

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
| Transform | `log1p` on the 7 money columns |

**Leakage removed:** `app_sessions_30d` (its window overlaps October) and `support_tickets_90d` (unknown window).

**Feature selection (26 → 16):** the 16 core features gave a higher cross-validated ROC-AUC for every model and an equal or higher F1.

| Model | CV F1 (26 → 16) | CV ROC-AUC (26 → 16) |
|---|---|---|
| Random Forest | 0.659 → **0.679** | 0.737 → **0.741** |
| Logistic Regression | 0.649 → **0.661** | 0.737 → **0.753** |
| KNN | 0.648 → **0.649** | 0.729 → **0.733** |

## 6. Model Implementation

80 / 20 split (`random_state = 42`). Every model is a `Pipeline(preprocessing → model)` tuned with **GridSearchCV (stratified 5-fold, F1)**.

| Model | Tuned hyperparameters | Best values |
|---|---|---|
| Logistic Regression | `C` | 0.01 |
| KNN Classifier | `n_neighbors`, `weights` | 161, uniform |
| Decision Tree | `max_depth`, `min_samples_leaf` | 3, 40 |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` | 5, 20, 0.5 |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` | 300, 0.01, 1 |
| SVC (RBF) | `C`, `gamma` | 3, 0.001 |
| Naive Bayes (Gaussian) | `var_smoothing` | 3 |

## 7. Model Comparison & Evaluation Results

CV = stratified 5-fold × 3 repeats on the training set · Test = 84 unseen customers.

| Model | CV F1 | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.683** | 0.746 | 0.631 | 0.545 | 0.686 | 0.608 | 0.749 |
| **KNN Classifier** 🏆 | 0.682 | 0.750 | 0.679 | **0.600** | 0.686 | 0.640 | 0.752 |
| Gradient Boosting | 0.681 | 0.744 | 0.643 | 0.558 | 0.686 | 0.615 | 0.751 |
| Naive Bayes | 0.677 | 0.743 | **0.690** | **0.600** | **0.771** | **0.675** | **0.777** |
| SVC | 0.667 | **0.753** | 0.667 | 0.585 | 0.686 | 0.632 | 0.755 |
| Logistic Regression | 0.661 | **0.753** | 0.679 | 0.595 | 0.714 | 0.649 | 0.770 |
| Decision Tree | 0.650 | 0.709 | 0.631 | 0.553 | 0.600 | 0.575 | 0.716 |
| Baseline (majority class) | — | — | 0.583 | — | — | 0.000 | 0.500 |

![Model comparison](images/model_comparison.png)
![Confusion matrices](images/confusion_matrices.png)
![ROC curves](images/roc_curves.png)

## 8. Best Model — KNN Classifier

**Selection rule (same as the regression project, fixed before looking at the test set):** highest CV F1; if other models are within 1 %, prefer the highest CV ROC-AUC.

Random Forest, KNN, Gradient Boosting and Naive Bayes are tied within 1 % on CV F1 → **KNN** has the highest CV ROC-AUC (0.750) among them.
On the test set it found **24 of 35** high-value customers, and **60 %** of the customers it flags are truly high-value (random = 42 %).

1. **"Customers like this one":** KNN votes among the most similar customers; similar spending histories → similar next month.
2. **A large neighbourhood for a noisy target:** voting over 161 neighbours smooths the noise.
3. **Good features make distances meaningful:** 16 selected features + `log1p` + scaling.

Honest note: Naive Bayes scores highest on this test set (F1 0.68, ROC-AUC 0.78), but the model is chosen on cross-validation — with 84 test customers, one or two customers change the result.

**What improved the results** (judged by cross-validation only): feature selection 26 → 16 and wider hyperparameter grids. Average CV F1 of the 7 models rose from 0.658 to **0.672**, average CV ROC-AUC from 0.723 to **0.743**.

![Feature importance](images/best_model_feature_importance.png)

## 9. Conclusion

* Feature selection and the log transform raised every model — preparation matters more than the algorithm.
* **Past behaviour** (total spend, basket size, recent activity) drives the prediction.
* Accuracy alone hides the business cost — precision, recall and the confusion matrix show missed VIPs vs wasted offers.
* When models tie, a selection rule fixed in advance keeps the test set an honest check.

---

## Repository Structure

```
high-value-customer-classification/
├── data/                 raw CSV files (unchanged)
├── notebooks/
│   └── high_value_customer_classification.ipynb   full project, executed with outputs
├── src/
│   └── data_pipeline.py  cleaning, net-spend rule, features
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
