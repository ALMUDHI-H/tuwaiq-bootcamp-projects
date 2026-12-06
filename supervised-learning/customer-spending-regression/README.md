# 🛒 Customer Next-Month Spending — Regression

**Supervised Learning Assignment · Tuwaiq Academy — AI Model Building & Development Bootcamp**
**Author:** Hattan Almudhi

Predict **how many riyals each customer will spend next month**, compare **6 regression algorithms** (+ a bonus ensemble), and pick the best one.

---

## 1. Problem Statement

An online store wants to estimate each customer's spending for the coming month to plan stock, budgets and marketing.

| | |
|---|---|
| Problem type | Supervised **regression** |
| Prediction moment | end of **2026-09-30** |
| Target (y) | customer **net spend in October 2026** (SAR) |
| Rule | October data builds **y only** — never an input feature |

## 2. Dataset Description

Two raw files from the bootcamp (Unit 3 · Day 5). The modelling table is built from scratch.

| File | Rows | 1 row = | Content |
|---|---|---|---|
| `data/customer_profiles_challenge.csv` | 420 | customer | city, loyalty tier, age, household size, income, join date, channel, opt-in |
| `data/customer_transactions_challenge.csv` | 4,887 | order | date, channel, category, quantity, subtotal, discount, shipping, refund, status, payment, promo |

Joined on `customer_id` (one customer → many orders). Period: June → October 2026.

## 3. EDA — key findings

* Duplicate orders, "twin" transaction IDs, 3 date formats and missing dates.
* The same label written many ways (`delivered`, `DELIVERED `) — 18 spellings for 6 cities.
* Impossible values: ages −3 and 145, households of 0 and 18, negative and 22,000-SAR subtotals.
* The target is **right-skewed** (median 238 SAR, max 5,074 SAR, 12 % of customers spent 0).

![Target and correlations](images/target_and_correlations.png)

## 4. Data Preprocessing

| Step | Decision |
|---|---|
| Duplicates | drop exact copies; for twin IDs keep the lower shipping fee |
| Dates | parse each pattern with its own format; drop orders with no date |
| Labels | strip + title case; `Al Madinah` → `Madinah` |
| Impossible sales | remove negative, free-but-delivered and > 10,000-SAR orders |
| Net order spend | `items − discount + shipping − refund`, never below 0; cancelled = 0 |
| Impossible ages / households | set to missing → **median of the training set** |
| Scaling | `StandardScaler` inside a `Pipeline` (no leakage) |
| Extreme targets | while **training**, October spend is capped at the 99th percentile (1,912 SAR); evaluation always uses the **real** values |

![Weekly spend](images/weekly_spend.png)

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

**Leakage removed:** `app_sessions_30d` (its window overlaps October) and `support_tickets_90d` (unknown window).

**Feature selection (26 → 16):** the 16 core features (total spend, basket size, recent activity, recency, loyalty, returns, cancellations, variety, age, income) gave a lower cross-validated MAE for every model tested.

| Model | 26 features | 16 core features |
|---|---:|---:|
| Linear Regression | 284.0 | **270.0** |
| KNN (k = 35) | 267.6 | **265.5** |
| SVR | 255.2 | **251.8** |

## 6. Model Implementation

80 / 20 split (`random_state = 42`). Every model is a `Pipeline(preprocessing → model)` tuned with **GridSearchCV (5-fold, MAE)**.

| Model | Tuned hyperparameters | Best values |
|---|---|---|
| Linear Regression | — | — |
| KNN Regressor | `n_neighbors`, `weights` | 75, distance |
| Decision Tree | `max_depth`, `min_samples_leaf` | 2, 1 |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` | 3, 3, sqrt |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` | 100, 0.02, 2 |
| SVR | `C`, `epsilon`, `gamma` | 10000, 25, 0.0003 |
| Bonus: Voting | average of SVR + Random Forest + Gradient Boosting | — |

## 7. Model Comparison & Evaluation Results

CV = 5-fold × 3 repeats on the training set · Test = 84 unseen customers.

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| **SVR** 🏆 | **245.5** | **178.5** | **244.5** | **0.467** |
| Voting (SVR + RF + GB) | 251.9 | 195.1 | 249.4 | 0.446 |
| Random Forest | 259.4 | 205.2 | 256.7 | 0.413 |
| KNN Regressor | 260.7 | 208.4 | 267.8 | 0.361 |
| Gradient Boosting | 263.5 | 211.0 | 265.2 | 0.374 |
| Linear Regression | 265.1 | 201.0 | 249.1 | 0.447 |
| Decision Tree | 267.2 | 213.2 | 285.8 | 0.272 |
| Baseline (predict the mean) | — | 279.5 | 343.3 | −0.050 |

![Model comparison](images/model_comparison.png)
![Actual vs predicted](images/actual_vs_predicted.png)

> CV RMSE (~390–420) is higher than test RMSE (~245–285) because the 5,074-SAR customer is in the training data: when that customer falls in a validation fold, squared errors jump.

## 8. Best Model — SVR

**Lowest MAE in cross-validation and on the test set, best test R² — 36 % smaller error than the baseline.**

1. **Robust loss:** errors under `epsilon` (25 SAR) are ignored and bigger ones grow linearly, so big spenders cannot pull the model.
2. **Smooth, almost-linear curve:** a tiny `gamma` with a large `C` bends gently with spending history, without the jumps of a tree.
3. **Right size for small data:** a smooth regularised model generalises better on 336 training customers.

**What improved the results** (judged by cross-validation only): feature selection 26 → 16, target capping while training, wider hyperparameter grids. Version 1 → version 2: Test MAE 188 → **179**, R² 0.40 → **0.47**.

Trade-off: SVR under-predicts the very biggest spenders.

![Feature importance](images/best_model_feature_importance.png)

## 9. Conclusion

* Clean data and a correct target matter more than the algorithm.
* Fewer, stronger features beat more features on a small dataset.
* **Past behaviour** (total spend, basket size, last-30-days spend) is the strongest predictor; demographics add little.
* About half of next month's spending is still unexplained (salary days, events, offers). Next steps: more months of history and a two-stage model (*will they buy?* → *how much?*).

---

## Repository Structure

```
customer-spending-regression/
├── data/                 raw CSV files (unchanged)
├── notebooks/
│   └── customer_spending_regression.ipynb   full project, executed with outputs
├── src/
│   └── data_pipeline.py  cleaning, net-spend rule, features, target capping
├── images/               charts used in this README
├── results/
│   └── regression_results.csv
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/customer_spending_regression.ipynb
```
