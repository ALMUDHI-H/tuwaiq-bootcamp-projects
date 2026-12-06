# 🛒 Customer Next-Month Spending — Regression

**Supervised Learning Assignment · Tuwaiq Academy — AI Model Building & Development Bootcamp**
**Author:** Hattan Almudhi

Predict **how many riyals each customer will spend next month**, compare **6 regression algorithms**, and pick the best one.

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
| Scaling / encoding | `StandardScaler` for numbers, one-hot for `city` and `preferred_channel` — all inside a `Pipeline` (no leakage) |

![Weekly spend](images/weekly_spend.png)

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

**Leakage removed:** `app_sessions_30d` (its window overlaps October) and `support_tickets_90d` (unknown window).

## 6. Model Implementation

80 / 20 split (`random_state = 42`). Every model is a `Pipeline(preprocessing → model)` tuned with **GridSearchCV (5-fold, MAE)**.

| Model | Tuned hyperparameters | Best values |
|---|---|---|
| Linear Regression | — | — |
| KNN Regressor | `n_neighbors`, `weights` | 50, distance |
| Decision Tree | `max_depth`, `min_samples_leaf` | 3, 5 |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features` | 6, 10, sqrt |
| Gradient Boosting | `n_estimators`, `learning_rate`, `max_depth` | 100, 0.05, 1 |
| SVR | `C`, `epsilon`, `gamma` | 300, 100, 0.003 |

## 7. Model Comparison & Evaluation Results

CV = 5-fold × 3 repeats on the training set · Test = 84 unseen customers.

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| **SVR** 🏆 | **255.2** | **188.1** | 260.2 | 0.397 |
| Random Forest | 264.4 | 208.3 | 264.4 | 0.377 |
| KNN Regressor | 266.4 | 216.6 | 273.4 | 0.334 |
| Gradient Boosting | 268.2 | 202.2 | **257.6** | **0.409** |
| Decision Tree | 273.9 | 227.8 | 311.2 | 0.137 |
| Linear Regression | 284.0 | 205.4 | 271.2 | 0.345 |
| Baseline (predict the mean) | — | 279.5 | 343.3 | −0.050 |

![Model comparison](images/model_comparison.png)
![Actual vs predicted](images/actual_vs_predicted.png)

> CV RMSE (~410–430) is higher than test RMSE (~260) because the 5,074-SAR customer is in the training data: when that customer falls in a validation fold, squared errors jump.

## 8. Best Model — SVR

**Lowest MAE in cross-validation and on the test set — 33 % smaller error than the baseline.**

1. **Robust loss:** errors under `epsilon` (100 SAR) are ignored and bigger ones grow linearly, so one extreme customer cannot pull the model (Linear Regression squares errors).
2. **Smooth non-linear curve:** the RBF kernel with a small `gamma` captures that spending grows with history but levels off.
3. **Right size for small data:** strong regularisation fits 336 training customers without overfitting (the single tree overfits most).

Trade-off: Gradient Boosting has a slightly better RMSE/R²; SVR under-predicts the very biggest spenders.

![Feature importance](images/best_model_feature_importance.png)

## 9. Conclusion

* Clean data and a correct target matter more than the algorithm — all tuned models score MAE 188–228 SAR.
* **Past behaviour** (basket size, total spend, last-30-days spend) is the strongest predictor; demographics add little.
* Next-month spending is noisy: about **40 %** of the variation is explained.
* Next steps: more months of history, a two-stage model (*will they buy?* → *how much?*), log-transformed target.

---

## Repository Structure

```
customer-spending-regression/
├── data/                 raw CSV files (unchanged)
├── notebooks/
│   └── customer_spending_regression.ipynb   full project, executed with outputs
├── src/
│   └── data_pipeline.py  cleaning, net-spend rule, features (commented)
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
