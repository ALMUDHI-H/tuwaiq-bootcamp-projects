import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

CUTOFF_DATE = pd.Timestamp("2026-09-30")
TARGET_START = pd.Timestamp("2026-10-01")
TARGET_END = pd.Timestamp("2026-10-31")

DATE_FORMATS = {
    r"^\d{4}-\d{2}-\d{2}$": "%Y-%m-%d",
    r"^\d{2}/\d{2}/\d{4}$": "%d/%m/%Y",
    r"^\d{4}/\d{2}/\d{2}$": "%Y/%m/%d",
}

TIER_LEVEL = {"Bronze": 1, "Silver": 2, "Gold": 3, "Platinum": 4}

PROFILE_FEATURES = ["city", "preferred_channel", "loyalty_level", "age", "household_size",
                    "annual_income_sar", "tenure_days", "marketing_opt_in"]

LEAKY_COLUMNS = ["app_sessions_30d", "support_tickets_90d"]

CORE_FEATURES = ["total_spend", "basket_median", "basket_mean", "basket_max", "spend_last_30d", "spend_prev_30d",
                 "paid_orders", "orders_last_30d", "days_since_last_order", "loyalty_level", "return_share",
                 "cancel_share", "n_categories", "recent_share", "age", "annual_income_sar"]

MONEY_FEATURES = ["annual_income_sar", "total_spend", "basket_mean", "basket_median", "basket_max",
                  "spend_last_30d", "spend_prev_30d"]


def load_raw(data_dir="data"):
    customers = pd.read_csv(f"{data_dir}/customer_profiles_challenge.csv")
    transactions = pd.read_csv(f"{data_dir}/customer_transactions_challenge.csv")
    return customers, transactions


def parse_dates(series):
    text = series.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for pattern, fmt in DATE_FORMATS.items():
        mask = text.str.match(pattern).fillna(False).astype(bool)
        result[mask] = pd.to_datetime(text[mask], format=fmt)
    return result


def tidy_text(series):
    return series.str.strip().str.title()


def net_order_spend(df):
    items_paid = df["item_subtotal_sar"] - df["discount_sar"].clip(upper=df["item_subtotal_sar"])
    charged = items_paid + df["shipping_fee_sar"]
    refund = df["refund_amount_sar"].clip(upper=charged)
    net = (charged - refund).clip(lower=0)
    return net.where(df["order_status"] != "Cancelled", 0.0)


def clean_transactions(raw):
    df = raw.copy()
    df["order_date"] = parse_dates(df["order_date"])

    df = df.drop_duplicates()
    df = df.sort_values("shipping_fee_sar").drop_duplicates("transaction_id")
    df = df[df["order_date"].notna()].copy()

    for col in ["order_status", "product_category", "sales_channel"]:
        df[col] = tidy_text(df[col])
    df[["product_category", "payment_method"]] = df[["product_category", "payment_method"]].fillna("Unknown")

    impossible = (
        (df["item_subtotal_sar"] < 0)
        | ((df["item_subtotal_sar"] == 0) & (df["order_status"] != "Cancelled"))
        | (df["item_subtotal_sar"] > 10_000)
    )
    df = df[~impossible].copy()
    df["quantity"] = df["quantity"].where(df["quantity"] > 0)

    df["net_order_spend"] = net_order_spend(df)
    df["discount_applied"] = df["discount_sar"].clip(upper=df["item_subtotal_sar"])
    return df.sort_values("order_date").reset_index(drop=True)


def split_by_time(tx):
    history = tx[tx["order_date"] <= CUTOFF_DATE]
    october = tx[tx["order_date"].between(TARGET_START, TARGET_END)]
    return history, october


def build_history_features(history, customer_ids):
    paid = history[history["order_status"] != "Cancelled"]
    by_all, by_paid = history.groupby("customer_id"), paid.groupby("customer_id")

    def window(days_from, days_to):
        lo = CUTOFF_DATE - pd.Timedelta(days=days_to)
        hi = CUTOFF_DATE - pd.Timedelta(days=days_from)
        return paid[paid["order_date"].gt(lo) & paid["order_date"].le(hi)].groupby("customer_id")

    f = pd.DataFrame(index=pd.Index(customer_ids, name="customer_id"))

    f["days_since_last_order"] = (CUTOFF_DATE - by_all["order_date"].max()).dt.days
    f["paid_orders"] = by_paid.size()
    f["total_spend"] = by_paid["net_order_spend"].sum()

    f = f.join(by_paid["net_order_spend"].agg(["mean", "median", "max", "std"]).add_prefix("basket_"))
    f["items_per_order"] = by_paid["quantity"].mean()

    f["discount_share"] = by_paid["discount_applied"].sum() / by_paid["item_subtotal_sar"].sum()
    f["promo_share"] = by_paid["promo_code"].agg(lambda s: s.ne("NONE").mean())

    status_mix = pd.crosstab(history["customer_id"], history["order_status"], normalize="index")
    f["return_share"] = status_mix["Returned"]
    f["cancel_share"] = status_mix["Cancelled"]

    f["n_categories"] = by_paid["product_category"].nunique()
    f["app_share"] = by_paid["sales_channel"].agg(lambda s: s.eq("App").mean())

    f["spend_last_30d"] = window(0, 30)["net_order_spend"].sum()
    f["spend_prev_30d"] = window(30, 60)["net_order_spend"].sum()
    f["orders_last_30d"] = window(0, 30).size()

    f = f.fillna(0)

    f["recent_share"] = (f["spend_last_30d"] / f["total_spend"].replace(0, np.nan)).fillna(0)
    return f


def clean_profiles(raw, history):
    c = raw.copy()
    c["city"] = tidy_text(c["city"]).replace({"Al Madinah": "Madinah"})
    c["loyalty_level"] = tidy_text(c["loyalty_tier"]).map(TIER_LEVEL)
    c["preferred_channel"] = c["preferred_channel"].fillna("Unknown")
    c["marketing_opt_in"] = c["marketing_opt_in"].eq("Yes").astype(int)

    c["age"] = c["age"].mask(~c["age"].between(15, 100))
    c["household_size"] = c["household_size"].mask(~c["household_size"].between(1, 12))

    joined = parse_dates(c["customer_since"])
    first_order = c["customer_id"].map(history.groupby("customer_id")["order_date"].min())
    c["tenure_days"] = (CUTOFF_DATE - pd.concat([joined, first_order], axis=1).min(axis=1)).dt.days
    return c


def build_modeling_table(data_dir="data"):
    customers, transactions = load_raw(data_dir)
    tx = clean_transactions(transactions)
    history, october = split_by_time(tx)

    features = build_history_features(history, customers["customer_id"])
    profiles = clean_profiles(customers, history)

    table = (profiles[["customer_id"] + PROFILE_FEATURES]
             .merge(features, left_on="customer_id", right_index=True, how="left", validate="1:1"))

    october_spend = october.groupby("customer_id")["net_order_spend"].sum()
    table["october_net_spend"] = table["customer_id"].map(october_spend).fillna(0).round(2)

    assert table["customer_id"].is_unique and len(table) == len(customers)
    assert np.isclose(table["october_net_spend"].sum(), october["net_order_spend"].sum())
    return table, tx


class CappedTargetRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, regressor=None, quantile=0.99):
        self.regressor = regressor
        self.quantile = quantile

    def fit(self, X, y):
        self.cap_ = float(np.quantile(y, self.quantile))
        self.regressor_ = clone(self.regressor).fit(X, np.minimum(y, self.cap_))
        return self

    def predict(self, X):
        return np.maximum(self.regressor_.predict(X), 0)
