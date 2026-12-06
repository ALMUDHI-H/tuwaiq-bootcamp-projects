"""
data_pipeline.py
================
Turns the two raw files of the Day 5 challenge into ONE clean table:
one row per customer, features from June–September, target from October.

    customer_profiles_challenge.csv      (420 customers, 1 row each)
    customer_transactions_challenge.csv  (4,887 orders, many per customer)

Every rule here was checked in the Day 5 workbook (data-quality report,
leakage audit). The notebook calls these functions step by step so each
stage can be shown and explained.

Author: Hattan Almudhi
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Important dates (fixed by the challenge)
# ---------------------------------------------------------------------------
CUTOFF_DATE = pd.Timestamp("2026-09-30")   # we "stand" on this day and predict
TARGET_START = pd.Timestamp("2026-10-01")  # October is used for y only
TARGET_END = pd.Timestamp("2026-10-31")

# The raw dates come in three formats; each pattern gets its own parser.
# DD/MM was proved in Day 5: the first number reaches 31, the second never passes 12.
DATE_FORMATS = {
    r"^\d{4}-\d{2}-\d{2}$": "%Y-%m-%d",   # 2026-06-10
    r"^\d{2}/\d{2}/\d{4}$": "%d/%m/%Y",   # 24/10/2026
    r"^\d{4}/\d{2}/\d{2}$": "%Y/%m/%d",   # 2026/09/20
}

TIER_LEVEL = {"Bronze": 1, "Silver": 2, "Gold": 3, "Platinum": 4}


# ---------------------------------------------------------------------------
# 2. Small helpers
# ---------------------------------------------------------------------------
def load_raw(data_dir="data"):
    """Read both raw CSV files."""
    customers = pd.read_csv(f"{data_dir}/customer_profiles_challenge.csv")
    transactions = pd.read_csv(f"{data_dir}/customer_transactions_challenge.csv")
    return customers, transactions


def parse_dates(series):
    """Recognise the pattern of each date first, then parse it with the right format."""
    text = series.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for pattern, fmt in DATE_FORMATS.items():
        mask = text.str.match(pattern).fillna(False).astype(bool)
        result[mask] = pd.to_datetime(text[mask], format=fmt)
    return result


def tidy_text(series):
    """' delivered ' / 'DELIVERED' / 'Delivered'  ->  'Delivered'."""
    return series.str.strip().str.title()


# ---------------------------------------------------------------------------
# 3. Clean the transactions
# ---------------------------------------------------------------------------
def clean_transactions(raw):
    """Fix the problems found in the Day 5 data-quality report."""
    df = raw.copy()
    df["order_date"] = parse_dates(df["order_date"])

    df = df.drop_duplicates()                                                 # perfect copies
    df = df.sort_values("shipping_fee_sar").drop_duplicates("transaction_id")  # twin IDs -> keep lower shipping
    df = df[df["order_date"].notna()].copy()                                  # no date = cannot place in time

    for col in ["order_status", "product_category", "sales_channel"]:
        df[col] = tidy_text(df[col])
    df[["product_category", "payment_method"]] = df[["product_category", "payment_method"]].fillna("Unknown")

    impossible = (
        (df["item_subtotal_sar"] < 0)                                              # negative sale
        | ((df["item_subtotal_sar"] == 0) & (df["order_status"] != "Cancelled"))   # free delivered order
        | (df["item_subtotal_sar"] > 10_000)                                       # 15,000 / 22,000 typos
    )
    df = df[~impossible].copy()
    df["quantity"] = df["quantity"].where(df["quantity"] > 0)                 # wrong quantity -> NaN, order kept

    df["net_order_spend"] = net_order_spend(df)
    df["discount_applied"] = df["discount_sar"].clip(upper=df["item_subtotal_sar"])
    return df.sort_values("order_date").reset_index(drop=True)


def net_order_spend(df):
    """The customer's receipt:  items - discount + shipping - refund  (never below 0).

    Delivered -> full receipt | Returned -> refund removes the items | Cancelled -> 0
    """
    items_paid = df["item_subtotal_sar"] - df["discount_sar"].clip(upper=df["item_subtotal_sar"])
    charged = items_paid + df["shipping_fee_sar"]
    refund = df["refund_amount_sar"].clip(upper=charged)
    net = (charged - refund).clip(lower=0)
    return net.where(df["order_status"] != "Cancelled", 0.0)


def split_by_time(tx):
    """History (features) = up to Sep 30.  October = target only."""
    history = tx[tx["order_date"] <= CUTOFF_DATE]
    october = tx[tx["order_date"].between(TARGET_START, TARGET_END)]
    return history, october


# ---------------------------------------------------------------------------
# 4. Historical features (one row per customer, June–September only)
# ---------------------------------------------------------------------------
def build_history_features(history, customer_ids):
    """Turn many orders per customer into one row of behaviour features."""
    paid = history[history["order_status"] != "Cancelled"]
    by_all, by_paid = history.groupby("customer_id"), paid.groupby("customer_id")

    def window(days_from, days_to):
        """Paid orders between (cutoff - days_to) and (cutoff - days_from]."""
        lo = CUTOFF_DATE - pd.Timedelta(days=days_to)
        hi = CUTOFF_DATE - pd.Timedelta(days=days_from)
        return paid[paid["order_date"].gt(lo) & paid["order_date"].le(hi)].groupby("customer_id")

    f = pd.DataFrame(index=pd.Index(customer_ids, name="customer_id"))

    # A. RFM - how recent, how often, how much?
    f["days_since_last_order"] = (CUTOFF_DATE - by_all["order_date"].max()).dt.days
    f["paid_orders"] = by_paid.size()
    f["total_spend"] = by_paid["net_order_spend"].sum()

    # B. Basket - what does a normal order look like?
    f = f.join(by_paid["net_order_spend"].agg(["mean", "median", "max", "std"]).add_prefix("basket_"))
    f["items_per_order"] = by_paid["quantity"].mean()

    # C. Promotions - do they wait for deals?
    f["discount_share"] = by_paid["discount_applied"].sum() / by_paid["item_subtotal_sar"].sum()
    f["promo_share"] = by_paid["promo_code"].agg(lambda s: s.ne("NONE").mean())

    # D. After-sale - do they keep what they buy?
    status_mix = pd.crosstab(history["customer_id"], history["order_status"], normalize="index")
    f["return_share"] = status_mix["Returned"]
    f["cancel_share"] = status_mix["Cancelled"]

    # E. Variety - how wide is their shopping?
    f["n_categories"] = by_paid["product_category"].nunique()
    f["app_share"] = by_paid["sales_channel"].agg(lambda s: s.eq("App").mean())

    # F. Time - are they speeding up or slowing down?
    f["spend_last_30d"] = window(0, 30)["net_order_spend"].sum()
    f["spend_prev_30d"] = window(30, 60)["net_order_spend"].sum()
    f["orders_last_30d"] = window(0, 30).size()

    f = f.fillna(0)   # no order in a window = 0 (basket_std is NaN for one order -> 0 spread)

    # G. Ratio - how much of their 4-month spending happened in the last 30 days? (0 = gone quiet, 1 = all recent)
    f["recent_share"] = (f["spend_last_30d"] / f["total_spend"].replace(0, np.nan)).fillna(0)
    return f


# ---------------------------------------------------------------------------
# 5. Clean the customer profiles
# ---------------------------------------------------------------------------
def clean_profiles(raw, history):
    """Fix labels and impossible values. Missing numbers stay NaN (filled later from TRAIN only)."""
    c = raw.copy()
    c["city"] = tidy_text(c["city"]).replace({"Al Madinah": "Madinah"})
    c["loyalty_level"] = tidy_text(c["loyalty_tier"]).map(TIER_LEVEL)
    c["preferred_channel"] = c["preferred_channel"].fillna("Unknown")
    c["marketing_opt_in"] = c["marketing_opt_in"].eq("Yes").astype(int)

    c["age"] = c["age"].mask(~c["age"].between(15, 100))                          # -3, 145 ... -> NaN
    c["household_size"] = c["household_size"].mask(~c["household_size"].between(1, 12))

    # Tenure: you cannot order before you join -> use the EARLIER of join date and first order
    joined = parse_dates(c["customer_since"])
    first_order = c["customer_id"].map(history.groupby("customer_id")["order_date"].min())
    c["tenure_days"] = (CUTOFF_DATE - pd.concat([joined, first_order], axis=1).min(axis=1)).dt.days
    return c


# ---------------------------------------------------------------------------
# 6. Put everything together
# ---------------------------------------------------------------------------
PROFILE_FEATURES = ["city", "preferred_channel", "loyalty_level", "age", "household_size",
                    "annual_income_sar", "tenure_days", "marketing_opt_in"]

# Removed on purpose (Day 5 leakage audit):
#   app_sessions_30d    -> related to October (0.19) but not to Jun–Sep (~0)  => its window overlaps October
#   support_tickets_90d -> unknown window, no signal
LEAKY_COLUMNS = ["app_sessions_30d", "support_tickets_90d"]


def build_modeling_table(data_dir="data"):
    """Return (modeling_df, clean_transactions). One row per customer + October target."""
    customers, transactions = load_raw(data_dir)
    tx = clean_transactions(transactions)
    history, october = split_by_time(tx)

    features = build_history_features(history, customers["customer_id"])
    profiles = clean_profiles(customers, history)

    table = (profiles[["customer_id"] + PROFILE_FEATURES]
             .merge(features, left_on="customer_id", right_index=True, how="left", validate="1:1"))

    # October target: customers who bought nothing in October spent 0 SAR
    october_spend = october.groupby("customer_id")["net_order_spend"].sum()
    table["october_net_spend"] = table["customer_id"].map(october_spend).fillna(0).round(2)

    assert table["customer_id"].is_unique and len(table) == len(customers), "one row per customer"
    assert np.isclose(table["october_net_spend"].sum(), october["net_order_spend"].sum()), "target total"
    return table, tx
