"""Business rules for the Fuel Inventory Dashboard.

Change the numbers here to match your gasoline stations.
"""
import numpy as np
import pandas as pd

# Overstock means ending stock is more than this many times the reorder level.
OVERSTOCK_MULTIPLIER = 3

NUMERIC_COLUMNS = ["BeginningStock", "Deliveries", "Sales", "EndingStock", "ReorderLevel"]
REQUIRED_COLUMNS = ["Date", "Station", "FuelType"] + NUMERIC_COLUMNS

# Columns used for clustering (K-Means).
CLUSTER_FEATURES = ["BeginningStock", "Deliveries", "Sales", "EndingStock"]

# Columns used by the classification model to predict the NEXT record's stock status.
MODEL_FEATURES = ["BeginningStock", "Deliveries", "Sales", "EndingStock", "DayOfWeek"]


def check_columns(df):
    """Return a list of missing column names (empty list means all good)."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def prepare_data(raw):
    """Clean the data and add StockStatus, DayOfWeek, and NextStatus columns."""
    df = raw.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date"] + NUMERIC_COLUMNS)
    df["Station"] = df["Station"].astype(str)
    df["FuelType"] = df["FuelType"].astype(str)
    df = df.sort_values(["Station", "FuelType", "Date"]).reset_index(drop=True)

    # Low: below reorder level. Overstock: above reorder level x multiplier. Normal: the rest.
    df["StockStatus"] = np.select(
        [
            df["EndingStock"] < df["ReorderLevel"],
            df["EndingStock"] > df["ReorderLevel"] * OVERSTOCK_MULTIPLIER,
        ],
        ["Low", "Overstock"],
        default="Normal",
    )
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    # Stock status of the next record of the same station and fuel (what the model predicts).
    df["NextStatus"] = df.groupby(["Station", "FuelType"])["StockStatus"].shift(-1)
    return df


def make_recommendations(df):
    """Return a list of (level, message) tuples for the recommendation panel."""
    tips = []
    if df.empty:
        return tips

    low = df[df["StockStatus"] == "Low"]
    over = df[df["StockStatus"] == "Overstock"]

    if low.empty:
        tips.append(("success", "No low-stock records for the selected filters."))
    else:
        by_fuel = low.groupby("FuelType").size().sort_values(ascending=False)
        tips.append((
            "error",
            f"{by_fuel.index[0]} has the most low-stock records ({by_fuel.iloc[0]}). "
            "Order earlier or raise its reorder level.",
        ))

    if not over.empty:
        by_fuel = over.groupby("FuelType").size().sort_values(ascending=False)
        tips.append((
            "warning",
            f"{by_fuel.index[0]} is often overstocked ({by_fuel.iloc[0]} records). "
            "Order smaller amounts to save money and storage space.",
        ))

    busy_day = df.groupby(df["Date"].dt.day_name())["Sales"].mean().idxmax()
    tips.append(("info", f"{busy_day} has the highest average sales. Make sure stock is full before this day."))
    return tips
