"""Parquet loader converting FreshRetailNet-50K rows into aligned (S, T, H) arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RetailPanel:
    """Aligned tensor representation of store-product series across days and 06:00-22:00 hours."""

    sales_units: np.ndarray      # (S, T, H) float64 scaled by unit_scale (0.1 -> 1.0 unit)
    stockout_flags: np.ndarray   # (S, T, H) bool (True = out of stock during hour)
    discount: np.ndarray         # (S, T) float64 (1.0 = full price)
    holiday: np.ndarray          # (S, T) float64 (0/1)
    store_ids: np.ndarray        # (S,) int64
    product_ids: np.ndarray      # (S,) int64
    category_ids: np.ndarray     # (S,) int64
    dates: np.ndarray            # (T,) str
    whole_unit_share: float      # Share of all hourly observations that are whole integers
    whole_unit_nonzero_share: float  # Share of strictly positive (>0) hourly entries that are whole integers
    counter_match_share: float   # Share of days where sum(hourly flags[6:22]) == stock_hour6_22_cnt
    unit_scale: float = 10.0


def load_freshretail_panel(
    parquet_path: str | Path,
    sample_series: int = 5000,
    seed: int = 7,
    unit_scale: float = 10.0,
    open_hour_start: int = 6,
    open_hour_end: int = 22,
) -> RetailPanel:
    """Load FreshRetailNet-50K parquet into clean (S, T, H) arrays with whole-unit & flag checks."""
    cols = [
        "store_id",
        "product_id",
        "first_category_id",
        "dt",
        "hours_sale",
        "hours_stock_status",
        "stock_hour6_22_cnt",
        "discount",
        "holiday_flag",
    ]
    df = pd.read_parquet(parquet_path, columns=cols)

    all_keys = (
        df[["store_id", "product_id"]]
        .drop_duplicates()
        .sort_values(["store_id", "product_id"])
        .reset_index(drop=True)
    )
    if sample_series and int(sample_series) < len(all_keys):
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(len(all_keys), size=int(sample_series), replace=False))
        chosen = all_keys.iloc[idx]
        df = df.merge(chosen, on=["store_id", "product_id"], how="inner")

    df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    counts = df.groupby(["store_id", "product_id"], sort=False).size()
    n_days = int(counts.mode().iloc[0])
    valid_keys = counts[counts == n_days].index
    if len(valid_keys) < len(counts):
        df = df.set_index(["store_id", "product_id"]).loc[valid_keys].reset_index()
        df = df.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    n_series = df.groupby(["store_id", "product_id"]).ngroups
    h_slice = slice(int(open_hour_start), int(open_hour_end))
    n_hours = int(open_hour_end) - int(open_hour_start)

    hs_full = np.vstack(df["hours_sale"].to_numpy())[:, h_slice].astype(np.float64)
    st_full = np.vstack(df["hours_stock_status"].to_numpy())[:, h_slice].astype(bool)

    scaled = hs_full * float(unit_scale)
    whole_mask = np.isclose(scaled, np.round(scaled), atol=1e-4)
    whole_unit_share = float(np.mean(whole_mask))
    nonzero_mask = hs_full > 0.0
    whole_unit_nonzero_share = float(np.mean(whole_mask[nonzero_mask])) if np.any(nonzero_mask) else 1.0

    reported_cnt = df["stock_hour6_22_cnt"].to_numpy(dtype=np.int32)
    flag_cnt = st_full.sum(axis=1, dtype=np.int32)
    counter_match_share = float(np.mean(flag_cnt == reported_cnt))

    sales_units = np.maximum(scaled, 0.0).reshape(n_series, n_days, n_hours)
    stockout_flags = st_full.reshape(n_series, n_days, n_hours)
    discount = df["discount"].to_numpy(dtype=np.float64).reshape(n_series, n_days)
    holiday = df["holiday_flag"].to_numpy(dtype=np.float64).reshape(n_series, n_days)

    meta = df.groupby(["store_id", "product_id"], sort=False).first().reset_index()
    store_ids = meta["store_id"].to_numpy(dtype=np.int64)
    product_ids = meta["product_id"].to_numpy(dtype=np.int64)
    category_ids = meta["first_category_id"].to_numpy(dtype=np.int64)
    dates = df["dt"].iloc[:n_days].astype(str).to_numpy()

    return RetailPanel(
        sales_units=sales_units,
        stockout_flags=stockout_flags,
        discount=discount,
        holiday=holiday,
        store_ids=store_ids,
        product_ids=product_ids,
        category_ids=category_ids,
        dates=dates,
        whole_unit_share=whole_unit_share,
        whole_unit_nonzero_share=whole_unit_nonzero_share,
        counter_match_share=counter_match_share,
        unit_scale=float(unit_scale),
    )
