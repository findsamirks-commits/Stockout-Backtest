"""Donor and sellout stockout masks over fully in-stock evaluation days."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MaskedScenario:
    """One masked backtest dataset over fully in-stock evaluation days."""

    name: str
    series_idx: np.ndarray      # (N,) series index in [0, S)
    day_idx: np.ndarray         # (N,) day index inside evaluation slice [0, T_eval)
    store_ids: np.ndarray       # (N,) store identifier for cluster bootstrap
    obs_sales: np.ndarray       # (N,) observed units before/during open hours
    true_hidden: np.ndarray     # (N,) ground-truth hidden units (>= 0)
    share_open_prof: np.ndarray # (N,) profile-weighted share of day open
    share_open_time: np.ndarray # (N,) unweighted fraction of open hours
    expected_rate: np.ndarray   # (N,) covariate-adjusted fitted daily rate
    instock_mean: np.ndarray    # (N,) series fit-window in-stock day mean
    dispersion: np.ndarray      # (N,) series NB dispersion r
    last_open_hour: np.ndarray  # (N,) last open hour index (-1 if closed all day)
    open_hours_cnt: np.ndarray  # (N,) count of open hours


def apply_donor_mask(
    sales_eval: np.ndarray,        # (S, T_eval, H)
    stockout_eval: np.ndarray,     # (S, T_eval, H)
    donor_pool_flags: np.ndarray,  # (M, H) real stockout hour patterns (>0 closed hours)
    expected_eval: np.ndarray,     # (S, T_eval)
    instock_mean: np.ndarray,      # (S,)
    dispersion: np.ndarray,        # (S,)
    profiles: np.ndarray,          # (S, H)
    store_ids: np.ndarray,         # (S,)
    seed: int = 7,
) -> MaskedScenario:
    """Copy closed-hour patterns from real stockout days onto fully in-stock evaluation days."""
    fully_in = (~np.any(stockout_eval, axis=2)) & (sales_eval.sum(axis=2) > 0)
    s_idx, t_idx = np.where(fully_in)
    n = len(s_idx)
    if n == 0 or len(donor_pool_flags) == 0:
        raise ValueError("No eligible fully in-stock evaluation days or empty donor stockout pool.")

    rng = np.random.default_rng(int(seed))
    chosen_donors = rng.integers(0, len(donor_pool_flags), size=n)
    closed_mask = donor_pool_flags[chosen_donors].astype(bool)     # (N, H)
    open_mask = ~closed_mask

    day_hours_sales = sales_eval[s_idx, t_idx]                     # (N, H)
    obs_sales = np.where(open_mask, day_hours_sales, 0.0).sum(axis=1)
    true_hidden = np.where(closed_mask, day_hours_sales, 0.0).sum(axis=1)

    prof_n = profiles[s_idx]
    share_open_prof = np.where(open_mask, prof_n, 0.0).sum(axis=1)
    share_open_time = open_mask.mean(axis=1)

    n_hours = closed_mask.shape[1]
    hour_indices = np.arange(n_hours)[None, :]
    last_open = np.where(open_mask, hour_indices, -1).max(axis=1)

    return MaskedScenario(
        name="Donor",
        series_idx=s_idx,
        day_idx=t_idx,
        store_ids=store_ids[s_idx],
        obs_sales=obs_sales,
        true_hidden=true_hidden,
        share_open_prof=np.clip(share_open_prof, 0.0, 1.0),
        share_open_time=np.clip(share_open_time, 0.0, 1.0),
        expected_rate=expected_eval[s_idx, t_idx],
        instock_mean=instock_mean[s_idx],
        dispersion=dispersion[s_idx],
        last_open_hour=last_open,
        open_hours_cnt=open_mask.sum(axis=1),
    )


def apply_sellout_mask(
    sales_eval: np.ndarray,        # (S, T_eval, H)
    stockout_eval: np.ndarray,     # (S, T_eval, H)
    expected_eval: np.ndarray,     # (S, T_eval)
    instock_mean: np.ndarray,      # (S,)
    dispersion: np.ndarray,        # (S,)
    profiles: np.ndarray,          # (S, H)
    store_ids: np.ndarray,         # (S,)
    stock_fraction: float = 0.60,
    seed: int = 7,
) -> MaskedScenario:
    """Cap fully in-stock evaluation days when cumulative hourly sales exhaust planned stock."""
    fully_in = (~np.any(stockout_eval, axis=2)) & (sales_eval.sum(axis=2) > 0)
    s_idx, t_idx = np.where(fully_in)
    if len(s_idx) == 0:
        raise ValueError("No eligible fully in-stock evaluation days for sellout mask.")

    day_hours_sales = sales_eval[s_idx, t_idx]            # (N, H)
    tot_demand = day_hours_sales.sum(axis=1)
    rng = np.random.default_rng(int(seed) + int(round(stock_fraction * 100)))
    # Pre-day integer stock cap around stock_fraction * expected_rate
    planned_stock = np.maximum(1.0, np.round(float(stock_fraction) * expected_eval[s_idx, t_idx]))
    # Keep days that actually stocked out (so hidden units are tested on stockouts)
    hit_mask = tot_demand >= planned_stock
    s_idx = s_idx[hit_mask]
    t_idx = t_idx[hit_mask]
    day_hours_sales = day_hours_sales[hit_mask]
    tot_demand = tot_demand[hit_mask]
    stock_cap = planned_stock[hit_mask]

    cum_sales = np.cumsum(day_hours_sales, axis=1)
    open_mask = cum_sales < stock_cap[:, None]
    # Also fractionally credit the hour when stock ran out? The day stopped at stock_cap
    obs_sales = np.minimum(tot_demand, stock_cap)
    true_hidden = np.maximum(tot_demand - stock_cap, 0.0)

    prof_n = profiles[s_idx]
    # Estimate open profile share up through sellout hour (include half of hitting hour or fully open + partial)
    hit_hour = np.argmax(cum_sales >= stock_cap[:, None], axis=1)
    n_hours = day_hours_sales.shape[1]
    hour_grid = np.arange(n_hours)[None, :]
    full_before = hour_grid < hit_hour[:, None]
    share_open_prof = (
        np.where(full_before, prof_n, 0.0).sum(axis=1)
        + 0.5 * prof_n[np.arange(len(s_idx)), hit_hour]
    )
    share_open_time = (hit_hour + 0.5) / float(n_hours)

    return MaskedScenario(
        name=f"Sellout ({int(round(stock_fraction * 100))}%)",
        series_idx=s_idx,
        day_idx=t_idx,
        store_ids=store_ids[s_idx],
        obs_sales=obs_sales,
        true_hidden=true_hidden,
        share_open_prof=np.clip(share_open_prof, 0.02, 0.98),
        share_open_time=np.clip(share_open_time, 0.02, 0.98),
        expected_rate=expected_eval[s_idx, t_idx],
        instock_mean=instock_mean[s_idx],
        dispersion=dispersion[s_idx],
        last_open_hour=hit_hour,
        open_hours_cnt=hit_hour + 1,
    )
