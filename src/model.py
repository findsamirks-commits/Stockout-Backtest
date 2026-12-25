"""Vectorized hierarchical Poisson/NB rate model fit strictly on historical fit days."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


@dataclass(frozen=True)
class FittedDemandModel:
    """Category hour profiles, price/holiday slopes, base rates, and overdispersion."""

    series_rate: np.ndarray        # (S,) baseline daily rate at discount=1, holiday=0
    instock_day_mean: np.ndarray   # (S,) average observed sales on fully in-stock fit days
    dispersion: np.ndarray         # (S,) NB shape parameter r_i
    hour_profiles: dict[int, np.ndarray]  # category_id -> (H,) summing to 1.0
    cat_ids: np.ndarray            # (S,) int64
    discount_beta: float           # multiplicative log-slope on (1 - discount)
    holiday_beta: float            # multiplicative log-lift on holiday_flag


def fit_demand_model(
    sales_fit: np.ndarray,       # (S, T_fit, H)
    stockout_fit: np.ndarray,    # (S, T_fit, H) bool
    discount_fit: np.ndarray,    # (S, T_fit)
    holiday_fit: np.ndarray,     # (S, T_fit)
    category_ids: np.ndarray,    # (S,)
    default_r: float = 3.0,
) -> FittedDemandModel:
    """Fit demand parameters exclusively on the supplied training window (T_fit days).

    Stockout days stay in the fit weighted by the expected share of the day that stayed open.
    """
    n_series, n_days, n_hours = sales_fit.shape
    open_mask = ~stockout_fit                         # (S, T_fit, H)
    day_fully_open = ~np.any(stockout_fit, axis=2)    # (S, T_fit)

    # 1. Category-shared hour-of-day demand profile from open hours
    hour_profiles: dict[int, np.ndarray] = {}
    unique_cats = np.unique(category_ids)
    profile_matrix = np.zeros((n_series, n_hours), dtype=np.float64)

    for cat in unique_cats:
        mask_c = category_ids == cat
        open_sales_c = np.where(open_mask[mask_c], sales_fit[mask_c], 0.0)
        open_cnt_c = np.maximum(open_mask[mask_c].sum(axis=(0, 1)), 1.0)
        hourly_rate_c = open_sales_c.sum(axis=(0, 1)) / open_cnt_c
        tot = float(np.sum(hourly_rate_c))
        if tot <= EPS:
            prof = np.full(n_hours, 1.0 / n_hours, dtype=np.float64)
        else:
            prof = hourly_rate_c / tot
        hour_profiles[int(cat)] = prof
        profile_matrix[mask_c] = prof

    # Share of daily demand weight open on each series-day: (S, T_fit)
    open_weight = np.einsum("sth,sh->st", open_mask.astype(np.float64), profile_matrix)
    open_weight = np.clip(open_weight, 0.0, 1.0)
    obs_sales = np.where(open_mask, sales_fit, 0.0).sum(axis=2)  # (S, T_fit)

    # 2. Estimate simple global discount and holiday log-lifts on fully open days
    raw_series_mean = np.maximum(
        np.where(day_fully_open, obs_sales, np.nan),
        0.0,
    )
    with np.errstate(invalid="ignore"):
        s_base = np.nanmean(raw_series_mean, axis=1)
    fallback_mean = np.maximum(obs_sales.sum(axis=1) / np.maximum(open_weight.sum(axis=1), 0.25), 0.1)
    s_base = np.where(np.isfinite(s_base) & (s_base > 0.05), s_base, fallback_mean)

    disc_depth = np.clip(1.0 - discount_fit, 0.0, 0.6)
    high_disc = day_fully_open & (disc_depth >= 0.05)
    no_disc = day_fully_open & (disc_depth < 0.01) & (holiday_fit < 0.5)
    ratio_grid = obs_sales / np.maximum(s_base[:, None], 0.1)
    discount_beta = 0.0
    if np.sum(high_disc) >= 50 and np.sum(no_disc) >= 50:
        lift_d = float(np.mean(ratio_grid[high_disc]) / max(np.mean(ratio_grid[no_disc]), 0.1))
        avg_d = float(np.mean(disc_depth[high_disc]))
        discount_beta = float(np.clip(np.log(max(lift_d, 0.5)) / max(avg_d, 0.05), -2.0, 4.0))

    hol_mask = day_fully_open & (holiday_fit >= 0.5)
    non_hol = day_fully_open & (holiday_fit < 0.5) & (disc_depth < 0.01)
    holiday_beta = 0.0
    if np.sum(hol_mask) >= 50 and np.sum(non_hol) >= 50:
        lift_h = float(np.mean(ratio_grid[hol_mask]) / max(np.mean(ratio_grid[non_hol]), 0.1))
        holiday_beta = float(np.clip(np.log(max(lift_h, 0.5)), -1.0, 1.5))

    # 3. Stockout-adjusted baseline rate per series using exposure weights
    cov_mult = np.exp(discount_beta * disc_depth + holiday_beta * holiday_fit)
    effective_exposure = np.maximum(np.sum(open_weight * cov_mult, axis=1), 0.25)
    series_rate = np.maximum(np.sum(obs_sales, axis=1) / effective_exposure, 0.05)

    # 4. In-stock baseline mean & method-of-moments NB dispersion r_i on fully open days
    instock_day_mean = np.empty(n_series, dtype=np.float64)
    dispersion = np.full(n_series, float(default_r), dtype=np.float64)

    for i in range(n_series):
        m = day_fully_open[i]
        if np.sum(m) >= 3:
            vals = obs_sales[i, m]
            mu_i = float(np.mean(vals))
            instock_day_mean[i] = max(mu_i, 0.05)
            var_i = float(np.var(vals, ddof=1))
            excess_var = var_i - mu_i
            if excess_var > 0.05 and mu_i > 0.1:
                dispersion[i] = float(np.clip((mu_i * mu_i) / excess_var, 0.5, 50.0))
        else:
            instock_day_mean[i] = series_rate[i]

    return FittedDemandModel(
        series_rate=series_rate,
        instock_day_mean=instock_day_mean,
        dispersion=dispersion,
        hour_profiles=hour_profiles,
        cat_ids=category_ids.copy(),
        discount_beta=discount_beta,
        holiday_beta=holiday_beta,
    )


def predict_daily_rate(
    model: FittedDemandModel,
    discount: np.ndarray,   # (S, T)
    holiday: np.ndarray,    # (S, T)
) -> np.ndarray:
    """Return expected daily unit demand (S, T) combining baseline rate and day covariates."""
    disc_depth = np.clip(1.0 - discount, 0.0, 0.6)
    mult = np.exp(model.discount_beta * disc_depth + model.holiday_beta * holiday)
    return model.series_rate[:, None] * mult


def profile_tensor(model: FittedDemandModel) -> np.ndarray:
    """Materialize (S, H) hourly demand profile tensor aligned to `model.cat_ids`."""
    n_series = len(model.cat_ids)
    sample_prof = next(iter(model.hour_profiles.values()))
    n_hours = sample_prof.size
    out = np.empty((n_series, n_hours), dtype=np.float64)
    for idx, cid in enumerate(model.cat_ids):
        out[idx] = model.hour_profiles[int(cid)]
    return out
