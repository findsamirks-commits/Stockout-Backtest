"""Six hidden-demand estimators and Negative Binomial predictive quantiles."""

from __future__ import annotations

import numpy as np
from scipy.special import betainc
from scipy.stats import nbinom

from src.masks import MaskedScenario

EPS = 1e-9

METHOD_ORDER: tuple[str, ...] = (
    "Sales are demand",
    "Average in-stock day",
    "Sales / share of day open",
    "Fitted rate for closed hours",
    "Daily censored NB",
    "Hourly gamma-Poisson",
)


def daily_censored_nb_excess(sales: np.ndarray, mu: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Vectorized Demand-Uncensor identity E[D - s | D >= s] for Negative Binomial(mu, r)."""
    s_int = np.maximum(np.round(np.asarray(sales, dtype=np.float64)), 0.0)
    mu_arr = np.maximum(np.asarray(mu, dtype=np.float64), EPS)
    r_arr = np.maximum(np.asarray(r, dtype=np.float64), EPS)
    p = np.clip(r_arr / (r_arr + mu_arr), EPS, 1.0 - EPS)

    out = mu_arr.copy()
    eq1 = s_int == 1.0
    if np.any(eq1):
        prob_ge1 = np.maximum(1.0 - np.power(p[eq1], r_arr[eq1]), EPS)
        out[eq1] = np.maximum(mu_arr[eq1] / prob_ge1 - 1.0, 0.0)

    ge2 = s_int >= 2.0
    if np.any(ge2):
        k = s_int[ge2]
        denom = np.clip(betainc(k, r_arr[ge2], 1.0 - p[ge2]), EPS, 1.0)
        num = np.clip(betainc(k - 1.0, r_arr[ge2] + 1.0, 1.0 - p[ge2]), 0.0, 1.0)
        cond_total = np.maximum(mu_arr[ge2] * (num / denom), k)
        out[ge2] = np.maximum(cond_total - k, 0.0)

    return out


def estimate_all_methods(scenario: MaskedScenario) -> dict[str, np.ndarray]:
    """Compute estimated hidden units for all six benchmark methods on a MaskedScenario."""
    obs = scenario.obs_sales
    mu = scenario.expected_rate
    r = scenario.dispersion
    open_prof = np.clip(scenario.share_open_prof, 0.0, 1.0)
    open_time = np.clip(scenario.share_open_time, 0.0, 1.0)
    closed_prof = np.maximum(1.0 - open_prof, 0.0)

    # 1. Sales are demand
    est_zero = np.zeros_like(obs, dtype=np.float64)

    # 2. Average in-stock day minus observed sales, floored at 0
    est_instock_avg = np.maximum(scenario.instock_mean - obs, 0.0)

    # 3. Sales / share of day open (naive time-scaling minus observed sales)
    est_scaled = np.where(
        open_time > 0.02,
        np.maximum(obs / np.maximum(open_time, 0.02) - obs, 0.0),
        mu * closed_prof,
    )

    # 4. Fitted rate for closed hours
    est_fitted_closed = np.maximum(mu * closed_prof, 0.0)

    # 5. Daily censored NB: Demand-Uncensor formula E[D - s | D >= s]
    est_daily_nb = daily_censored_nb_excess(obs, mu, r)

    # 6. Hourly gamma-Poisson: conjugate empirical Bayes update from open-hour sales
    post_mult = (r + obs) / np.maximum(r + mu * open_prof, EPS)
    est_gamma_poisson = np.maximum(mu * closed_prof * post_mult, 0.0)

    return {
        "Sales are demand": est_zero,
        "Average in-stock day": est_instock_avg,
        "Sales / share of day open": est_scaled,
        "Fitted rate for closed hours": est_fitted_closed,
        "Daily censored NB": est_daily_nb,
        "Hourly gamma-Poisson": est_gamma_poisson,
    }


def predictive_quantile(
    obs_open: float,
    mu_day: float,
    r: float,
    share_open_prof: float,
    service: float = 0.95,
    method: str = "fitted_rate",
) -> float:
    """Upper-quantile forecast of total day demand given observed open-hour sales.

    Defaults to `fitted_rate` (unadjusted closed-hour NB quantile using `r` and `mu_day * closed_w`),
    matching the Donor RMSE benchmark winner; `gamma_poisson` applies the conjugate open-hour update
    when prioritizing lower overall bias / series WAPE over day-level RMSE.
    """
    open_w = float(np.clip(share_open_prof, 0.0, 1.0))
    closed_w = max(1.0 - open_w, 0.0)
    if closed_w <= 1e-6:
        return float(obs_open)

    shape_prior = float(max(r, 0.1))
    mu_closed = float(max(mu_day, EPS)) * closed_w
    if method == "gamma_poisson":
        post_shape = shape_prior + float(max(obs_open, 0.0))
        post_mu_closed = mu_closed * (post_shape / max(shape_prior + float(max(mu_day, EPS)) * open_w, EPS))
        shape_eff, mu_eff = post_shape, post_mu_closed
    elif method == "fitted_rate":
        shape_eff, mu_eff = shape_prior, mu_closed
    else:
        raise ValueError(f"Unknown method: {method!r}")

    p = float(np.clip(shape_eff / (shape_eff + mu_eff), EPS, 1.0 - EPS))
    closed_q = float(nbinom.ppf(float(np.clip(service, EPS, 1.0 - 1e-6)), shape_eff, p))
    return float(obs_open + closed_q)
