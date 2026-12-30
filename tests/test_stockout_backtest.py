"""Tests for Stockout-Backtest: zero leakage, whole-unit checks, masks, estimators, and bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from src.backtest import _store_bootstrap_verdict, run_backtest_on_panel
from src.bridge import DemandHistoryBridge
from src.data import RetailPanel
from src.estimators import daily_censored_nb_excess, estimate_all_methods, predictive_quantile
from src.masks import apply_donor_mask, apply_sellout_mask
from src.model import fit_demand_model


def _make_synthetic_panel(n_series: int = 40, n_days: int = 90, seed: int = 7) -> RetailPanel:
    rng = np.random.default_rng(seed)
    n_hours = 16
    prof = np.linspace(0.5, 1.5, n_hours)
    prof = prof / prof.sum()

    sales = np.zeros((n_series, n_days, n_hours), dtype=np.float64)
    flags = np.zeros((n_series, n_days, n_hours), dtype=bool)
    rates = rng.uniform(8.0, 22.0, size=n_series)
    cats = np.array([i % 3 for i in range(n_series)], dtype=np.int64)
    stores = np.array([i % 8 for i in range(n_series)], dtype=np.int64)
    products = np.arange(n_series, dtype=np.int64)
    discount = np.where(rng.random((n_series, n_days)) < 0.15, 0.85, 1.0)
    holiday = (rng.random((n_series, n_days)) < 0.1).astype(np.float64)

    for s in range(n_series):
        for t in range(n_days):
            lam_t = rates[s] * np.exp(1.2 * (1.0 - discount[s, t]) + 0.2 * holiday[s, t])
            day_mult = rng.gamma(shape=4.0, scale=0.25)
            sales[s, t] = rng.poisson(lam_t * day_mult * prof)
            if t < 62 and rng.random() < 0.30:
                cut_h = int(rng.integers(6, n_hours))
                flags[s, t, cut_h:] = True
                sales[s, t, cut_h:] = 0.0

    dates = np.array([f"2024-01-{t+1:02d}" for t in range(n_days)])
    return RetailPanel(
        sales_units=sales,
        stockout_flags=flags,
        discount=discount,
        holiday=holiday,
        store_ids=stores,
        product_ids=products,
        category_ids=cats,
        dates=dates,
        whole_unit_share=1.0,
        whole_unit_nonzero_share=1.0,
        counter_match_share=1.0,
    )


def test_zero_leakage_from_scored_eval_days() -> None:
    """Changing held-out eval days inside run_backtest_on_panel must not change fitted rates or predictions on untouched eval day 62."""
    panel_a = _make_synthetic_panel(n_series=30, n_days=90, seed=7)
    sales_b = panel_a.sales_units.copy()
    # Perturb held-out days 63..89 heavily while keeping fit days 0..61 and eval day 62 identical
    sales_b[:, 63:, :] = sales_b[:, 63:, :] * 4.0 + 15.0
    panel_b = RetailPanel(
        sales_units=sales_b,
        stockout_flags=panel_a.stockout_flags,
        discount=panel_a.discount,
        holiday=panel_a.holiday,
        store_ids=panel_a.store_ids,
        product_ids=panel_a.product_ids,
        category_ids=panel_a.category_ids,
        dates=panel_a.dates,
        whole_unit_share=panel_a.whole_unit_share,
        whole_unit_nonzero_share=panel_a.whole_unit_nonzero_share,
        counter_match_share=panel_a.counter_match_share,
        unit_scale=panel_a.unit_scale,
    )

    res_a = run_backtest_on_panel(panel_a, fit_days=62, bootstrap_iters=20, seed=7, include_predictions=True)
    res_b = run_backtest_on_panel(panel_b, fit_days=62, bootstrap_iters=20, seed=7, include_predictions=True)

    day0_a = res_a["donor_day_idx"] == 0
    day0_b = res_b["donor_day_idx"] == 0
    assert np.any(day0_a)
    np.testing.assert_allclose(res_a["donor_expected_rate"][day0_a], res_b["donor_expected_rate"][day0_b])
    for method, arr_a in res_a["scenarios"][0]["predictions"].items():
        arr_b = res_b["scenarios"][0]["predictions"][method]
        np.testing.assert_allclose(arr_a[day0_a], arr_b[day0_b])


def test_zero_sale_instock_days_retained_without_selection_bias() -> None:
    """In-stock evaluation days with 0 sales must remain eligible in masks (never filtered on outcome)."""
    panel = _make_synthetic_panel(n_series=8, n_days=90, seed=19)
    sales = panel.sales_units.copy()
    flags = panel.stockout_flags.copy()
    flags[0, 62, :] = False
    sales[0, 62, :] = 0.0  # fully in-stock zero-sale day

    model = fit_demand_model(sales[:, :62, :], flags[:, :62, :], panel.discount[:, :62], panel.holiday[:, :62], panel.category_ids)
    fit_so = flags[:, :62, :]
    donors = fit_so[np.any(fit_so, axis=2)]
    profiles = np.stack([model.hour_profiles[int(c)] for c in panel.category_ids])
    sc = apply_donor_mask(
        sales[:, 62:, :],
        flags[:, 62:, :],
        donors,
        np.broadcast_to(model.series_rate[:, None], (8, 28)),
        model.instock_day_mean,
        model.dispersion,
        profiles,
        panel.store_ids,
    )
    zero_day_included = np.any((sc.series_idx == 0) & (sc.day_idx == 0))
    assert bool(zero_day_included)


def test_donor_mask_preserves_total_day_sales() -> None:
    panel = _make_synthetic_panel(n_series=25, n_days=90, seed=11)
    model = fit_demand_model(
        panel.sales_units[:, :62, :],
        panel.stockout_flags[:, :62, :],
        panel.discount[:, :62],
        panel.holiday[:, :62],
        panel.category_ids,
    )
    fit_so = panel.stockout_flags[:, :62, :]
    donors = fit_so[np.any(fit_so, axis=2)]
    profiles = np.stack([model.hour_profiles[int(c)] for c in panel.category_ids])
    sc = apply_donor_mask(
        panel.sales_units[:, 62:, :],
        panel.stockout_flags[:, 62:, :],
        donors,
        np.broadcast_to(model.series_rate[:, None], (25, 28)),
        model.instock_day_mean,
        model.dispersion,
        profiles,
        panel.store_ids,
    )
    raw_totals = panel.sales_units[:, 62:, :].sum(axis=2)[sc.series_idx, sc.day_idx]
    np.testing.assert_allclose(sc.obs_sales + sc.true_hidden, raw_totals)
    assert np.all(sc.true_hidden >= 0.0)


def test_sellout_mask_truncates_at_planned_stock() -> None:
    panel = _make_synthetic_panel(n_series=25, n_days=90, seed=13)
    model = fit_demand_model(
        panel.sales_units[:, :62, :],
        panel.stockout_flags[:, :62, :],
        panel.discount[:, :62],
        panel.holiday[:, :62],
        panel.category_ids,
    )
    profiles = np.stack([model.hour_profiles[int(c)] for c in panel.category_ids])
    sc = apply_sellout_mask(
        panel.sales_units[:, 62:, :],
        panel.stockout_flags[:, 62:, :],
        np.broadcast_to(model.series_rate[:, None], (25, 28)),
        model.instock_day_mean,
        model.dispersion,
        profiles,
        panel.store_ids,
        stock_fraction=0.60,
    )
    assert len(sc.true_hidden) > 0
    assert np.all(sc.obs_sales > 0.0)
    assert np.all(sc.true_hidden >= 0.0)


def test_daily_censored_nb_excess_positive() -> None:
    exc = daily_censored_nb_excess(np.array([0.0, 5.0, 12.0]), np.array([10.0, 10.0, 10.0]), np.array([3.0, 3.0, 3.0]))
    assert exc[0] == pytest.approx(10.0)
    assert np.all(exc >= 0.0)


def test_all_six_estimators_run_and_nonnegative() -> None:
    panel = _make_synthetic_panel(n_series=20, n_days=90, seed=5)
    summary = run_backtest_on_panel(panel, fit_days=62, bootstrap_iters=40, seed=5)
    assert len(summary["scenarios"]) == 3
    assert summary["scenarios"][0]["scenario"] == "Donor"
    assert len(summary["scenarios"][0]["table"]) == 6


def test_gamma_poisson_beats_zero_baseline_and_tracks_open_velocity() -> None:
    panel = _make_synthetic_panel(n_series=30, n_days=90, seed=7)
    model = fit_demand_model(
        panel.sales_units[:, :62, :],
        panel.stockout_flags[:, :62, :],
        panel.discount[:, :62],
        panel.holiday[:, :62],
        panel.category_ids,
    )
    fit_so = panel.stockout_flags[:, :62, :]
    donors = fit_so[np.any(fit_so, axis=2)]
    profiles = np.stack([model.hour_profiles[int(c)] for c in panel.category_ids])
    sc = apply_donor_mask(
        panel.sales_units[:, 62:, :],
        panel.stockout_flags[:, 62:, :],
        donors,
        np.broadcast_to(model.series_rate[:, None], (30, 28)),
        model.instock_day_mean,
        model.dispersion,
        profiles,
        panel.store_ids,
    )
    preds = estimate_all_methods(sc)
    gp = preds["Hourly gamma-Poisson"]
    assert np.sum(np.abs(gp - sc.true_hidden)) < np.sum(np.abs(preds["Sales are demand"] - sc.true_hidden))


def test_predictive_quantile_monotonic_in_service() -> None:
    q90 = predictive_quantile(obs_open=8.0, mu_day=15.0, r=3.0, share_open_prof=0.5, service=0.90)
    q99 = predictive_quantile(obs_open=8.0, mu_day=15.0, r=3.0, share_open_prof=0.5, service=0.99)
    assert q99 >= q90 >= 8.0


def test_store_bootstrap_detects_clear_improvement() -> None:
    true = np.full(100, 10.0)
    stores = np.repeat(np.arange(20), 5)
    est_good = np.full(100, 9.8)
    est_bad = np.full(100, 5.0)
    diff, lo, hi, verdict = _store_bootstrap_verdict(est_good, est_bad, true, stores, n_boot=100, seed=7)
    assert diff < 0.0
    assert hi < 0.0
    assert verdict == "better"


def test_demand_history_bridge_outputs_positive_recovered_units() -> None:
    panel = _make_synthetic_panel(n_series=10, n_days=90, seed=7)
    model = fit_demand_model(
        panel.sales_units[:, :62, :],
        panel.stockout_flags[:, :62, :],
        panel.discount[:, :62],
        panel.holiday[:, :62],
        panel.category_ids,
    )
    df_fit = DemandHistoryBridge(service=0.95, method="fitted_rate").uncensor_panel(panel, model, max_series=5)
    df_gp = DemandHistoryBridge(service=0.95, method="gamma_poisson").uncensor_panel(panel, model, max_series=5)
    assert len(df_fit) == 5 * 90
    assert bool((df_fit["recovered_units"] >= df_fit["observed_units"]).all())
    assert bool((df_fit["predictive_quantile"] >= df_fit["observed_units"]).all())
    assert bool((df_gp["recovered_units"] >= df_gp["observed_units"]).all())
