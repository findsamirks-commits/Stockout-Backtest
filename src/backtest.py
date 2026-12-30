"""Backtest runner: 62/28 split, Donor & Sellout masks, metrics, bootstrap CI, and report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data import RetailPanel, load_freshretail_panel
from src.estimators import METHOD_ORDER, estimate_all_methods
from src.masks import MaskedScenario, apply_donor_mask, apply_sellout_mask
from src.model import fit_demand_model, predict_daily_rate, profile_tensor

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "backtest.yaml"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "train.parquet"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _score_method(est: np.ndarray, true: np.ndarray, series_idx: np.ndarray) -> dict[str, float]:
    total_true = float(np.sum(true))
    err = est - true
    wape = float(np.sum(np.abs(err)) / max(total_true, 1e-9))
    bias = float(np.sum(err) / max(total_true, 1e-9))
    rmse = float(np.sqrt(np.mean(err * err)))

    df_s = pd.DataFrame({"s": series_idx, "est": est, "true": true}).groupby("s", sort=False).sum()
    series_wape = float(np.sum(np.abs(df_s["est"] - df_s["true"])) / max(float(df_s["true"].sum()), 1e-9))
    return {"wape": wape, "bias": bias, "rmse": rmse, "series_wape": series_wape}


def _store_bootstrap_verdict(
    est_gp: np.ndarray,
    est_alt: np.ndarray,
    true: np.ndarray,
    store_ids: np.ndarray,
    n_boot: int = 400,
    seed: int = 7,
) -> tuple[float, float, float, str]:
    """Bootstrap over unique stores for 95% CI on RMSE(Gamma-Poisson) - RMSE(best alternative)."""
    sq_gp = (est_gp - true) ** 2
    sq_alt = (est_alt - true) ** 2

    df_store = pd.DataFrame({"st": store_ids, "sq_gp": sq_gp, "sq_alt": sq_alt, "cnt": 1.0}).groupby("st").sum()
    arr = df_store[["sq_gp", "sq_alt", "cnt"]].to_numpy(dtype=np.float64)
    n_stores = len(arr)

    diff_point = float(np.sqrt(arr[:, 0].sum() / arr[:, 2].sum()) - np.sqrt(arr[:, 1].sum() / arr[:, 2].sum()))
    if n_stores < 2:
        return diff_point, diff_point, diff_point, "not clearly different"

    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n_stores, size=n_stores)
        sub = arr[idx]
        tot_n = max(sub[:, 2].sum(), 1.0)
        diffs[b] = np.sqrt(sub[:, 0].sum() / tot_n) - np.sqrt(sub[:, 1].sum() / tot_n)

    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    if ci_high < 0.0:
        verdict = "better"
    elif ci_low > 0.0:
        verdict = "worse"
    else:
        verdict = "not clearly different"
    return diff_point, float(ci_low), float(ci_high), verdict


def _evaluate_scenario(
    scenario: MaskedScenario,
    n_boot: int = 400,
    seed: int = 7,
) -> dict[str, Any]:
    preds = estimate_all_methods(scenario)
    rows: list[dict[str, Any]] = []
    scores_map: dict[str, dict[str, float]] = {}

    for method in METHOD_ORDER:
        m = _score_method(preds[method], scenario.true_hidden, scenario.series_idx)
        scores_map[method] = m
        rows.append(
            {
                "method": method,
                "wape": round(m["wape"], 4),
                "bias": round(m["bias"], 4),
                "rmse": round(m["rmse"], 4),
                "series_wape": round(m["series_wape"], 4),
            }
        )

    alternatives = [m for m in METHOD_ORDER if m != "Hourly gamma-Poisson"]
    best_alt = min(alternatives, key=lambda name: scores_map[name]["rmse"])
    diff, ci_lo, ci_hi, verdict = _store_bootstrap_verdict(
        preds["Hourly gamma-Poisson"],
        preds[best_alt],
        scenario.true_hidden,
        scenario.store_ids,
        n_boot=n_boot,
        seed=seed,
    )

    return {
        "scenario": scenario.name,
        "n_days_scored": int(len(scenario.true_hidden)),
        "total_hidden_units": float(np.sum(scenario.true_hidden)),
        "mean_hidden_units": float(np.mean(scenario.true_hidden)),
        "table": rows,
        "best_alternative": best_alt,
        "rmse_diff": diff,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "verdict": verdict,
        "predictions": preds,
    }


def run_backtest_on_panel(
    panel: RetailPanel,
    fit_days: int = 62,
    sellout_fractions: tuple[float, ...] = (0.60, 0.90),
    bootstrap_iters: int = 400,
    default_r: float = 3.0,
    seed: int = 7,
    include_predictions: bool = False,
) -> dict[str, Any]:
    """Run strictly zero-leakage fit on first `fit_days`, then score Donor & Sellout masks on held-out days."""
    sales_fit = panel.sales_units[:, :fit_days, :]
    stockout_fit = panel.stockout_flags[:, :fit_days, :]
    disc_fit = panel.discount[:, :fit_days]
    hol_fit = panel.holiday[:, :fit_days]

    sales_eval = panel.sales_units[:, fit_days:, :]
    stockout_eval = panel.stockout_flags[:, fit_days:, :]
    disc_eval = panel.discount[:, fit_days:]
    hol_eval = panel.holiday[:, fit_days:]

    model = fit_demand_model(
        sales_fit=sales_fit,
        stockout_fit=stockout_fit,
        discount_fit=disc_fit,
        holiday_fit=hol_fit,
        category_ids=panel.category_ids,
        default_r=default_r,
    )
    expected_eval = predict_daily_rate(model, disc_eval, hol_eval)
    profiles = profile_tensor(model)

    # Donor pool exclusively from real stockout days in the historical fit window
    fit_stockout_days = np.any(stockout_fit, axis=2)
    donor_flags = stockout_fit[fit_stockout_days]

    donor_scen = apply_donor_mask(
        sales_eval=sales_eval,
        stockout_eval=stockout_eval,
        donor_pool_flags=donor_flags,
        expected_eval=expected_eval,
        instock_mean=model.instock_day_mean,
        dispersion=model.dispersion,
        profiles=profiles,
        store_ids=panel.store_ids,
        seed=seed,
    )
    donor_res = _evaluate_scenario(donor_scen, n_boot=bootstrap_iters, seed=seed)

    scenarios_out: list[dict[str, Any]] = [donor_res]
    for frac in sellout_fractions:
        sell_scen = apply_sellout_mask(
            sales_eval=sales_eval,
            stockout_eval=stockout_eval,
            expected_eval=expected_eval,
            instock_mean=model.instock_day_mean,
            dispersion=model.dispersion,
            profiles=profiles,
            store_ids=panel.store_ids,
            stock_fraction=float(frac),
            seed=seed,
        )
        scenarios_out.append(_evaluate_scenario(sell_scen, n_boot=bootstrap_iters, seed=seed))

    # Build one concrete worked day from the Donor scenario for the Streamlit demo
    preds_d = donor_res["predictions"]
    nonzero_mask = donor_scen.true_hidden > 0
    pick_pos = int(np.where(nonzero_mask & (donor_scen.open_hours_cnt >= 6) & (donor_scen.open_hours_cnt <= 12))[0][0])
    s_i = int(donor_scen.series_idx[pick_pos])
    t_i = int(donor_scen.day_idx[pick_pos])
    worked = {
        "store_id": int(panel.store_ids[s_i]),
        "product_id": int(panel.product_ids[s_i]),
        "category_id": int(panel.category_ids[s_i]),
        "date": str(panel.dates[fit_days + t_i]),
        "open_hours": int(donor_scen.open_hours_cnt[pick_pos]),
        "obs_sales": float(donor_scen.obs_sales[pick_pos]),
        "true_hidden": float(donor_scen.true_hidden[pick_pos]),
        "expected_day_rate": float(donor_scen.expected_rate[pick_pos]),
        "share_open_prof": float(donor_scen.share_open_prof[pick_pos]),
        "hourly_actual_units": [float(v) for v in sales_eval[s_i, t_i]],
        "hourly_profile": [float(v) for v in profiles[s_i]],
        "estimates": {m: float(preds_d[m][pick_pos]) for m in METHOD_ORDER},
    }

    # Strip raw per-row arrays before serializing summary unless test inspects them
    clean_scenarios = []
    for sc in scenarios_out:
        clean_sc = dict(sc) if include_predictions else {k: v for k, v in sc.items() if k != "predictions"}
        clean_scenarios.append(clean_sc)

    out_dict: dict[str, Any] = {
        "n_series": int(panel.sales_units.shape[0]),
        "n_stores": int(len(np.unique(panel.store_ids))),
        "fit_days": int(fit_days),
        "eval_days": int(panel.sales_units.shape[1] - fit_days),
        "whole_unit_share": float(panel.whole_unit_share),
        "whole_unit_nonzero_share": float(panel.whole_unit_nonzero_share),
        "counter_match_share": float(panel.counter_match_share),
        "unit_scale": float(panel.unit_scale),
        "scenarios": clean_scenarios,
        "worked_day": worked,
    }
    if include_predictions:
        out_dict["donor_day_idx"] = donor_scen.day_idx
        out_dict["donor_series_idx"] = donor_scen.series_idx
        out_dict["donor_expected_rate"] = donor_scen.expected_rate
    return out_dict


def format_benchmark_markdown(summary: dict[str, Any]) -> str:
    """Render clean Markdown tables for results/benchmark.md (leading with Donor)."""
    nz_share = summary.get("whole_unit_nonzero_share", summary["whole_unit_share"])
    lines = [
        f"**Sample:** {summary['n_series']:,} store-product series across {summary['n_stores']} stores "
        f"({summary['fit_days']} fit days / {summary['eval_days']} eval days).  ",
        f"**Whole-units check (`0.1 = 1 unit`):** **{nz_share:.2%}** of non-zero 06:00–22:00 hourly entries "
        f"(**{summary['whole_unit_share']:.2%}** across all hours incl. zeros; hourly stockout flags match `stock_hour6_22_cnt` on **{summary['counter_match_share']:.2%}** of days).",
        "",
    ]

    for sc in summary["scenarios"]:
        lines.append(
            f"### {sc['scenario']} Mask ({sc['n_days_scored']:,} in-stock eval days · {sc['total_hidden_units']:,.0f} hidden units)"
        )
        lines.append("")
        lines.append("| Method | WAPE | Bias | RMSE | Series WAPE |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for row in sc["table"]:
            lines.append(
                f"| {row['method']} | {row['wape']:.3f} | {row['bias']:+.3f} | {row['rmse']:.3f} | {row['series_wape']:.3f} |"
            )
        lines.append("")
        lines.append(
            f"Store-bootstrap 95% CI on `RMSE(Hourly gamma-Poisson) − RMSE({sc['best_alternative']})`: "
            f"**`{sc['rmse_diff']:+.3f}`** (`[{sc['ci_low']:+.3f}, {sc['ci_high']:+.3f}]`) → "
            f"Hourly gamma-Poisson is **{sc['verdict']}**."
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_results(summary: dict[str, Any], results_dir: Path = DEFAULT_RESULTS_DIR) -> tuple[Path, Path, Path]:
    """Write `benchmark.md`, `summary.json`, and `worked_day.json` into `results/`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    md_path = results_dir / "benchmark.md"
    sum_path = results_dir / "summary.json"
    day_path = results_dir / "worked_day.json"

    md_path.write_text(format_benchmark_markdown(summary), encoding="utf-8")
    summary_only = {k: v for k, v in summary.items() if k != "worked_day"}
    sum_path.write_text(json.dumps(summary_only, indent=2) + "\n", encoding="utf-8")
    day_path.write_text(json.dumps(summary["worked_day"], indent=2) + "\n", encoding="utf-8")
    return md_path, sum_path, day_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Stockout-Backtest on FreshRetailNet-50K.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config path.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to train.parquet.")
    parser.add_argument("--series", type=int, default=None, help="Series sample count (0 = all 50,000).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output results directory.")
    args = parser.parse_args(argv)

    cfg = {}
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 7))
    sample_series = int(args.series if args.series is not None else cfg.get("sample_series", 5000))
    fit_days = int(cfg.get("fit_days", 62))
    unit_scale = float(cfg.get("unit_scale", 10.0))
    h_start = int(cfg.get("open_hour_start", 6))
    h_end = int(cfg.get("open_hour_end", 22))
    sellout_fracs = tuple(float(f) for f in cfg.get("sellout_fractions", [0.60, 0.90]))
    n_boot = int(cfg.get("bootstrap_iters", 400))
    default_r = float(cfg.get("default_r", 3.0))

    panel = load_freshretail_panel(
        args.data,
        sample_series=sample_series,
        seed=seed,
        unit_scale=unit_scale,
        open_hour_start=h_start,
        open_hour_end=h_end,
    )
    summary = run_backtest_on_panel(
        panel,
        fit_days=fit_days,
        sellout_fractions=sellout_fracs,
        bootstrap_iters=n_boot,
        default_r=default_r,
        seed=seed,
    )
    md_path, _, _ = save_results(summary, results_dir=args.out_dir)
    print(format_benchmark_markdown(summary))
    print(f"Saved results to {md_path}")


if __name__ == "__main__":
    main()
