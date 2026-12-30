"""Streamlit UI reading saved FreshRetailNet-50K benchmark results and one worked day."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

st.set_page_config(page_title="Stockout-Backtest", layout="wide")
st.title("Stockout-Backtest")
st.caption("Hide real sales on FreshRetailNet-50K days that never ran out, then score who recovers them.")

summary_path = RESULTS_DIR / "summary.json"
worked_path = RESULTS_DIR / "worked_day.json"

if not summary_path.exists():
    st.warning("No saved benchmark in `results/summary.json`. Run `python -m src.backtest --data data/train.parquet` first.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
worked = json.loads(worked_path.read_text(encoding="utf-8")) if worked_path.exists() else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Series Sampled", f"{summary['n_series']:,}")
c2.metric("Fit / Eval Days", f"{summary['fit_days']} / {summary['eval_days']}")
nz_share = summary.get("whole_unit_nonzero_share", summary["whole_unit_share"])
c3.metric("Whole Units (Non-Zero Hrs)", f"{nz_share:.2%}", help=f"All hours incl. zeros: {summary['whole_unit_share']:.2%}")
donor = summary["scenarios"][0]
c4.metric("Donor Verdict (Gamma-Poisson)", donor["verdict"].upper(), delta=f"ΔRMSE {donor['rmse_diff']:+.3f}")

st.subheader(f"Lead Benchmark: {donor['scenario']} Mask")
st.caption(
    "Donor masks copy closed hours from real historical stockout days without depending on any demand model."
)
st.dataframe(pd.DataFrame(donor["table"]), width="stretch", hide_index=True)
st.info(
    f"Store-cluster bootstrap 95% CI vs best alternative (`{donor['best_alternative']}`): "
    f"`{donor['rmse_diff']:+.3f}` (`[{donor['ci_low']:+.3f}, {donor['ci_high']:+.3f}]`) → **{donor['verdict']}**."
)

if len(summary["scenarios"]) > 1:
    st.subheader("Secondary Benchmarks: Pre-Planned Sellout Caps")
    st.caption("Sellout caps are planned around the fitted expected demand and shown for completeness alongside Donor.")
    cols = st.columns(len(summary["scenarios"]) - 1)
    for col, sc in zip(cols, summary["scenarios"][1:]):
        with col:
            st.markdown(f"**{sc['scenario']}** ({sc['n_days_scored']:,} days · Verdict: `{sc['verdict']}`)")
            st.dataframe(pd.DataFrame(sc["table"]), width="stretch", hide_index=True)

if worked:
    st.markdown("---")
    st.subheader(
        f"Worked Real Day: Store {worked['store_id']} · SKU {worked['product_id']} ({worked['date']})"
    )
    hours = [f"{h:02d}:00" for h in range(6, 22)]
    day_df = pd.DataFrame(
        {
            "Hour": hours,
            "Actual Units (0.1=1)": worked["hourly_actual_units"],
            "Category Hour Share": worked["hourly_profile"],
        }
    ).set_index("Hour")
    st.bar_chart(day_df[["Actual Units (0.1=1)"]])

    est_rows = [
        {
            "Method": name,
            "Estimated Hidden Units": round(val, 2),
            "Actual Hidden Units": round(worked["true_hidden"], 2),
            "Error": round(val - worked["true_hidden"], 2),
        }
        for name, val in worked["estimates"].items()
    ]
    st.dataframe(pd.DataFrame(est_rows), width="stretch", hide_index=True)
