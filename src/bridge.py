"""DemandHistoryBridge: Emits de-biased daily demand histories and predictive quantiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import RetailPanel
from src.estimators import predictive_quantile
from src.model import FittedDemandModel, predict_daily_rate, profile_tensor


class DemandHistoryBridge:
    """Reconstructs uncensored full-day unit histories for downstream replenishment policies."""

    def __init__(self, service: float = 0.95):
        self.service = float(service)

    def uncensor_panel(
        self,
        panel: RetailPanel,
        model: FittedDemandModel,
        max_series: int = 200,
    ) -> pd.DataFrame:
        """Compute hourly Gamma-Poisson recovered daily totals and order-up-to quantiles."""
        n_s = min(int(max_series), panel.sales_units.shape[0])
        n_t = panel.sales_units.shape[1]

        sales_sub = panel.sales_units[:n_s]
        out_sub = panel.stockout_flags[:n_s]
        open_sub = ~out_sub
        obs_day = np.where(open_sub, sales_sub, 0.0).sum(axis=2)

        profiles = profile_tensor(model)[:n_s]
        expected_day = predict_daily_rate(model, panel.discount, panel.holiday)[:n_s]
        r_arr = model.dispersion[:n_s]

        share_open = np.clip(np.einsum("sth,sh->st", open_sub.astype(np.float64), profiles), 0.0, 1.0)
        share_closed = np.maximum(1.0 - share_open, 0.0)
        post_mult = (r_arr[:, None] + obs_day) / np.maximum(r_arr[:, None] + expected_day * share_open, 1e-9)
        est_hidden = np.where(np.any(out_sub, axis=2), np.maximum(expected_day * share_closed * post_mult, 0.0), 0.0)
        recovered_day = obs_day + est_hidden

        records: list[dict[str, object]] = []
        for s_i in range(n_s):
            for t_i in range(n_t):
                obs_v = float(obs_day[s_i, t_i])
                rec_v = float(recovered_day[s_i, t_i])
                q_v = predictive_quantile(
                    obs_v,
                    float(expected_day[s_i, t_i]),
                    float(r_arr[s_i]),
                    float(share_open[s_i, t_i]),
                    service=self.service,
                )
                records.append(
                    {
                        "store_id": int(panel.store_ids[s_i]),
                        "product_id": int(panel.product_ids[s_i]),
                        "date": str(panel.dates[t_i]),
                        "observed_units": round(obs_v, 2),
                        "recovered_units": round(rec_v, 2),
                        "predictive_quantile": round(q_v, 2),
                        "had_stockout": bool(np.any(out_sub[s_i, t_i])),
                    }
                )
        return pd.DataFrame(records)
