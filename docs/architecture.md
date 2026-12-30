# Stockout-Backtest Architecture

## 1. Zero-Leakage Protocol on FreshRetailNet-50K

* **Fit window (`days 0..61`):** Fits baseline series rate $\lambda_i$, covariate log-lifts ($\beta_{\text{discount}}, \beta_{\text{holiday}}$), category-shared daytime hour profiles (`06:00–22:00`), and per-series overdispersion $r_i$ strictly from days before day 62. Stockout fit days are retained and weighted by their open profile share $\omega_{i,t} = \sum_{h \in \text{open}} p_{c(i),h}$.
* **Evaluation window (`days 62..89`):** Extracts all **fully in-stock days** (`hours_stock_status[:, 6:22].sum() == 0`, including zero-sale days) where real consumer demand was completely observed, then masks hours using:
  1. **Donor Mask (Primary):** Copies the closed-hour pattern of a random real stockout day from the historical fit window. Zero coupling to the demand model.
  2. **Sellout Masks (`60%`, `90%`):** Sets a fixed pre-day shelf stock at $60\%$ or $90\%$ of expected demand, truncating hourly sales once exhausted.

## 2. Six Hidden-Demand Estimators

1. **Sales are demand:** $0$
2. **Average in-stock day:** $\max(\bar{s}_{i,\text{in-stock}} - s_{\text{obs}}, 0)$
3. **Sales / share of day open:** $s_{\text{obs}} \cdot (1 / \omega_{\text{time}} - 1)$
4. **Fitted rate for closed hours:** $\hat{\mu}_{i,t} (1 - \omega_{i,t})$
5. **Daily censored NB:** Exact `Demand-Uncensor` identity $E[D - s_{\text{obs}} \mid D \ge s_{\text{obs}}]$ under $\text{NB}(\hat{\mu}_{i,t}, \hat{r}_i)$
6. **Hourly gamma-Poisson:** Empirical Bayes conjugate update:
   $$\hat{H}_{\text{GP}} = \hat{\mu}_{i,t}(1 - \omega_{i,t}) \cdot \frac{\hat{r}_i + s_{\text{obs}}}{\hat{r}_i + \hat{\mu}_{i,t}\omega_{i,t}}$$

## 3. Retail Mesh Integration (`DemandHistoryBridge`)

`DemandHistoryBridge.uncensor_panel()` defaults to `method="fitted_rate"` (the RMSE winner on `FreshRetailNet-50K`), with `method="gamma_poisson"` selectable when prioritizing lower overall bias / series WAPE, emitting `observed_units`, `recovered_units`, and `predictive_quantile` histories for `Deep-RL-Replenish` and `Agentic-Inventory-Optimizer`.
