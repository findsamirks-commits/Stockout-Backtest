# Stockout-Backtest

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://stockout-backtest.streamlit.app)

Hide real sales on days that never ran out, then measure who recovers them.

True demand on a stockout day is never recorded, so most demand-recovery claims rest on simulated data. This project uses real hourly sales from [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). It takes days that stayed in stock from 06:00 to 22:00, hides part of each day, and scores every method against the units it hid.

## Benchmark

**Sample:** 5,000 store-product series across 866 stores (62 fit days / 28 eval days).  
**Whole-units check (`0.1 = 1 unit`):** **99.53%** of non-zero 06:00–22:00 hourly entries (**99.85%** across all hours incl. zeros; hourly stockout flags match `stock_hour6_22_cnt` on **100.00%** of days).

### Donor Mask (82,167 in-stock eval days · 351,146 hidden units)

| Method | WAPE | Bias | RMSE | Series WAPE |
| --- | ---: | ---: | ---: | ---: |
| Sales are demand | 1.000 | -1.000 | 9.382 | 1.000 |
| Average in-stock day | 0.782 | +0.064 | 5.822 | 0.520 |
| Sales / share of day open | 0.712 | +0.168 | 5.579 | 0.306 |
| Fitted rate for closed hours | 0.512 | +0.063 | 3.860 | 0.288 |
| Daily censored NB | 0.981 | +0.688 | 6.362 | 0.749 |
| Hourly gamma-Poisson | 0.511 | +0.025 | 4.023 | 0.238 |

Store-bootstrap 95% CI on `RMSE(Hourly gamma-Poisson) − RMSE(Fitted rate for closed hours)`: **`+0.163`** (`[+0.075, +0.257]`) → Hourly gamma-Poisson is **worse**.

### Sellout (60%) Mask (63,090 in-stock eval days · 338,298 hidden units)

| Method | WAPE | Bias | RMSE | Series WAPE |
| --- | ---: | ---: | ---: | ---: |
| Sales are demand | 1.000 | -1.000 | 10.212 | 1.000 |
| Average in-stock day | 0.725 | -0.428 | 7.090 | 0.546 |
| Sales / share of day open | 0.968 | +0.748 | 10.983 | 0.779 |
| Fitted rate for closed hours | 0.463 | -0.114 | 4.317 | 0.275 |
| Daily censored NB | 0.683 | +0.148 | 5.742 | 0.429 |
| Hourly gamma-Poisson | 0.505 | +0.050 | 4.958 | 0.279 |

Store-bootstrap 95% CI on `RMSE(Hourly gamma-Poisson) − RMSE(Fitted rate for closed hours)`: **`+0.641`** (`[+0.421, +0.888]`) → Hourly gamma-Poisson is **worse**.

### Sellout (90%) Mask (41,189 in-stock eval days · 170,183 hidden units)

| Method | WAPE | Bias | RMSE | Series WAPE |
| --- | ---: | ---: | ---: | ---: |
| Sales are demand | 1.000 | -1.000 | 7.668 | 1.000 |
| Average in-stock day | 0.899 | -0.807 | 6.745 | 0.827 |
| Sales / share of day open | 1.177 | +0.999 | 10.639 | 1.020 |
| Fitted rate for closed hours | 0.523 | -0.204 | 3.853 | 0.339 |
| Daily censored NB | 0.804 | +0.154 | 5.569 | 0.490 |
| Hourly gamma-Poisson | 0.575 | +0.076 | 4.573 | 0.333 |

Store-bootstrap 95% CI on `RMSE(Hourly gamma-Poisson) − RMSE(Fitted rate for closed hours)`: **`+0.720`** (`[+0.451, +1.000]`) → Hourly gamma-Poisson is **worse**.

## Protocol

1. Sample 5,000 store-product series (seed 7) from the 90-day training file.
2. Fit on the first 62 days. Stockout days stay in the fit, weighted by the share of the day they were open.
3. On the last 28 days, take all fully in-stock days (zero-sale days included) and hide sales in two ways:
   - **Donor:** copy the closed hours of a real stockout day.
   - **Sellout:** set a fixed pre-day stock level at 60% or 90% of expected demand and stop sales once cumulative hourly sales hit it.
4. Score the estimated hidden units: WAPE, bias, RMSE, and WAPE after summing by series.
5. Bootstrap stores for a 95% interval on the RMSE difference against the best alternative.

| Method | Estimate of the hidden units |
| --- | --- |
| Sales are demand | 0 |
| Average in-stock day | that average minus units sold, floored at 0 |
| Sales / share of day open | units sold scaled up to a full day |
| Fitted rate for closed hours | expected demand × share of day closed |
| Daily censored NB | E[D − s given D ≥ s], the Demand-Uncensor formula |
| Hourly gamma-Poisson | expected demand × share closed, adjusted by how the open hours sold |

The report states whether the gamma-Poisson is better, worse, or not clearly different.

## Run

```bash
pip install -r requirements.txt
python -m src.download
python -m src.backtest --data data/train.parquet
streamlit run app/streamlit_app.py
python -m pytest tests -q
```

`--series 0` uses all 50,000 series and needs far more memory than the default sample.

## Limits

- Published sales are normalized (`0.1` is predominantly one unit across **99.53%** of non-zero `06:00–22:00` hourly entries, while daily `sale_amount` carries a small continuous fractional residual handled by Hurdle Gamma in `Demand-Uncensor`). A low non-zero whole-unit share would mean the count model is an approximation.
- Days that stayed in stock can have lower demand than days that sold out. The backtest measures recovery on the first kind.
- Sellout stock levels are fixed at `60%` and `90%` of the fitted demand model's expected rate, which couples those masks to it. The donor scenario has no such link.
- `DemandHistoryBridge` defaults to `method="fitted_rate"` (which won day-level RMSE across Donor and both Sellout masks), with `method="gamma_poisson"` selectable when prioritizing lower overall bias and series-level WAPE.
- Hour-of-day shape is shared within a category, so a promotion that shifts demand to the morning is missed.

## Layout

| path | role |
| --- | --- |
| `src/download.py` | Download and checksum |
| `src/data.py` | Parquet to arrays, with a check of hourly flags against the stockout counter |
| `src/model.py` | Series rate, discount and holiday effects, hour profile, dispersion |
| `src/masks.py` | Donor and sellout masks |
| `src/estimators.py` | The six methods and the predictive quantile |
| `src/backtest.py` | Split, scoring, bootstrap, report |
| `src/bridge.py` | `DemandHistoryBridge` |
| `app/streamlit_app.py` | Saved benchmark and one worked day |
| `docs/architecture.md` | Model, masks, mesh |

## Data

FreshRetailNet-50K, Dingdong-Inc, CC BY 4.0, [arXiv 2505.16319](https://arxiv.org/abs/2505.16319). The data stays out of this repository.

## License

MIT for the code.
