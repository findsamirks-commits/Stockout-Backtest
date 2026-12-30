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
