# cfli

Copula for macroeconomic information.

Current state: the pipeline forecasts four FRED series independently. The
copula that would model their joint dependence is not implemented yet.

## Series

Cached csv files in `cache/` (FRED):

| File          | Series                          | Frequency |
|---------------|---------------------------------|-----------|
| CPIAUCSL.csv  | CPI, all urban consumers        | monthly   |
| GDPC1.csv     | Real GDP                        | quarterly |
| T10Y3M.csv    | 10-year minus 3-month Treasury  | daily     |
| UNRATE.csv    | Unemployment rate               | monthly   |

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Requires Python 3.11 or later.

## Run

```bash
python main.py                       # full pipeline, writes img/ and logs/
python main.py --horizon 36 --scale 1.0
```

Outputs:

- `img/<SERIES> - Actual.png`, `- Timeseries.png`, `- Transformed.png`, `- Modelled.png`
- `logs/scenario_generation_<timestamp>.log` with the fitted lambda, ARIMA orders and standardisation constants for each series

## Pipeline

Each series goes through the following steps. The steps are in `src/sarima_forecast.py`.

1. Put the series on a month-end grid (`import_file`, `build_panel`). Quarterly and daily data are reduced to month-end by median.
2. Interpolate interior gaps linearly.
3. Apply `log1p` if the series is strictly positive.
4. Min-max scale to `[0, scale]` (default `scale=0.1`).
5. Yeo-Johnson transform, with lambda by maximum likelihood (`src/yjtrf.py`, `soek`).
6. Z-score.
7. Fit `pmdarima.auto_arima` (monthly seasonality) and forecast 72 months ahead.
8. Map the mean and interval bounds back through the inverse of each step.

Every step is increasing, so the interval bounds remain quantiles on the original scale.

Interval columns are named by percentile. `lo0.5` and `hi99.5` form the 99% interval.

## Tests

```bash
.venv/bin/python -m pytest
```

`tests/test_yjtrf.py` checks the transform against `scipy.stats.yeojohnson` and checks round trips and the lambda estimate. `tests/test_forecast.py` covers import, panel construction, the standardisation round trip, interval alignment and plot output.

## Known limitations

- **Pinned lambda.** With the default `scale=0.1`, the maximum-likelihood lambda for T10Y3M and UNRATE sits at the search bound (±5). With `scale=1.0` it is interior. The pre-scaling therefore affects the estimate, and it is still unresolved which scale is correct.
- **Wide long-horizon intervals.** The models are fitted to levels with d=1 differencing, so the 72-month intervals grow large. The inverse Yeo-Johnson transform amplifies the upper tail, for example UNRATE's 97.5% bound is about 18 at `scale=0.1`.
- **Levels, not growth rates.** CPI and real GDP are modelled as levels. Growth rates or log-differences would be more natural for a later copula stage.
- **No backtest.** Forecast accuracy is not measured yet.
- **No data fetch.** The csv files in `cache/` are not refreshed by any script.
