"""Macro scenario pipeline: import FRED csv files, transform, SARIMA-forecast, plot.

For each series:

    raw monthly series
      -> linear interpolation of interior gaps
      -> log1p, if the series is strictly positive
      -> min-max scaling to [0, scale]
      -> Yeo-Johnson transform (lambda by maximum likelihood)
      -> z-score
      -> SARIMA (pmdarima.auto_arima, monthly seasonality)

    The forecast mean and interval bounds are mapped back through the inverse
    of each step. Every step is increasing, so the interval bounds stay
    quantiles of the original-scale variable.
"""
from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pmdarima as pm

from src import yjtrf

logger = logging.getLogger(__name__)

# Significance levels for the forecast intervals. alpha=0.01 gives a 99% interval.
DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20, 0.25, 0.45)
SEASONAL_PERIOD: int = 12


@dataclass(frozen=True)
class Transform:
    """Parameters that map a raw series to its standardised scale and back."""

    log: bool
    lo: float
    hi: float
    scale: float
    lam: float
    mu: float
    sd: float


@dataclass
class Scenario:
    """Result of modelling one macro series, on the original scale.

    `forecast` is indexed by month-end. It holds `fitted` (in-sample one-step
    values) and `forecast` (future values), plus interval columns named
    `lo<pct>` and `hi<pct>`, e.g. `lo0.5` and `hi99.5`.
    """

    name: str
    actual: pd.Series
    transform: Transform
    order: tuple
    seasonal_order: tuple
    forecast: pd.DataFrame


def import_file(csv_file: str | os.PathLike) -> pd.DataFrame:
    """Read a FRED csv into a month-end indexed frame with one column.

    The file has an `observation_date` column and one value column. Each
    observation is assigned to the end of its month. Observations that land in
    the same month are combined by median (this matters for daily and quarterly
    series). Non-numeric entries, such as FRED's '.', become NaN.

    Parameters
    ----------
    csv_file : str | os.PathLike
        Path to the csv. The column name is taken from the file name stem.

    Returns
    -------
    pd.DataFrame
        Index `DATEX` (month-end dates), one column named after the series.
    """
    path = Path(csv_file)
    name = path.stem.upper()
    raw = pd.read_csv(path)
    value_col = raw.columns[1]
    month_end = pd.to_datetime(raw["observation_date"]) + pd.offsets.MonthEnd(0)
    values = pd.to_numeric(raw[value_col], errors="coerce")
    frame = pd.DataFrame(
        {name: values.to_numpy()},
        index=pd.DatetimeIndex(month_end, name="DATEX"),
    )
    return frame.groupby(level=0)[name].median().to_frame().sort_index()


def build_panel(frames: Mapping[str, pd.DataFrame], start: pd.Timestamp,
                end: pd.Timestamp) -> pd.DataFrame:
    """Join series onto one month-end grid from `start` to `end` (inclusive)."""
    grid = pd.date_range(start=start, end=end, freq="ME", name="DATEX")
    panel = pd.DataFrame(index=grid)
    for frame in frames.values():
        panel = panel.join(frame, how="left", validate="1:1")
    return panel


def to_standard(s: pd.Series, scale: float = 0.1) -> tuple[pd.Series, Transform]:
    """Map a raw monthly series to the standardised scale used for modelling.

    Returns the standardised series and the Transform needed to invert it.
    """
    s = s.astype(float).interpolate(method="linear", limit_area="inside")
    log = bool(s.min() > 0.0)
    z = np.log1p(s) if log else s
    lo, hi = float(z.min()), float(z.max())
    if not hi > lo:
        raise ValueError(f"{s.name}: series is constant, cannot scale it.")
    z = scale * (z - lo) / (hi - lo)
    lam = yjtrf.soek(z)
    z = yjtrf.trf(z, lam)
    mu, sd = float(z.mean()), float(z.std())
    z = (z - mu) / sd
    return z, Transform(log=log, lo=lo, hi=hi, scale=scale, lam=lam, mu=mu, sd=sd)


def from_standard(z, t: Transform) -> np.ndarray:
    """Invert `to_standard` for values on the standardised scale."""
    y = t.mu + t.sd * np.asarray(z, dtype=float)
    x = t.lo + (t.hi - t.lo) / t.scale * yjtrf.invtrf(y, t.lam)
    return np.expm1(x) if t.log else x


def sarima_forecast(z: pd.Series, horizon: int = 72,
                    alphas: Sequence[float] = DEFAULT_ALPHAS,
                    trace: bool = False) -> tuple[pd.DataFrame, pm.arima.ARIMA]:
    """Fit auto_arima on a standardised series and forecast `horizon` months.

    Returns a frame on the standardised scale (see `Scenario.forecast`) and the
    fitted model. Forecast months start the month after the last observation.
    """
    obs = z.dropna()
    if obs.size < 2 * SEASONAL_PERIOD:
        raise ValueError(f"{z.name}: need at least {2 * SEASONAL_PERIOD} "
                         f"observations, got {obs.size}.")
    model = pm.auto_arima(
        obs.to_numpy(),
        seasonal=True,
        m=SEASONAL_PERIOD,
        start_p=0,
        start_q=0,
        max_p=5,
        max_q=5,
        max_P=2,
        max_Q=2,
        trace=trace,
        suppress_warnings=True,
        error_action="ignore",
        stepwise=True,
    )
    fitted = np.asarray(model.predict_in_sample(), dtype=float)
    # pmdarima returns one value per observation, but the first d + D*m values
    # are warm-up placeholders, not predictions.
    warmup = int(model.order[1] + model.seasonal_order[1] * SEASONAL_PERIOD)
    fitted[:warmup] = np.nan
    fit_index = obs.index[-fitted.size:]
    fut_index = pd.date_range(start=obs.index[-1] + pd.offsets.MonthEnd(1),
                              periods=horizon, freq="ME", name="DATEX")

    mean = np.asarray(model.predict(n_periods=horizon))
    frame = pd.DataFrame(index=fit_index.append(fut_index))
    frame["fitted"] = pd.Series(fitted, index=fit_index)
    frame["forecast"] = pd.Series(mean, index=fut_index)
    for alpha in alphas:
        _, conf = model.predict(n_periods=horizon, return_conf_int=True,
                                alpha=alpha)
        conf = np.asarray(conf)
        frame[f"lo{100 * alpha / 2:g}"] = pd.Series(conf[:, 0], index=fut_index)
        frame[f"hi{100 * (1 - alpha / 2):g}"] = pd.Series(conf[:, 1],
                                                          index=fut_index)
    return frame, model


def _save_histogram(values: np.ndarray, title: str, xlabel: str,
                    path: Path, bins: int) -> None:
    fig, ax = plt.subplots()
    ax.hist(values, bins=bins, density=True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    fig.savefig(path)
    plt.close(fig)


def _save_line(series: pd.Series, title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot(series.index, series, label=series.name)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    fig.savefig(path)
    plt.close(fig)


def _save_forecast(actual: pd.Series, fc: pd.DataFrame, name: str,
                   path: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot(actual.index, actual, color="black", label=f"{name} actual")
    ax.plot(fc.index, fc["fitted"], color="tab:gray", linestyle="--",
            label="fitted")
    ax.plot(fc.index, fc["forecast"], color="tab:blue", label="forecast")
    lo_cols = [c for c in fc.columns if c.startswith("lo")]
    hi_cols = [c for c in fc.columns if c.startswith("hi")]
    for lo, hi in zip(sorted(lo_cols, key=lambda c: float(c[2:])),
                      sorted(hi_cols, key=lambda c: -float(c[2:]))):
        ax.fill_between(fc.index, fc[lo], fc[hi], color="tab:blue",
                        alpha=0.08, linewidth=0)
    ax.set_title(f"Forecasts of {name}")
    ax.set_xlabel("Date")
    ax.set_ylabel(name)
    ax.legend(loc="best", fontsize="small")
    fig.savefig(path)
    plt.close(fig)


def get_scenarios(df: pd.DataFrame, macrovars: Sequence[str],
                  img_dir: str | os.PathLike, horizon: int = 72,
                  scale: float = 0.1) -> dict[str, Scenario]:
    """Model every macro variable and write the diagnostic plots to `img_dir`.

    Parameters
    ----------
    df : pd.DataFrame
        Month-end indexed panel with one column per variable.
    macrovars : Sequence[str]
        Column names to model.
    img_dir : str | os.PathLike
        Output directory, created if missing.
    horizon : int
        Forecast length in months.
    scale : float
        Upper end of the min-max scaling before the Yeo-Johnson transform.

    Returns
    -------
    dict[str, Scenario]
        Keyed by variable name.
    """
    img = Path(img_dir)
    img.mkdir(parents=True, exist_ok=True)
    n_rows = df.shape[0]
    bins = 1 + int(2.33 * math.log10(n_rows))

    scenarios: dict[str, Scenario] = {}
    for name in macrovars:
        raw = df[name].astype(float)
        actual = raw.interpolate(method="linear", limit_area="inside")
        actual.name = name
        z, t = to_standard(raw, scale=scale)

        _save_histogram(actual.dropna().to_numpy(), f"Histogram of {name}",
                        name, img / f"{name} - Actual.png", bins)
        _save_line(actual, f"Timeseries of {name}", name,
                   img / f"{name} - Timeseries.png")
        _save_histogram(z.dropna().to_numpy(),
                        f"Histogram of transformed {name}", name,
                        img / f"{name} - Transformed.png", bins)

        fc_std, model = sarima_forecast(z, horizon=horizon)
        fc = pd.DataFrame(
            {col: from_standard(fc_std[col].to_numpy(), t)
             for col in fc_std.columns},
            index=fc_std.index,
        )
        _save_forecast(actual, fc, name, img / f"{name} - Modelled.png")

        n_nan = int(fc["forecast"].tail(horizon).isna().sum())
        if n_nan:
            logger.warning("%s: %d forecast months fall outside the inverse "
                           "transform domain and are NaN.", name, n_nan)
        logger.info("%s: log=%s lambda=%.4f order=%s seasonal=%s "
                    "mu=%.4f sd=%.4f", name, t.log, t.lam, model.order,
                    model.seasonal_order, t.mu, t.sd)
        scenarios[name] = Scenario(
            name=name,
            actual=actual,
            transform=t,
            order=tuple(model.order),
            seasonal_order=tuple(model.seasonal_order),
            forecast=fc,
        )
    return scenarios
