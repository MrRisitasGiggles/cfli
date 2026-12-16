"""Tests for the import, transform, forecast and plotting pipeline."""
import numpy as np
import pandas as pd
import pytest

from src import sarima_forecast as sf


@pytest.fixture
def fred_csv(tmp_path):
    """A small quarterly FRED-style file with a missing value and a duplicate month."""
    path = tmp_path / "TESTQ.csv"
    path.write_text(
        "observation_date,TESTQ\n"
        "2000-01-01,1.0\n"
        "2000-02-01,3.0\n"   # same month-end as the next row
        "2000-02-15,5.0\n"
        "2000-04-01,.\n"     # FRED missing-value marker
        "2000-07-01,7.0\n"
    )
    return path


def test_import_file_month_end_index_and_median(fred_csv):
    frame = sf.import_file(fred_csv)
    assert list(frame.columns) == ["TESTQ"]
    assert frame.index.name == "DATEX"
    assert all(frame.index == frame.index + pd.offsets.MonthEnd(0))
    # 2000-02 has values 3.0 and 5.0, so the median is 4.0.
    assert frame.loc["2000-02-29", "TESTQ"] == pytest.approx(4.0)
    # FRED's '.' becomes NaN, not a string.
    assert np.isnan(frame.loc["2000-04-30", "TESTQ"])


def test_build_panel_joins_on_grid(fred_csv):
    frame = sf.import_file(fred_csv)
    panel = sf.build_panel({"TESTQ": frame},
                           start=pd.Timestamp("2000-01-31"),
                           end=pd.Timestamp("2000-08-31"))
    assert len(panel) == 8
    assert panel.index[0] == pd.Timestamp("2000-01-31")
    assert panel.index[-1] == pd.Timestamp("2000-08-31")
    assert panel.loc["2000-07-31", "TESTQ"] == pytest.approx(7.0)


@pytest.mark.parametrize("positive", [True, False])
def test_to_standard_round_trip(positive):
    rng = np.random.default_rng(3)
    raw = pd.Series(rng.lognormal(size=120) if positive
                    else rng.normal(size=120),
                    index=pd.date_range("2000-01-31", periods=120, freq="ME"),
                    name="X")
    z, t = sf.to_standard(raw)
    assert t.log is positive
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    back = sf.from_standard(z.to_numpy(), t)
    np.testing.assert_allclose(back, raw.to_numpy(), rtol=1e-8, atol=1e-8)


def test_to_standard_rejects_constant_series():
    s = pd.Series(np.ones(30), index=pd.date_range("2000-01-31", periods=30,
                                                   freq="ME"), name="C")
    with pytest.raises(ValueError):
        sf.to_standard(s)


@pytest.fixture(scope="module")
def synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.date_range("2000-01-31", periods=180, freq="ME", name="DATEX")
    level = 100.0 + np.cumsum(rng.normal(0.05, 0.5, size=180))  # stays positive
    return pd.DataFrame({"LEVEL": level}, index=index)


def test_forecast_index_and_bands(synthetic_panel):
    z, _ = sf.to_standard(synthetic_panel["LEVEL"])
    fc, model = sf.sarima_forecast(z, horizon=12)
    if model.order[1] > 0:
        # Differenced models have warm-up values at the start, which must be blank.
        assert np.isnan(fc["fitted"].iloc[0])
    fut = fc.tail(12)
    # Forecast months start the month after the last observation.
    assert fut.index[0] == synthetic_panel.index[-1] + pd.offsets.MonthEnd(1)
    assert len(fut) == 12
    assert fut["forecast"].notna().all()
    # Lower bounds sit below the mean, upper bounds above it.
    for col in fut.columns:
        if col.startswith("lo"):
            assert (fut[col] <= fut["forecast"]).all()
        if col.startswith("hi"):
            assert (fut[col] >= fut["forecast"]).all()
    # Wider intervals (smaller alpha) must contain narrower ones.
    assert (fut["lo0.5"] <= fut["lo2.5"]).all()
    assert (fut["hi99.5"] >= fut["hi97.5"]).all()


def test_get_scenarios_writes_plots_and_frames(synthetic_panel, tmp_path):
    img_dir = tmp_path / "img"
    scen = sf.get_scenarios(synthetic_panel, macrovars=["LEVEL"],
                            img_dir=img_dir, horizon=6)
    assert set(scen) == {"LEVEL"}
    result = scen["LEVEL"]
    assert result.forecast.tail(6).shape[0] == 6
    assert result.transform.log is True  # level series is strictly positive
    names = {p.name for p in img_dir.iterdir()}
    assert names == {
        "LEVEL - Actual.png", "LEVEL - Timeseries.png",
        "LEVEL - Transformed.png", "LEVEL - Modelled.png",
    }
