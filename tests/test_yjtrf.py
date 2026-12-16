"""Tests for the Yeo-Johnson transform and lambda estimation."""
import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

from src import yjtrf

LAMBDAS = [-3.0, -1.0, -0.5, 0.0, 0.3, 1.0, 1.7, 2.0, 2.5, 4.0]


@pytest.fixture(scope="module")
def grid() -> np.ndarray:
    return np.linspace(-5.0, 8.0, 1301)


@pytest.mark.parametrize("lam", LAMBDAS)
def test_forward_matches_scipy(grid, lam):
    expected = st.yeojohnson(grid, lmbda=lam)
    np.testing.assert_allclose(yjtrf.trf(grid, lam), expected, rtol=1e-10,
                               atol=1e-12)


@pytest.mark.parametrize("lam", LAMBDAS)
def test_round_trip(grid, lam):
    back = yjtrf.invtrf(yjtrf.trf(grid, lam), lam)
    np.testing.assert_allclose(back, grid, rtol=1e-9, atol=1e-9)


def test_limit_lambdas_are_continuous(grid):
    # Values just either side of the log-limit lambdas should be close.
    for limit in (0.0, 2.0):
        a = yjtrf.trf(grid, limit - 1e-7)
        b = yjtrf.trf(grid, limit + 1e-7)
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_nan_passes_through():
    out = yjtrf.trf(np.array([1.0, np.nan, -2.0]), 0.5)
    assert np.isnan(out[1])
    assert np.isfinite(out[0]) and np.isfinite(out[2])


def test_inverse_out_of_domain_is_nan():
    # With lambda = -1 the inverse needs 1 + l*y > 0, so y = 5 has no preimage.
    assert np.isnan(yjtrf.invtrf(5.0, -1.0))
    assert np.isfinite(yjtrf.invtrf(0.5, -1.0))
    # 1/l = -2 is an integer here, which is where numpy would return a real value.
    assert np.isnan(yjtrf.invtrf(3.0, -0.5))
    assert np.isnan(yjtrf.invtrf(-40.0, 2.5))  # negative branch, base <= 0


def test_scalar_and_series_types_are_preserved():
    assert isinstance(yjtrf.trf(2.0, 0.5), float)
    s = pd.Series([1.0, 2.0, -3.0], index=[10, 20, 30], name="x")
    out = yjtrf.trf(s, 0.5)
    assert isinstance(out, pd.Series)
    assert list(out.index) == [10, 20, 30]
    assert out.name == "x"


def test_soek_matches_scipy_mle():
    rng = np.random.default_rng(42)
    x = rng.lognormal(mean=0.0, sigma=0.8, size=800)
    ours = yjtrf.soek(x)
    reference = st.yeojohnson_normmax(x)
    assert ours == pytest.approx(reference, abs=1e-3)


def test_soek_reduces_skew_of_right_skewed_data():
    rng = np.random.default_rng(0)
    x = rng.lognormal(sigma=1.0, size=2000)
    lam = yjtrf.soek(x)
    assert lam < 1.0
    assert abs(pd.Series(yjtrf.trf(x, lam)).skew()) < abs(pd.Series(x).skew())


def test_soek_ignores_nan_and_respects_bounds():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(size=300), [np.nan, np.nan]])
    lam = yjtrf.soek(pd.Series(x), lower=-2.0, upper=2.0)
    assert -2.0 <= lam <= 2.0


def test_soek_rejects_short_input():
    with pytest.raises(ValueError):
        yjtrf.soek([1.0, 2.0])
