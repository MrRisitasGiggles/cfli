"""Yeo-Johnson power transform: forward, inverse and lambda estimation.

Reference: Yeo, I.-K. and Johnson, R. A. (2000), "A new family of power
transformations to improve normality or symmetry", Biometrika 87(4).

Forward transform (x real):

    x >= 0, l != 0 :  ((x + 1)**l - 1) / l
    x >= 0, l == 0 :  log(x + 1)
    x <  0, l != 2 :  -((1 - x)**(2 - l) - 1) / (2 - l)
    x <  0, l == 2 :  -log(1 - x)

The inverse is exact on the range of the forward transform. Where the inverse
is undefined (for example 1 + l*y <= 0) the result is NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# Lambdas closer than this to 0 or 2 use the logarithmic limit form.
_TOL: float = 1.0e-10


def _apply(func, x):
    """Apply an elementwise numpy function, keeping the input's container type."""
    arr = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = func(arr)
    if isinstance(x, pd.Series):
        return pd.Series(out, index=x.index, name=x.name)
    return out.item() if out.ndim == 0 else out


def trf(x, l: float):
    """Yeo-Johnson transform of a scalar, array or Series.

    Parameters
    ----------
    x : float | np.ndarray | pd.Series
        Values to transform. NaN is passed through.
    l : float
        The Yeo-Johnson lambda.

    Returns
    -------
    Same container type as ``x``, with the transformed values.
    """
    lam = float(l)

    def _f(a: np.ndarray) -> np.ndarray:
        if abs(lam) < _TOL:
            pos = np.log1p(a)
        else:
            pos = ((a + 1.0) ** lam - 1.0) / lam
        if abs(lam - 2.0) < _TOL:
            neg = -np.log1p(-a)
        else:
            neg = -((1.0 - a) ** (2.0 - lam) - 1.0) / (2.0 - lam)
        return np.where(a >= 0.0, pos, neg)

    return _apply(_f, x)


def invtrf(y, l: float):
    """Inverse Yeo-Johnson transform of a scalar, array or Series.

    Returns NaN where the inverse is not defined for the given lambda.
    """
    lam = float(l)

    def _f(a: np.ndarray) -> np.ndarray:
        # The base of each power must be positive. Checking it explicitly matters:
        # numpy returns real values for negative bases when the exponent is an
        # integer (e.g. (-4)**-1), which would be silently wrong.
        if abs(lam) < _TOL:
            pos = np.expm1(a)
        else:
            base = a * lam + 1.0
            pos = np.where(base > 0.0, base ** (1.0 / lam) - 1.0, np.nan)
        if abs(lam - 2.0) < _TOL:
            neg = 1.0 - np.exp(-a)
        else:
            base = 1.0 - (2.0 - lam) * a
            neg = np.where(base > 0.0, 1.0 - base ** (1.0 / (2.0 - lam)), np.nan)
        return np.where(a >= 0.0, pos, neg)

    return _apply(_f, y)


def _llf(lam: float, x: np.ndarray, sign_log_sum: float) -> float:
    """Negative profile log-likelihood of the Yeo-Johnson model (Yeo & Johnson, 2000)."""
    n = x.size
    var = float(np.var(trf(x, lam)))
    if not np.isfinite(var) or var <= 0.0:
        return np.inf
    return 0.5 * n * np.log(var) - (lam - 1.0) * sign_log_sum


def soek(s, lower: float = -5.0, upper: float = 5.0) -> float:
    """Maximum-likelihood Yeo-Johnson lambda, searched on [lower, upper].

    NaN values are ignored. The search is a bounded scalar optimisation of the
    profile log-likelihood, so the result is the MLE within the bounds.

    Parameters
    ----------
    s : pd.Series | np.ndarray | list[float]
        Sample to fit.
    lower, upper : float
        Bounds for lambda.

    Returns
    -------
    float
        The lambda that maximises the likelihood within the bounds.
    """
    x = np.asarray(s, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        raise ValueError("soek needs at least 3 finite values.")
    if not lower < upper:
        raise ValueError("lower must be smaller than upper.")
    sign_log_sum = float(np.sum(np.sign(x) * np.log1p(np.abs(x))))
    res = minimize_scalar(
        fun=_llf,
        args=(x, sign_log_sum),
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1.0e-6},
    )
    return float(res.x)
