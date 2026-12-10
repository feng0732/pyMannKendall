"""
Regression tests for the sparse-missing handling of
``pymannkendall.correlated_multivariate_test`` (Correlated Multivariate
Mann-Kendall test, Libiseller & Grimvall 2002).

Contract (task 609):
  * sparse, station-specific missing annual records must not raise
    ZeroDivisionError / produce NaN as long as every station has enough
    valid observations;
  * the inter-station covariance (Gamma off-diagonal) is estimated from the
    years common to each pair of stations, while each station's own score
    and variance use ALL of its valid observations;
  * the returned statistics agree with an independently written
    overlap-based reference to within 1e-9;
  * permuting the station columns does not change the conclusion (and the
    statistic only differs by floating-point round-off);
  * genuinely insufficient information raises ValueError instead of returning
    an undefined statistic.
"""

import numpy as np
import pytest
from scipy.stats import norm

import pymannkendall as mk


# ---------------------------------------------------------------------------
# Independent overlap-based reference implementation
# ---------------------------------------------------------------------------
def _mk_score(x):
    x = np.asarray(x, dtype=float)
    s = 0.0
    for k in range(len(x) - 1):
        for l in range(k + 1, len(x)):
            s += np.sign(x[l] - x[k])
    return s


def _midranks(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i, n = 0, len(x)
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def _lg_gamma_pair(xi, xj):
    n = len(xi)
    k = 0.0
    for i in range(n - 1):
        for j in range(i + 1, n):
            k += np.sign((xi[j] - xi[i]) * (xj[j] - xj[i]))
    ri = _midranks(xi)
    rj = _midranks(xj)
    return (k + 4.0 * np.sum(ri * rj) - n * (n + 1) ** 2) / 3.0


def overlap_reference(X, alpha=0.05):
    """Brute-force reference: full per-station scores + pairwise overlap Gamma."""
    X = np.asarray(X, dtype=float)
    n_years, c = X.shape
    masks = [~np.isnan(X[:, i]) for i in range(c)]
    cols = [X[masks[i], i] for i in range(c)]
    counts = [len(v) for v in cols]

    s = sum(_mk_score(v) for v in cols)
    denom = sum(0.5 * n * (n - 1) for n in counts)

    gamma = np.zeros((c, c), dtype=float)
    for i in range(c):
        gamma[i, i] = _lg_gamma_pair(cols[i], cols[i])
    for i in range(c):
        for j in range(i + 1, c):
            ov = masks[i] & masks[j]
            gamma[i, j] = gamma[j, i] = _lg_gamma_pair(X[ov, i], X[ov, j])

    var_s = float(np.sum(gamma))
    z = float(s / np.sqrt(var_s))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    h = bool(abs(z) > norm.ppf(1 - alpha / 2))
    trend = "increasing" if (z > 0 and h) else ("decreasing" if (z < 0 and h) else "no trend")
    return {"trend": trend, "h": h, "p": p, "z": z, "s": float(s),
            "var_s": var_s, "Tau": float(s / denom), "Gamma": gamma, "counts": counts}


def _sparse_stations(seed, n_years=42, c=3, miss=0.25, trend_slope=0.12):
    rng = np.random.default_rng(seed)
    years = np.arange(n_years)
    X = np.column_stack([
        trend_slope * years + rng.normal(0.0, 1.0, n_years)
        + rng.normal(0.0, 0.6) for _ in range(c)
    ])
    missing = rng.random((n_years, c)) < miss
    X[missing] = np.nan
    return X


# ---------------------------------------------------------------------------
# The originally reported failure: sparse station-specific missingness
# ---------------------------------------------------------------------------
def test_sparse_missing_no_zero_division_and_uses_all_valid_obs():
    # Each station keeps ~30 of 40 annual records; the intersection of ALL
    # stations can be small but every station is well observed.
    X = _sparse_stations(seed=609, n_years=40, c=3, miss=0.25)
    assert np.isfinite(np.sum(~np.isnan(X), axis=0)).all()
    assert np.all(np.sum(~np.isnan(X), axis=0) >= 25)

    res = mk.correlated_multivariate_test(X)
    ref = overlap_reference(X)

    assert np.isfinite(res.z)
    assert np.isfinite(res.p)
    assert res.trend == ref["trend"] == "increasing"
    assert bool(res.h) is True

    # Numerical agreement with the actual-overlap reference (<= 1e-9).
    assert abs(res.z - ref["z"]) <= 1e-9
    assert abs(res.p - ref["p"]) <= 1e-9
    assert abs(res.var_s - ref["var_s"]) <= 1e-9
    assert abs(res.Tau - ref["Tau"]) <= 1e-12
    assert res.s == ref["s"]


def test_no_year_common_to_all_stations_still_works():
    # Every year is missing at exactly one station (cyclic pattern), so the
    # old complete-case row drop produced an empty matrix and raised
    # ZeroDivisionError in Tau = s / denom.  Pairwise overlaps remain ample.
    n_years, c = 39, 3
    rng = np.random.default_rng(7)
    X = np.column_stack([0.15 * np.arange(n_years) + rng.normal(0, 1, n_years)
                          for _ in range(c)])
    for y in range(n_years):
        X[y, y % c] = np.nan

    assert np.sum(~np.isnan(X).any(axis=1)) == 0  # no fully observed year

    res = mk.correlated_multivariate_test(X)
    ref = overlap_reference(X)
    assert np.isfinite(res.z) and np.isfinite(res.p)
    assert abs(res.z - ref["z"]) <= 1e-9
    assert abs(res.var_s - ref["var_s"]) <= 1e-9
    assert res.trend == ref["trend"]


def test_hand_computed_overlap_case():
    # Station 0 fully observed [1..5]; station 1 misses year row 1:
    #   S0 = 10, var(Gamma00) = 50/3
    #   station1 valid [10,30,40,50] -> S1 = 6, Gamma11 = 26/3
    #   overlap rows {0,2,3,4}: both strictly increasing n=4 -> Gamma01 = 26/3
    #   summed variance = 128/3, S = 16 -> z = sqrt(6)
    X = np.array([[1.0, 10.0],
                  [2.0, np.nan],
                  [3.0, 30.0],
                  [4.0, 40.0],
                  [5.0, 50.0]])
    res = mk.correlated_multivariate_test(X)

    assert res.s == 16.0
    assert res.Tau == pytest.approx(1.0)
    assert res.var_s == pytest.approx(128.0 / 3.0, abs=1e-12)
    assert res.z == pytest.approx(np.sqrt(6.0), abs=1e-12)
    assert res.p == pytest.approx(2.0 * (1.0 - norm.cdf(np.sqrt(6.0))), abs=1e-12)
    assert res.trend == "increasing"
    assert res.h == True  # noqa: E712


# ---------------------------------------------------------------------------
# Agreement over a broad grid of sparse patterns
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 609, 2026])
@pytest.mark.parametrize("c", [2, 3, 5])
@pytest.mark.parametrize("miss", [0.1, 0.3, 0.45])
def test_matches_overlap_reference_across_patterns(seed, c, miss):
    rng = np.random.default_rng(seed * 100 + c)
    n_years = int(rng.integers(20, 70))
    X = _sparse_stations(seed=seed, n_years=n_years, c=c, miss=miss)

    # Deterministically guarantee the "sufficient information" happy-path
    # conditions: the first five years are fully observed at every station,
    # so every station has >= 5 valid records and every pair has >= 5 common
    # years regardless of the random missingness pattern.
    X[:5, :] = rng.normal(0.0, 1.0, size=(5, c))

    res = mk.correlated_multivariate_test(X)
    ref = overlap_reference(X)

    assert abs(res.z - ref["z"]) <= 1e-9
    assert abs(res.p - ref["p"]) <= 1e-9
    assert abs(res.var_s - ref["var_s"]) <= 1e-9
    assert res.trend == ref["trend"]
    np.testing.assert_allclose(
        mk.pymannkendall.__correlated_multivariate_gamma(X)[2],
        ref["Gamma"], atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# Station permutation invariance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [11, 22, 33])
def test_station_permutation_preserves_conclusion_and_statistic(seed):
    X = _sparse_stations(seed=seed, n_years=50, c=4, miss=0.2)
    base = mk.correlated_multivariate_test(X)
    rng = np.random.default_rng(seed)
    for _ in range(10):
        perm = rng.permutation(X.shape[1])
        moved = mk.correlated_multivariate_test(X[:, perm])
        assert moved.trend == base.trend
        assert bool(moved.h) == bool(base.h)
        assert abs(moved.z - base.z) <= 1e-9
        assert abs(moved.p - base.p) <= 1e-9
        assert abs(moved.s - base.s) == 0.0


def test_permutation_invariance_large_matrix():
    rng = np.random.default_rng(5)
    T, c = 1000, 10
    X = np.column_stack([0.02 * np.arange(T) + rng.normal(0, 1, T) for _ in range(c)])
    X[rng.random((T, c)) < 0.1] = np.nan
    base = mk.correlated_multivariate_test(X)
    worst = 0.0
    for _ in range(5):
        moved = mk.correlated_multivariate_test(X[:, rng.permutation(c)])
        worst = max(worst, abs(moved.z - base.z))
        assert moved.trend == base.trend
    assert worst <= 1e-9


# ---------------------------------------------------------------------------
# Insufficient information -> explicit ValueError
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    np.full((5, 3), np.nan),                 # no observations at all
    np.array([]),                            # empty input
    np.array([[1.0, np.nan], [np.nan, 2.0]]),  # one valid point per station
    np.array([[1.0, 2.0, np.nan],
              [3.0, 4.0, np.nan],
              [5.0, 6.0, np.nan]]),          # one station entirely missing
    np.array([[1.0, 2.0],
              [3.0, np.nan],
              [np.nan, 4.0]]),               # only one shared year
    np.array([[1.0, 2.0]]),                 # single row
])
def test_insufficient_information_raises_value_error(bad):
    with pytest.raises(ValueError):
        mk.correlated_multivariate_test(bad)


def test_constant_complete_data_is_trivial_no_trend_not_nan():
    # Fully observed but zero variance (all ties): the package convention for
    # a zero MK score is z=0 / p=1 / 'no trend' (see original_test).
    X = np.ones((360, 2)) * 7.0
    res = mk.correlated_multivariate_test(X)
    assert res.trend == "no trend"
    assert res.h == False  # noqa: E712
    assert res.z == 0
    assert res.p == 1.0
    assert res.s == 0
    assert res.var_s == 0


def test_single_column_supported():
    rng = np.random.default_rng(0)
    x = 0.1 * np.arange(30) + rng.normal(0, 1, 30)
    res = mk.correlated_multivariate_test(x)
    assert np.isfinite(res.z)
    assert res.s == mk.pymannkendall.__mk_score(x, 30)
    assert res.var_s == pytest.approx(mk.pymannkendall.__variance_s(x, 30))
