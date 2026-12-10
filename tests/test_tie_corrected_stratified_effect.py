# Tests for the tie-rank-corrected stratified (seasonal) trend effect size.
#
# These tests pin the mathematical contract of
# ``pymannkendall.tie_corrected_stratified_effect`` (and its aliases / the
# augmented ``seasonal_tie_corrected_test``):
#   * exact concordant/discordant/tied counts and the comparison-weighted
#     pooled effect theta = sum(C-D) / sum(C+D), accurate far below 1e-12;
#   * ties no longer dilute a perfectly distinguishable trend;
#   * asynchronous missing values keep correct season attribution;
#   * time reversal flips only the sign;
#   * no comparable information -> NaN effect + estimable is False;
#   * the legacy seasonal_test statistics / significance are unchanged and the
#     augmented test carries them verbatim.

import math
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

import pymannkendall as mk


# ---------------------------------------------------------------------------
# Independent brute-force reference (pure Python, deliberately different from
# the vectorised/counting implementation under test).
# ---------------------------------------------------------------------------
def brute_force_strata(strata):
    """Return per-stratum (n, C, D, T) and pooled totals."""
    records = []
    tot_c = tot_d = tot_t = 0
    for raw in strata:
        y = [float(v) for v in raw if v is not None and not (isinstance(v, float) and math.isnan(v))]
        n = len(y)
        c = d = t = 0
        for i, j in combinations(range(n), 2):
            if y[j] > y[i]:
                c += 1
            elif y[j] < y[i]:
                d += 1
            else:
                t += 1
        records.append((n, c, d, t))
        tot_c += c
        tot_d += d
        tot_t += t
    return records, tot_c, tot_d, tot_t


def periodic_matrix(flat, period):
    """Reshape a flat periodic series the same way seasonal_test does."""
    x = np.asarray(flat, dtype=float)
    rem = x.size % period
    if rem:
        x = np.pad(x, (0, period - rem), constant_values=np.nan)
    return x.reshape(x.size // period, period)


# ---------------------------------------------------------------------------
# Canonical hand-computed example: 2 seasons x 3 years, 2 tied pairs.
#   season 0: [1, 2, 2] -> C=2 D=0 T=1, theta_s = +1
#   season 1: [10,10,20] -> C=2 D=0 T=1, theta_s = +1
#   pooled: S=4, effective E=4, total P=6 -> theta = 1.0, tau-a = 4/6.
# ---------------------------------------------------------------------------
HAND_FLAT = np.array([1.0, 10.0, 2.0, 10.0, 2.0, 20.0])
HAND_PERIOD = 2


def test_hand_computed_exact_values():
    r = mk.tie_corrected_stratified_effect(HAND_FLAT, period=HAND_PERIOD)

    assert r.effect == 1.0
    assert r.Tau == 1.0 and r.tau == 1.0
    assert r.tie_corrected_tau == 1.0 and r.stratified_tau == 1.0
    assert r.gamma == 1.0 and r.effect_size == 1.0
    assert float(r) == 1.0 and abs(r) == 1.0

    assert (r.concordant, r.discordant, r.tied) == (4, 0, 2)
    assert r.comparable == 4 and r.total_pairs == 6 and r.s == 4
    assert r.estimable is True and r.n_strata == 2 and r.period == 2

    np.testing.assert_allclose(r.season_effects, [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(r.season_tau_a, [2 / 3, 2 / 3], rtol=1e-12)
    # Kendall tau-b per stratum: S / sqrt(P * E) = 2 / sqrt(3 * 2)
    np.testing.assert_allclose(r.season_tau_b, [2 / math.sqrt(6)] * 2,
                               rtol=1e-12)
    np.testing.assert_allclose(r.tau_a, 4 / 6, rtol=1e-12)
    np.testing.assert_allclose(r.tau_b, 4 / math.sqrt(24), rtol=1e-12)

    expected_counts = np.array([[3, 2, 0, 1, 2, 3],
                                [3, 2, 0, 1, 2, 3]], dtype=np.int64)
    np.testing.assert_array_equal(r.season_counts, expected_counts)
    np.testing.assert_array_equal(r.season_estimable, [True, True])


def test_ties_dilute_legacy_tau_but_not_corrected_effect():
    # Every distinguishable comparison is upward, but half the pairs are ties.
    r = mk.tie_corrected_stratified_effect(HAND_FLAT, period=HAND_PERIOD)
    legacy = mk.seasonal_test(HAND_FLAT, period=HAND_PERIOD)
    assert legacy.Tau == pytest.approx(4 / 6, abs=1e-15)
    assert abs(r.effect) > abs(legacy.Tau)
    assert r.effect == 1.0  # ties are excluded from the effective denominator

    # A larger tie-heavy seasonal series built from non-decreasing blocks:
    # within each block observations are identical (ties), between blocks the
    # value strictly rises, so EVERY comparable pair is concordant and the
    # corrected effect must be exactly +1 while tau-a is diluted.
    years, period = 24, 12
    blocks = np.repeat(np.arange(years // 6, dtype=float), 6)[:years]
    X = np.tile(blocks[:, None], (1, period))
    X += np.arange(period)[None, :] * 10.0  # season offsets, no ordering change
    flat = X.ravel()
    r2 = mk.tie_corrected_stratified_effect(flat, period=period)
    legacy2 = mk.seasonal_test(flat, period=period)
    assert r2.effect == 1.0
    assert legacy2.Tau < 0.8  # ties still dilute the legacy pooled Tau (~0.78)
    # Independent reference agrees to far better than 1e-12.
    strata = [X[:, j] for j in range(period)]
    records, c, d, t = brute_force_strata(strata)
    assert d == 0 and c > 0 and t > 0
    theta_ref = Fraction(c - d, c + d)
    assert abs(r2.effect - float(theta_ref)) < 1e-12


def test_random_tie_heavy_matches_brute_force_to_trillionth():
    rng = np.random.default_rng(20261210)
    period = 12
    years = 18
    # Integer-valued, heavily tied observations with a weak monotone component
    # (rounded so the trend does not destroy the ties).
    X = np.round(rng.integers(0, 6, size=(years, period))
                 + np.arange(years)[:, None] * 0.37)
    X = X.astype(float)
    flat = X.ravel()

    r = mk.tie_corrected_stratified_effect(flat, period=period)

    strata = [X[:, j] for j in range(period)]
    records, tc, td, tt = brute_force_strata(strata)

    assert r.concordant == tc and r.discordant == td and r.tied == tt
    assert r.s == tc - td
    assert r.comparable == tc + td
    assert r.total_pairs == tc + td + tt

    expected_theta = Fraction(tc - td, tc + td)
    # Exact correctly-rounded ratio agreement (requirement: error < 1e-12).
    assert r.effect == float(expected_theta)
    assert abs(r.effect - float(expected_theta)) < 1e-12

    for j, (n, cj, dj, tj) in enumerate(records):
        ej = cj + dj
        if ej:
            assert r.season_effects[j] == float(Fraction(cj - dj, ej))
            assert bool(r.season_estimable[j]) is True
        else:
            assert math.isnan(r.season_effects[j])
            assert bool(r.season_estimable[j]) is False
        np.testing.assert_array_equal(
            r.season_counts[j], [n, cj, dj, tj, cj + dj, cj + dj + tj])

    # The pooled tau-a field must equal the legacy seasonal Tau exactly.
    legacy = mk.seasonal_test(flat, period=period)
    assert r.tau_a == legacy.Tau
    assert r.s == int(legacy.s)


def test_asynchronous_missing_values_keep_season_attribution():
    # period=2, 5 years.  Season 0 is strictly increasing (10 C pairs);
    # season 1 has only two observed years [5, 1] (one D pair) and is missing
    # in years 2..4 at asynchronous positions.
    flat = np.array([0.0, 5.0,
                     1.0, 1.0,
                     2.0, np.nan,
                     3.0, np.nan,
                     4.0, np.nan])
    r = mk.tie_corrected_stratified_effect(flat, period=2)

    expected_counts = np.array([[5, 10, 0, 0, 10, 10],
                                [2, 0, 1, 0, 1, 1]], dtype=np.int64)
    np.testing.assert_array_equal(r.season_counts, expected_counts)
    assert r.season_effects[0] == 1.0
    assert r.season_effects[1] == -1.0
    # Pooled comparison weighting: (10 - 1) / (10 + 1) = 9/11.
    assert r.effect == float(Fraction(9, 11))
    assert abs(r.effect - 9 / 11) < 1e-12

    # Alignment canary: a naive "drop NaN from the whole flat series then
    # reshape" would shift every later season label.  Verify our result equals
    # the reference built from the position-aligned matrix columns.
    X = periodic_matrix(flat, 2)
    ref_records, tc, td, _ = brute_force_strata([X[:, j] for j in range(2)])
    assert (tc, td) == (10, 1)
    assert r.effect == float(Fraction(tc - td, tc + td))


def test_missing_values_scattered_in_every_season():
    rng = np.random.default_rng(99)
    period, years = 12, 30
    X = rng.integers(0, 20, size=(years, period)).astype(float)
    # Asynchronous gaps: different seasons lose different years.
    for j in range(period):
        missing_years = rng.choice(years, size=rng.integers(1, 5), replace=False)
        X[missing_years, j] = np.nan
    flat = X.ravel()

    r = mk.tie_corrected_stratified_effect(flat, period=period)
    records, tc, td, tt = brute_force_strata([X[:, j] for j in range(period)])

    assert r.concordant == tc and r.discordant == td and r.tied == tt
    assert r.effect == float(Fraction(tc - td, tc + td))

    # Same answer when the aligned 2-D matrix is passed directly.
    r2 = mk.tie_corrected_stratified_effect(X)
    assert r2.effect == r.effect
    np.testing.assert_array_equal(r2.season_counts, r.season_counts)

    # And when each season is supplied as its own NaN-free array (the exact
    # observations that survive per-season missing analysis).
    ragged = [X[~np.isnan(X[:, j]), j] for j in range(period)]
    r3 = mk.tie_corrected_stratified_effect(ragged)
    assert r3.effect == r.effect


def test_time_reversal_flips_only_direction_flat_complete_grid():
    rng = np.random.default_rng(3)
    flat = rng.integers(0, 8, size=120).astype(float)  # 10 years x 12
    r = mk.tie_corrected_stratified_effect(flat, period=12)
    r_rev = mk.tie_corrected_stratified_effect(flat[::-1], period=12)

    # Exact sign symmetry of the pooled stratified estimator.
    assert r_rev.effect == -r.effect
    assert abs(r_rev.effect + r.effect) < 1e-12
    # Counts swap C <-> D at the pooled level; ties/effective totals unchanged.
    assert r_rev.discordant == r.concordant
    assert r_rev.concordant == r.discordant
    assert r_rev.tied == r.tied
    assert r_rev.comparable == r.comparable


def test_time_reversal_2d_flips_each_season():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(25, 6))
    X[:, 0] += np.arange(25)          # strong increasing stratum
    X[:, 1] -= np.arange(25) * 0.5    # strong decreasing stratum

    r = mk.tie_corrected_stratified_effect(X)
    r_rev = mk.tie_corrected_stratified_effect(X[::-1])

    assert r_rev.effect == -r.effect
    np.testing.assert_allclose(r_rev.season_effects, -r.season_effects,
                               atol=1e-16, equal_nan=True)
    # season_counts columns are [n, C, D, T, E, P]: reversal swaps C and D
    # but leaves tied pairs (col 3), effective pairs (col 4) and totals.
    np.testing.assert_array_equal(r_rev.season_counts[:, 3],
                                  r.season_counts[:, 3])  # tied counts
    np.testing.assert_array_equal(r_rev.season_counts[:, 4],
                                  r.season_counts[:, 4])  # effective pairs
    np.testing.assert_array_equal(r_rev.season_counts[:, 0],
                                  r.season_counts[:, 0])  # n
    # Reversal swaps concordant (col 1) and discordant (col 2) per stratum.
    np.testing.assert_array_equal(r_rev.season_counts[:, 1],
                                  r.season_counts[:, 2])
    np.testing.assert_array_equal(r_rev.season_counts[:, 2],
                                  r.season_counts[:, 1])


def test_time_reversal_with_async_missing():
    flat = np.array([0.0, 5.0, 1.0, 1.0, 2.0, np.nan,
                     3.0, np.nan, 4.0, np.nan])
    r = mk.tie_corrected_stratified_effect(flat, period=2)
    r_rev = mk.tie_corrected_stratified_effect(flat[::-1], period=2)
    assert r_rev.effect == -r.effect
    assert r_rev.comparable == r.comparable


def test_non_estimable_when_no_comparable_information():
    # Entirely constant series: every pair tied.
    constant = np.ones(360) * 7
    r = mk.tie_corrected_stratified_effect(constant, period=12)
    assert math.isnan(r.effect)
    assert r.estimable is False
    assert not r.season_estimable.any()
    assert np.isnan(r.season_effects).all()
    assert r.comparable == 0
    assert r.tied == 12 * (30 * 29 // 2)
    assert r.tau_a == 0.0

    # Every season has a single observation -> no pairs at all.
    single = np.arange(12, dtype=float)
    r2 = mk.tie_corrected_stratified_effect(single, period=12)
    assert math.isnan(r2.effect) and r2.estimable is False
    assert r2.total_pairs == 0

    # All-NaN input matrix.
    r3 = mk.tie_corrected_stratified_effect(np.full((5, 4), np.nan))
    assert math.isnan(r3.effect) and r3.estimable is False

    # One estimable season plus fully tied seasons: overall is estimable and
    # equals the lone informative stratum.  Matrix is (4 years x 3 strata).
    X = np.array([[1.0, 9.0, 5.0],
                  [2.0, 9.0, 5.0],
                  [3.0, 9.0, 5.0],
                  [4.0, 9.0, 5.0]])
    r4 = mk.tie_corrected_stratified_effect(X)
    assert r4.estimable is True
    assert r4.effect == 1.0
    assert r4.season_estimable.tolist() == [True, False, False]
    assert math.isnan(r4.season_effects[1]) and math.isnan(r4.season_effects[2])


def test_ragged_season_collections_supported():
    seasons = [np.array([1.0, 2.0, 3.0, 4.0]),
               np.array([5.0, 4.0, 3.0]),
               np.array([7.0, 7.0, 7.0, 7.0, 7.0])]
    r = mk.tie_corrected_stratified_effect(seasons)
    assert r.n_strata == 3
    assert r.season_effects[0] == 1.0
    assert r.season_effects[1] == -1.0
    assert math.isnan(r.season_effects[2])
    # pooled S = 6 - 3 = 3, E = 6 + 3 = 9 -> 1/3
    assert r.effect == 1 / 3


def test_alias_api_surface_returns_same_contract():
    names = [
        "stratified_tie_effect",
        "seasonal_tie_corrected_effect",
        "seasonal_tie_corrected_tau",
        "tie_corrected_seasonal_effect",
        "tie_corrected_seasonal_tau",
        "stratified_seasonal_tau",
        "stratified_tie_corrected_tau",
        "seasonal_gamma",
        "seasonal_tau_b",
        "seasonal_effect_size",
        "tie_rank_corrected_seasonal_effect",
    ]
    for name in names:
        fn = getattr(mk, name)
        r = fn(HAND_FLAT, period=HAND_PERIOD)
        assert r.effect == 1.0, name
        assert r.gamma == 1.0, name
        assert r.season_effects.tolist() == [1.0, 1.0], name

    # Convenience attribute aliases on the result object.
    r = mk.tie_corrected_stratified_effect(HAND_FLAT, period=HAND_PERIOD)
    for attr in ("theta", "tie_corrected_tau", "stratified_effect",
                 "pooled_gamma", "n_seasons", "is_estimable",
                 "effective_pairs", "per_season_tau", "seasonal_tau"):
        assert getattr(r, attr) is not None


def test_augmented_seasonal_test_preserves_legacy_results():
    rng = np.random.default_rng(11)
    data = np.arange(360, dtype=float) * 0.05 + rng.integers(0, 4, size=360)
    data[100] = np.nan
    data[200] = np.nan

    legacy = mk.seasonal_test(data, period=12, alpha=0.05)
    augmented = mk.seasonal_tie_corrected_test(data, period=12, alpha=0.05)

    # The nine established fields are exactly the seasonal_test outputs.
    assert augmented.trend == legacy.trend
    assert augmented.h == legacy.h
    assert augmented.p == legacy.p
    assert augmented.z == legacy.z
    assert augmented.Tau == legacy.Tau
    assert augmented.s == legacy.s
    assert augmented.var_s == legacy.var_s
    assert augmented.slope == legacy.slope
    assert augmented.intercept == legacy.intercept

    # New fields are populated and the nested effect result agrees.
    assert augmented.effect == augmented.tie_effect.effect
    assert augmented.Tau_corrected == augmented.effect
    assert augmented.tau == augmented.effect
    assert augmented.tau_a == legacy.Tau
    assert augmented.estimable is True
    np.testing.assert_array_equal(augmented.season_counts,
                                  augmented.tie_effect.season_counts)

    # Test aliases of the augmented entry point.
    for name in ("tie_corrected_seasonal_test",
                 "seasonal_tie_adjusted_test",
                 "tie_rank_corrected_seasonal_test"):
        a = getattr(mk, name)(data, period=12)
        assert a.trend == legacy.trend
        assert a.effect == augmented.effect


def test_augmented_test_all_tied_keeps_significance_compatible():
    data = np.ones(360) * 3
    legacy = mk.seasonal_test(data, period=12)
    augmented = mk.seasonal_tie_corrected_test(data, period=12)

    assert augmented.trend == legacy.trend == "no trend"
    assert augmented.h == legacy.h
    assert bool(augmented.h) is False
    assert augmented.p == legacy.p == 1.0
    assert augmented.z == legacy.z == 0
    assert augmented.Tau == legacy.Tau == 0.0
    assert augmented.s == legacy.s == 0.0
    assert augmented.var_s == legacy.var_s == 0.0
    assert math.isnan(augmented.effect)
    assert augmented.estimable is False


def test_effect_bounds_and_direction_on_synthetic_trends():
    rng = np.random.default_rng(5)
    period = 12
    years = 30
    # Every season has a strong positive year slope (weakest coefficient 0.2
    # per year) plus tiny noise, so nearly all comparable pairs agree.
    slopes = np.linspace(0.2, 1.0, period)
    increasing = (np.arange(years)[:, None] * slopes[None, :]
                  + rng.normal(0, 0.01, (years, period)))
    r_up = mk.tie_corrected_stratified_effect(increasing)
    assert -1.0 <= r_up.effect <= 1.0
    assert r_up.effect > 0.95

    decreasing = -increasing
    r_down = mk.tie_corrected_stratified_effect(decreasing)
    assert r_down.effect == -r_up.effect
    assert r_down.effect < -0.95

    # No systematic direction -> pooled effect near zero.
    noise = rng.normal(size=(years, period))
    r_noise = mk.tie_corrected_stratified_effect(noise)
    assert abs(r_noise.effect) < 0.25


def test_invalid_period_raises():
    with pytest.raises(ValueError):
        mk.tie_corrected_stratified_effect(np.arange(10.0), period=0)


def test_dict_style_indexing_and_alpha_kwarg():
    r = mk.tie_corrected_stratified_effect(HAND_FLAT, period=HAND_PERIOD,
                                           alpha=0.01)
    assert r["effect"] == 1.0
    assert r["Tau"] == 1.0
    assert r["tie_corrected_tau"] == 1.0
    assert r["theta"] == 1.0
    assert r["n_seasons"] == 2
    np.testing.assert_array_equal(r["season_effects"], [1.0, 1.0])
    with pytest.raises(KeyError):
        r["does_not_exist"]
    # Integer/slice tuple indexing still works.
    assert r[0] == 1.0
    assert len(r[:9]) == 9

    w = mk.seasonal_tie_corrected_test(HAND_FLAT, period=HAND_PERIOD,
                                       alpha=0.01)
    assert w["effect"] == 1.0
    assert w["trend"] == w.trend
    assert w["theta"] == 1.0          # delegated to the nested effect result
    assert w["tie_effect"] is w.tie_effect
    assert w[0] == w.trend


def test_seasonal_test_keeps_exact_historical_contract():
    # The established seasonal_test result is untouched: exactly the original
    # nine fields/order and no new attributes attached to the legacy tuple.
    r = mk.seasonal_test(HAND_FLAT, period=HAND_PERIOD)
    assert len(r) == 9
    assert r._fields == ('trend', 'h', 'p', 'z', 'Tau', 's', 'var_s',
                         'slope', 'intercept')
    trend, h, p, z, Tau, s, var_s, slope, intercept = r  # 9-way unpack works
    assert Tau == pytest.approx(4 / 6, abs=1e-15)
    assert not hasattr(r, 'effect')
    assert not hasattr(r, 'tie_effect')

    # The augmented entry point is the supported way to obtain the new effect
    # together with the identical legacy statistics.
    aug = mk.seasonal_tie_corrected_test(HAND_FLAT, period=HAND_PERIOD)
    assert aug[:9] == tuple(r) or all(
        getattr(aug, f) == getattr(r, f) for f in r._fields)
    assert aug.effect == 1.0
    assert aug.tie_effect.season_effects.tolist() == [1.0, 1.0]

    # On tie-heavy random data the standalone effect's tau-a equals the
    # legacy seasonal Tau exactly.
    rng = np.random.default_rng(123)
    data = rng.integers(0, 5, size=360).astype(float)
    rs = mk.seasonal_test(data, period=12)
    re_ = mk.tie_corrected_stratified_effect(data, period=12)
    assert re_.tau_a == rs.Tau
