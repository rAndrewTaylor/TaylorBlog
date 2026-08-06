"""Horse-race tests.

The critical behaviours are (a) the true driver wins, and (b) when two predictors
are near-duplicates the result says so instead of picking one and looking
confident. (b) is the realistic case for cilantro/parsley/scallions.
"""

from __future__ import annotations

import numpy as np
import pytest

from cyclospora.stats.fdr import benjamini_hochberg
from cyclospora.stats.horserace import run_horse_race

N_UNITS, N_PERIODS = 30, 20
POPULATION = np.full(N_UNITS, 500_000.0)


def _simulate(driver: np.ndarray, rng: np.random.Generator, beta: float = 0.8) -> np.ndarray:
    z = (driver - driver.mean()) / driver.std()
    rate = np.exp(np.log(20.0) + beta * z)
    return rng.poisson(rate).astype(float)


def test_true_driver_outranks_a_noise_predictor():
    rng = np.random.default_rng(101)
    true_driver = rng.gamma(2.0, 1.0, size=(N_UNITS, N_PERIODS))
    noise = rng.gamma(2.0, 1.0, size=(N_UNITS, N_PERIODS))
    cases = _simulate(true_driver, rng)

    result = run_horse_race(
        residual_cases=cases,
        population=POPULATION,
        exposures={"mexico_central": true_driver, "cilantro": noise},
        families={"mexico_central": "origin", "cilantro": "commodity"},
    )

    ranked = result.ranked
    assert ranked[0].name == "mexico_central"
    assert ranked[0].significant
    assert ranked[0].pseudo_r2 > ranked[-1].pseudo_r2
    assert result.winning_family() == "origin"


def test_collinear_predictors_are_flagged():
    rng = np.random.default_rng(202)
    cilantro = rng.gamma(2.0, 1.0, size=(N_UNITS, N_PERIODS))
    # Parsley ships with cilantro from the same regions in the same weeks.
    parsley = cilantro * 1.1 + rng.normal(0, 0.02, size=cilantro.shape)
    cases = _simulate(cilantro, rng)

    result = run_horse_race(
        residual_cases=cases,
        population=POPULATION,
        exposures={"cilantro": cilantro, "parsley": parsley},
        families={"cilantro": "commodity", "parsley": "commodity"},
    )

    pairs = result.collinear_pairs()
    assert pairs, "near-duplicate predictors must be reported as inseparable"
    names = {pairs[0][0], pairs[0][1]}
    assert names == {"cilantro", "parsley"}
    assert abs(pairs[0][2]) > 0.95


def test_no_family_declared_wins_when_fit_is_a_tie():
    rng = np.random.default_rng(303)
    shared = rng.gamma(2.0, 1.0, size=(N_UNITS, N_PERIODS))
    cases = _simulate(shared, rng)

    result = run_horse_race(
        residual_cases=cases,
        population=POPULATION,
        exposures={"iceberg_lettuce": shared, "mexico_central": shared.copy()},
        families={"iceberg_lettuce": "commodity", "mexico_central": "origin"},
    )
    # Identical predictors cannot favour either family.
    assert result.winning_family() is None


def test_rejects_undeclared_family_and_bad_shapes():
    rng = np.random.default_rng(404)
    x = rng.gamma(2.0, 1.0, size=(N_UNITS, N_PERIODS))
    cases = _simulate(x, rng)

    with pytest.raises(ValueError, match="no family declared"):
        run_horse_race(
            residual_cases=cases,
            population=POPULATION,
            exposures={"basil": x},
            families={},
        )
    with pytest.raises(ValueError, match="expected"):
        run_horse_race(
            residual_cases=cases,
            population=POPULATION,
            exposures={"basil": x[:, :5]},
            families={"basil": "commodity"},
        )


def test_benjamini_hochberg_matches_published_example():
    """The worked example from Benjamini & Hochberg (1995), which rejects 4 of 15."""
    p = np.array([
        0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
        0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0000,
    ])
    rejected, q = benjamini_hochberg(p, alpha=0.05)

    assert rejected.sum() == 4
    assert rejected[:4].all() and not rejected[4:].any()
    assert q[0] == pytest.approx(0.0015, abs=1e-9)
    assert q[3] == pytest.approx(0.035625, abs=1e-9)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)  # monotone in p


def test_benjamini_hochberg_is_unpermuted_by_input_order():
    p = np.array([0.6528, 0.0001, 0.0344, 0.0004])
    _, q = benjamini_hochberg(p)
    shuffle = np.array([2, 0, 3, 1])
    _, q_shuffled = benjamini_hochberg(p[shuffle])
    assert q[shuffle] == pytest.approx(q_shuffled)


def test_benjamini_hochberg_edges():
    rejected, q = benjamini_hochberg(np.array([]))
    assert rejected.size == 0 and q.size == 0
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([0.5, 1.7]))
