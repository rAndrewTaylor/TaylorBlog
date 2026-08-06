"""Scan statistic tests: inject a cluster, check the scan finds it and only it."""

from __future__ import annotations

import numpy as np
import pytest

from cyclospora.stats.scan import scan_space_time

# A crude 4x4 lattice of "states" so neighbour ordering is unambiguous.
UNIT_IDS = [f"U{i:02d}" for i in range(16)]
COORDS = np.array([[i % 4, i // 4] for i in range(16)], dtype=float)
POPULATION = np.full(16, 1_000_000.0)
N_PERIODS = 12


def _baseline(rng: np.random.Generator, rate: float = 10.0) -> np.ndarray:
    return rng.poisson(rate, size=(16, N_PERIODS)).astype(float)


def test_finds_an_injected_space_time_cluster():
    rng = np.random.default_rng(7)
    cases = _baseline(rng)
    # Hot corner (units 0, 1, 4, 5) during periods 5-8.
    hot_units = [0, 1, 4, 5]
    for u in hot_units:
        cases[u, 5:9] += 90.0

    result = scan_space_time(
        unit_ids=UNIT_IDS,
        coords=COORDS,
        cases=cases,
        population=POPULATION,
        n_replications=199,
        rng=np.random.default_rng(11),
    )

    assert result.most_likely is not None
    top = result.most_likely
    assert top.p_value is not None and top.p_value <= 0.01
    assert top.relative_risk > 1.0

    # The detected cylinder should be dominated by the units we actually spiked.
    detected = set(top.units)
    injected = {UNIT_IDS[u] for u in hot_units}
    assert len(detected & injected) >= 3
    assert top.period_start <= 6 and top.period_end >= 7


def test_homogeneous_risk_yields_no_significant_cluster():
    rng = np.random.default_rng(3)
    cases = _baseline(rng, rate=25.0)

    result = scan_space_time(
        unit_ids=UNIT_IDS,
        coords=COORDS,
        cases=cases,
        population=POPULATION,
        n_replications=199,
        rng=np.random.default_rng(5),
    )

    # Under the null the top cylinder should not look surprising.
    assert result.most_likely is None or result.most_likely.p_value > 0.05


def test_two_separate_clusters_are_reported_separately():
    """H6 (several coinciding outbreaks) shows up as separable secondary clusters,
    so the scan has to actually report non-overlapping runners-up."""
    rng = np.random.default_rng(23)
    cases = _baseline(rng)
    for u in (0, 1):  # top-left, early
        cases[u, 1:4] += 120.0
    for u in (14, 15):  # bottom-right, late
        cases[u, 8:11] += 120.0

    result = scan_space_time(
        unit_ids=UNIT_IDS,
        coords=COORDS,
        cases=cases,
        population=POPULATION,
        max_population_fraction=0.25,
        n_replications=199,
        n_secondary=3,
        rng=np.random.default_rng(29),
    )

    assert result.most_likely is not None
    assert result.secondary, "expected a non-overlapping secondary cluster"

    covered = set(result.most_likely.units)
    for cluster in result.secondary:
        assert covered.isdisjoint(cluster.units)
        covered.update(cluster.units)

    found = set(result.most_likely.units).union(*(set(c.units) for c in result.secondary))
    assert found & {"U00", "U01"}
    assert found & {"U14", "U15"}


def test_no_cases_returns_empty_result():
    result = scan_space_time(
        unit_ids=UNIT_IDS,
        coords=COORDS,
        cases=np.zeros((16, N_PERIODS)),
        population=POPULATION,
        n_replications=9,
    )
    assert result.most_likely is None
    assert result.clusters == ()


def test_validates_shapes():
    with pytest.raises(ValueError):
        scan_space_time(
            unit_ids=UNIT_IDS,
            coords=COORDS,
            cases=np.zeros((3, N_PERIODS)),
            population=POPULATION,
            n_replications=9,
        )
    with pytest.raises(ValueError):
        scan_space_time(
            unit_ids=UNIT_IDS,
            coords=COORDS[:, :1],
            cases=np.zeros((16, N_PERIODS)),
            population=POPULATION,
            n_replications=9,
        )
