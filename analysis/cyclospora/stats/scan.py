"""Kulldorff space-time scan statistic (Poisson model) for residual case clusters.

Used by Study 2 to ask whether the non-lettuce cases form separable clusters --
which would favour H6 (several coinciding outbreaks) -- or one diffuse national
elevation, which would favour a shared upstream cause (H7).

The scan enumerates cylinders (a spatial circle of units x a contiguous run of
time periods), scores each by the Poisson log-likelihood ratio against the null
of constant risk, and gets a p-value for the top cylinder by Monte Carlo
replication. Multiple testing across the (very many, heavily overlapping)
candidate cylinders is handled by the standard Kulldorff device: the null
distribution is that of the *maximum* LLR over all cylinders, so the p-value for
the most likely cluster is already family-wise corrected.

Reference: Kulldorff M. "A spatial scan statistic." Commun Stat Theory Methods
26(6):1481-1496, 1997.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Cluster", "ScanResult", "scan_space_time"]

#: Spatial coordinates are planar (x, y).
_N_COORD_DIMS = 2
#: Case input is a (unit, period) matrix.
_MATRIX_NDIM = 2


@dataclass(frozen=True)
class Cluster:
    """One candidate cylinder and its evidence."""

    units: tuple[str, ...]
    period_start: int
    period_end: int  # inclusive
    observed: float
    expected: float
    llr: float
    p_value: float | None = None

    @property
    def relative_risk(self) -> float:
        """Observed/expected inside the cylinder. Not the full Kulldorff RR."""
        return float(self.observed / self.expected) if self.expected > 0 else float("inf")


@dataclass(frozen=True)
class ScanResult:
    most_likely: Cluster | None
    secondary: tuple[Cluster, ...]
    n_replications: int

    @property
    def clusters(self) -> tuple[Cluster, ...]:
        return () if self.most_likely is None else (self.most_likely, *self.secondary)


def _poisson_llr(obs_in: float, exp_in: float, obs_all: float, exp_all: float) -> float:
    """Kulldorff's Poisson LLR, one-sided for elevated risk only."""
    obs_out = obs_all - obs_in
    exp_out = exp_all - exp_in
    if exp_in <= 0 or exp_out <= 0 or obs_in <= 0:
        return 0.0
    # Only score cylinders with higher-than-expected risk inside.
    if obs_in / exp_in <= obs_out / exp_out:
        return 0.0
    llr = obs_in * np.log(obs_in / exp_in)
    if obs_out > 0:
        llr += obs_out * np.log(obs_out / exp_out)
    return float(llr)


def _spatial_windows(
    unit_ids: list[str],
    coords: np.ndarray,
    population: np.ndarray,
    max_population_fraction: float,
) -> list[np.ndarray]:
    """Nested circles around each unit, growing until the population cap is hit."""
    total_pop = population.sum()
    cap = max_population_fraction * total_pop
    windows: list[np.ndarray] = []
    seen: set[frozenset[int]] = set()

    for centre in range(len(unit_ids)):
        d = np.linalg.norm(coords - coords[centre], axis=1)
        order = np.argsort(d, kind="stable")
        running = 0.0
        members: list[int] = []
        for idx in order:
            if running + population[idx] > cap and members:
                break
            members.append(int(idx))
            running += population[idx]
            key = frozenset(members)
            if key not in seen:
                seen.add(key)
                windows.append(np.array(sorted(members), dtype=int))
    return windows


def scan_space_time(
    *,
    unit_ids: list[str],
    coords: np.ndarray,
    cases: np.ndarray,
    population: np.ndarray,
    max_population_fraction: float = 0.5,
    max_temporal_fraction: float = 0.5,
    n_replications: int = 999,
    n_secondary: int = 5,
    rng: np.random.Generator | None = None,
) -> ScanResult:
    """Find the most likely space-time cluster and its Monte Carlo p-value.

    Parameters
    ----------
    unit_ids
        Spatial unit labels, length ``U`` (e.g. state postal codes).
    coords
        ``(U, 2)`` array of unit centroids. Any projection with roughly
        distance-preserving geometry over the study area is fine; the scan only
        uses distances to order neighbours.
    cases
        ``(U, T)`` array of observed counts per unit per time period.
    population
        ``(U,)`` array of population at risk. Held constant across periods.
    max_population_fraction
        Largest circle to consider, as a fraction of total population. Kulldorff's
        default of 0.5 is used; smaller values sharpen small clusters.
    max_temporal_fraction
        Longest time window to consider, as a fraction of the study period.
    n_replications
        Monte Carlo replications for the p-value. The smallest achievable p-value
        is ``1 / (n_replications + 1)``.
    n_secondary
        How many non-overlapping secondary clusters to report. Secondary clusters
        matter here: several separable clusters is the signature of H6.

    Returns
    -------
    ScanResult with the most likely cluster (p-value attached) and secondary
    clusters that share no spatial unit with any higher-ranked cluster.
    """
    rng = rng or np.random.default_rng(20260805)
    cases = np.asarray(cases, dtype=float)
    population = np.asarray(population, dtype=float)
    coords = np.asarray(coords, dtype=float)

    if cases.ndim != _MATRIX_NDIM:
        raise ValueError("cases must be (units, periods)")
    n_units, n_periods = cases.shape
    if len(unit_ids) != n_units:
        raise ValueError("unit_ids length must match cases rows")
    if population.shape != (n_units,):
        raise ValueError("population must be one value per unit")
    if coords.shape != (n_units, _N_COORD_DIMS):
        raise ValueError("coords must be (units, 2)")
    if population.sum() <= 0:
        raise ValueError("total population must be positive")

    total_cases = cases.sum()
    if total_cases <= 0:
        return ScanResult(most_likely=None, secondary=(), n_replications=n_replications)

    # Null expectation: constant risk in space and time, i.e. cases distributed
    # proportional to population, spread evenly over periods. If the season has a
    # strong national trend, pass in pre-adjusted expectations instead -- a purely
    # temporal surge would otherwise show up as a spurious "cluster" everywhere.
    pop_share = population / population.sum()
    expected = np.outer(pop_share, np.full(n_periods, total_cases / n_periods))

    windows = _spatial_windows(unit_ids, coords, population, max_population_fraction)
    max_window = max(1, int(np.floor(max_temporal_fraction * n_periods)))
    time_windows = [
        (start, end)
        for start in range(n_periods)
        for end in range(start, min(n_periods, start + max_window))
    ]

    # Cumulative sums over time make each cylinder an O(1) lookup.
    def _cylinder_totals(matrix: np.ndarray) -> np.ndarray:
        cum = np.zeros((n_units, n_periods + 1), dtype=float)
        cum[:, 1:] = np.cumsum(matrix, axis=1)
        return cum

    exp_cum = _cylinder_totals(expected)

    def _best_over_cylinders(obs_matrix: np.ndarray, collect: bool):
        obs_cum = _cylinder_totals(obs_matrix)
        obs_all = obs_matrix.sum()
        exp_all = expected.sum()
        best_llr = 0.0
        found: list[Cluster] = []
        for members in windows:
            o_run = obs_cum[members].sum(axis=0)
            e_run = exp_cum[members].sum(axis=0)
            for start, end in time_windows:
                o_in = o_run[end + 1] - o_run[start]
                e_in = e_run[end + 1] - e_run[start]
                llr = _poisson_llr(o_in, e_in, obs_all, exp_all)
                if llr <= 0:
                    continue
                best_llr = max(best_llr, llr)
                if collect:
                    found.append(
                        Cluster(
                            units=tuple(unit_ids[i] for i in members),
                            period_start=start,
                            period_end=end,
                            observed=float(o_in),
                            expected=float(e_in),
                            llr=llr,
                        )
                    )
        return best_llr, found

    _, candidates = _best_over_cylinders(cases, collect=True)
    if not candidates:
        return ScanResult(most_likely=None, secondary=(), n_replications=n_replications)
    candidates.sort(key=lambda c: c.llr, reverse=True)

    # Null distribution of the MAXIMUM LLR -- this is what makes the p-value
    # family-wise correct across all the overlapping cylinders we just scored.
    flat_expected = expected.ravel() / expected.sum()
    null_max = np.empty(n_replications, dtype=float)
    for r in range(n_replications):
        replicate = rng.multinomial(round(total_cases), flat_expected)
        replicate = replicate.reshape(n_units, n_periods).astype(float)
        null_max[r], _ = _best_over_cylinders(replicate, collect=False)

    top = candidates[0]
    p_value = float((1 + np.sum(null_max >= top.llr)) / (n_replications + 1))
    most_likely = Cluster(**{**top.__dict__, "p_value": p_value})

    secondary: list[Cluster] = []
    claimed = set(most_likely.units)
    for cand in candidates[1:]:
        if secondary and len(secondary) >= n_secondary:
            break
        if claimed.isdisjoint(cand.units):
            p = float((1 + np.sum(null_max >= cand.llr)) / (n_replications + 1))
            secondary.append(Cluster(**{**cand.__dict__, "p_value": p}))
            claimed.update(cand.units)

    return ScanResult(
        most_likely=most_likely,
        secondary=tuple(secondary),
        n_replications=n_replications,
    )
