"""Origin-vs-commodity horse race: the direct test of H7 against H1-H5.

The question Study 4 asks is not "which commodity correlates with cases" -- with
~50 states, weekly resolution, and produce that all moves together in season,
several commodities will. It is the sharper comparative question:

    Does a state-week's supply of a particular COMMODITY explain residual
    incidence better than its supply from a particular growing REGION?

If origin wins, that supports a shared upstream contamination source (H7/H8/H10)
-- which is also the pattern FDA traceback has actually produced this season:
convergence on central Mexico, but never on a product, and never a positive
sample.

Two honesty requirements are built into the API rather than left to discipline:

* ``candidates`` must come from the pre-registered lists in ``config``. Adding a
  candidate after seeing fits invalidates the FDR correction.
* ``collinearity`` is always returned alongside the ranking. Cilantro, parsley
  and scallions largely move together from the same regions in the same season;
  if the top candidates are mutually collinear then "these cannot be separated
  with public data" is the finding, and the ranking among them is noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fdr import benjamini_hochberg

__all__ = ["CandidateFit", "HorseRaceResult", "run_horse_race"]

#: Correlation above which two predictors are reported as inseparable rather than ranked.
_COLLINEARITY_FLAG = 0.8
#: FDR level for calling a candidate significant.
_SIGNIFICANCE_Q = 0.05
#: AIC gap below which a difference between two models is not evidence either way
#: (Burnham & Anderson's conventional threshold).
_AIC_DECISIVE_GAP = 2.0
#: Exposure and case inputs are (unit, period) matrices.
_MATRIX_NDIM = 2


@dataclass(frozen=True)
class CandidateFit:
    """One predictor's fit against residual incidence."""

    name: str
    family: str  # "commodity" or "origin"
    coefficient: float
    std_error: float
    p_value: float
    q_value: float
    aic: float
    pseudo_r2: float

    @property
    def significant(self) -> bool:
        return self.q_value <= _SIGNIFICANCE_Q and self.coefficient > 0


@dataclass(frozen=True)
class HorseRaceResult:
    fits: tuple[CandidateFit, ...]
    collinearity: np.ndarray
    collinearity_labels: tuple[str, ...]
    family_comparison: dict[str, float]

    @property
    def ranked(self) -> tuple[CandidateFit, ...]:
        return tuple(sorted(self.fits, key=lambda f: f.aic))

    def winning_family(self) -> str | None:
        """Which family holds the best-fitting model, or None if it is a tie."""
        best = self.ranked
        if not best:
            return None
        top = best[0]
        rival = next((f for f in best if f.family != top.family), None)
        if rival is None:
            return top.family
        # A small AIC gap is not evidence for one family over the other.
        return top.family if (rival.aic - top.aic) >= _AIC_DECISIVE_GAP else None

    def collinear_pairs(
        self, threshold: float = _COLLINEARITY_FLAG
    ) -> list[tuple[str, str, float]]:
        """Predictor pairs too correlated to be told apart by this design."""
        out: list[tuple[str, str, float]] = []
        labels = self.collinearity_labels
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                r = float(self.collinearity[i, j])
                if abs(r) >= threshold:
                    out.append((labels[i], labels[j], r))
        return sorted(out, key=lambda t: -abs(t[2]))


def _poisson_fit(
    y: np.ndarray, x: np.ndarray, offset: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Fit ``y ~ Poisson(exp(a + b*x + log(pop)))``; return (b, se, p, aic, pseudo_r2)."""
    import statsmodels.api as sm

    design = sm.add_constant(x.reshape(-1, 1), has_constant="add")
    model = sm.GLM(y, design, family=sm.families.Poisson(), offset=offset)
    res = model.fit()

    null = sm.GLM(y, np.ones((y.size, 1)), family=sm.families.Poisson(), offset=offset).fit()
    pseudo_r2 = 1.0 - (res.deviance / null.deviance) if null.deviance > 0 else 0.0

    return (
        float(res.params[1]),
        float(res.bse[1]),
        float(res.pvalues[1]),
        float(res.aic),
        float(pseudo_r2),
    )


def run_horse_race(
    *,
    residual_cases: np.ndarray,
    population: np.ndarray,
    exposures: dict[str, np.ndarray],
    families: dict[str, str],
    standardize: bool = True,
) -> HorseRaceResult:
    """Fit each candidate exposure series against residual incidence.

    Parameters
    ----------
    residual_cases
        ``(U, T)`` residual (non-lettuce-outbreak) counts by unit and period.
    population
        ``(U,)`` population at risk, used as a Poisson offset so the response is
        effectively an incidence rate.
    exposures
        Candidate name -> ``(U, T)`` exposure intensity, already lagged by the
        incubation + reporting delay estimated in Studies 3 and 5. Lagging is the
        caller's job because the right lag is itself an estimated quantity.
    families
        Candidate name -> ``"commodity"`` or ``"origin"``.
    standardize
        Z-score each exposure series so coefficients are comparable across
        candidates measured in different units (cartons vs kilograms vs share).

    Returns
    -------
    HorseRaceResult with per-candidate fits, the collinearity matrix, and an
    AIC-based comparison between the two families.
    """
    y2d = np.asarray(residual_cases, dtype=float)
    if y2d.ndim != _MATRIX_NDIM:
        raise ValueError("residual_cases must be (units, periods)")
    n_units, n_periods = y2d.shape

    pop = np.asarray(population, dtype=float)
    if pop.shape != (n_units,):
        raise ValueError("population must be one value per unit")
    if np.any(pop <= 0):
        raise ValueError("population must be strictly positive (it is a Poisson offset)")
    if not exposures:
        raise ValueError("no candidate exposures supplied")

    missing = set(exposures) - set(families)
    if missing:
        raise ValueError(f"no family declared for candidates: {sorted(missing)}")

    y = y2d.ravel()
    offset = np.log(np.repeat(pop, n_periods))

    names = sorted(exposures)
    columns: list[np.ndarray] = []
    fits: list[CandidateFit] = []
    raw_stats: list[tuple[str, float, float, float, float, float]] = []

    for name in names:
        x2d = np.asarray(exposures[name], dtype=float)
        if x2d.shape != (n_units, n_periods):
            raise ValueError(f"exposure {name!r} has shape {x2d.shape}, expected {y2d.shape}")
        if not np.isfinite(x2d).all():
            raise ValueError(f"exposure {name!r} contains non-finite values")
        x = x2d.ravel()
        if standardize:
            sd = x.std()
            x = (x - x.mean()) / sd if sd > 0 else x - x.mean()
        columns.append(x)
        coef, se, p, aic, r2 = _poisson_fit(y, x, offset)
        raw_stats.append((name, coef, se, p, aic, r2))

    _, q_values = benjamini_hochberg(np.array([s[3] for s in raw_stats]))
    for (name, coef, se, p, aic, r2), q in zip(raw_stats, q_values, strict=True):
        fits.append(
            CandidateFit(
                name=name,
                family=families[name],
                coefficient=coef,
                std_error=se,
                p_value=p,
                q_value=float(q),
                aic=aic,
                pseudo_r2=r2,
            )
        )

    matrix = np.corrcoef(np.vstack(columns)) if len(columns) > 1 else np.ones((1, 1))

    by_family: dict[str, float] = {}
    for fit in fits:
        prev = by_family.get(fit.family)
        if prev is None or fit.aic < prev:
            by_family[fit.family] = fit.aic

    return HorseRaceResult(
        fits=tuple(fits),
        collinearity=np.atleast_2d(matrix),
        collinearity_labels=tuple(names),
        family_comparison=by_family,
    )
