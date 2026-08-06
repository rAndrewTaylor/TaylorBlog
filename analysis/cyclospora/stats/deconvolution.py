"""Back-projection of a Cyclospora epi curve to contamination/exposure timing.

Why this is valid here and not for most pathogens
-------------------------------------------------
Cyclospora oocysts are shed unsporulated and need 7-15 days in the environment
before they are infectious, so there is no person-to-person transmission. The
observed case series is therefore a *pure convolution* of independent exposure
events with a delay kernel:

    y[t] = sum_s x[s] * p[t - s]

with no feedback term from y back into x. For a communicable disease that
assumption is false and back-projection has to be coupled to a transmission
model; here it holds outright, which makes plain EM back-projection (Becker,
Watson & Carlin 1991) the right tool.

The estimator is the Richardson-Lucy / EM iteration, optionally with the
smoothing step of Becker & Marschner (EMS) to keep the solution from spiking on
single days -- deconvolution is ill-posed and unregularised EM will happily fit
noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DelayKernel", "back_project", "compose_pmfs", "pmf_from_dict"]


def pmf_from_dict(pmf: dict[int, float], max_delay: int | None = None) -> np.ndarray:
    """Convert a {delay_in_days: probability} mapping to a dense, normalised array.

    Index i of the result is the probability of a delay of exactly i days.
    """
    if not pmf:
        raise ValueError("pmf is empty")
    if min(pmf) < 0:
        raise ValueError("negative delays are not meaningful")
    size = (max_delay if max_delay is not None else max(pmf)) + 1
    dense = np.zeros(size, dtype=float)
    for delay, prob in pmf.items():
        if delay < size:
            dense[delay] = prob
    total = dense.sum()
    if total <= 0:
        raise ValueError("pmf sums to zero")
    return dense / total


def compose_pmfs(*pmfs: np.ndarray) -> np.ndarray:
    """Delay kernel for a chain of independent delays (e.g. incubation then reporting)."""
    if not pmfs:
        raise ValueError("need at least one pmf")
    out = np.asarray(pmfs[0], dtype=float)
    for nxt in pmfs[1:]:
        out = np.convolve(out, np.asarray(nxt, dtype=float))
    return out / out.sum()


@dataclass(frozen=True)
class DelayKernel:
    """A normalised discrete delay distribution over whole days."""

    pmf: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.pmf, dtype=float)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("pmf must be a non-empty 1-D array")
        if np.any(arr < 0):
            raise ValueError("pmf has negative entries")
        total = arr.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("pmf must sum to a positive finite value")
        object.__setattr__(self, "pmf", arr / total)

    @property
    def max_delay(self) -> int:
        return self.pmf.size - 1

    @property
    def mean_delay(self) -> float:
        return float(np.arange(self.pmf.size) @ self.pmf)


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with edge-preserving renormalisation."""
    if window <= 1:
        return x
    kernel = np.ones(window, dtype=float)
    num = np.convolve(x, kernel, mode="same")
    den = np.convolve(np.ones_like(x), kernel, mode="same")
    return num / den


def back_project(
    counts: np.ndarray,
    kernel: DelayKernel,
    *,
    iterations: int = 200,
    smooth_window: int = 7,
    tol: float = 1e-8,
) -> np.ndarray:
    """Estimate the exposure/contamination curve behind an observed case curve.

    Parameters
    ----------
    counts
        Observed cases indexed by day, ``counts[t]`` for day ``t``.
    kernel
        Exposure -> observation delay distribution. For "when was the produce
        contaminated" rather than "when were people exposed", compose the
        incubation and reporting kernels with the sporulation delay too.
    iterations
        Maximum EM iterations.
    smooth_window
        Width of the EMS smoothing step in days. 0 or 1 disables smoothing and
        gives plain Richardson-Lucy, which will overfit daily noise.
    tol
        Stop when the mean absolute change per day falls below this.

    Returns
    -------
    Estimated exposures indexed on the same day grid as ``counts``. Index ``s``
    is the estimated number of exposures on day ``s``; because the kernel has
    positive mean, mass shifts earlier in time relative to ``counts``.

    Notes
    -----
    Exposures in the ``kernel.max_delay`` days at the tail of the window are only
    weakly identified -- the cases they would produce mostly fall outside the
    observation window. Treat the final ``kernel.max_delay`` days of the output
    as unreliable and cut them before interpreting; ``back_project`` does not
    truncate for you because the caller may want the raw estimate.
    """
    y = np.asarray(counts, dtype=float)
    if y.ndim != 1:
        raise ValueError("counts must be 1-D")
    if np.any(y < 0):
        raise ValueError("counts must be non-negative")
    if not np.isfinite(y).all():
        raise ValueError("counts contains non-finite values")

    n = y.size
    p = kernel.pmf
    if y.sum() == 0:
        return np.zeros(n)

    # Column s of the design matrix is the kernel shifted to start at day s, so
    # expected[t] = sum_s x[s] * P[t, s]. Building it explicitly keeps the EM step
    # readable; n is on the order of a few hundred days, so the cost is irrelevant.
    P = np.zeros((n, n), dtype=float)
    for s in range(n):
        end = min(n, s + p.size)
        P[s:end, s] = p[: end - s]

    # Fraction of each exposure day's cases that land inside the window. Without
    # this correction EM inflates late exposures to explain cases it cannot see.
    visible = P.sum(axis=0)
    visible[visible <= 0] = 1.0

    x = np.full(n, y.sum() / n, dtype=float)
    for _ in range(iterations):
        expected = P @ x
        # Days with no expected cases contribute nothing; avoid 0/0.
        ratio = np.divide(y, expected, out=np.zeros_like(y), where=expected > 0)
        x_new = x * (P.T @ ratio) / visible
        if smooth_window > 1:
            x_new = _smooth(x_new, smooth_window)
        delta = float(np.abs(x_new - x).mean())
        x = x_new
        if delta < tol:
            break
    return x
