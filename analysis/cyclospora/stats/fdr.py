"""Benjamini-Hochberg FDR control.

Study 4 fits every pre-registered commodity and every pre-registered origin
region against residual incidence. That is ~20 hypothesis tests on correlated
predictors, so uncorrected p-values would be close to meaningless.
"""

from __future__ import annotations

import numpy as np

__all__ = ["benjamini_hochberg"]


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rejected, q_values)`` for the BH step-up procedure.

    ``q_values`` are the standard monotone-enforced adjusted p-values, so they can
    be reported per-candidate rather than only as a reject/accept decision.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be 1-D")
    if p.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)
    if np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("p_values must all lie in [0, 1]")

    n = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]

    # q_(i) = min over k >= i of (n/k) * p_(k). The reversed cumulative minimum
    # enforces monotonicity; ranks ascend with the sorted p-values.
    ranks = np.arange(1, n + 1, dtype=float)
    q_ranked = np.minimum.accumulate((ranked * n / ranks)[::-1])[::-1]
    q_ranked = np.minimum(q_ranked, 1.0)

    q = np.empty(n, dtype=float)
    q[order] = q_ranked
    return q <= alpha, q
