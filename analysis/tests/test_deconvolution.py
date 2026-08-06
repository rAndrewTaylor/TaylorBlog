"""Back-projection tests against synthetic data with a known exposure curve.

The test that matters is recovery: convolve a known contamination pulse forward
through the delay kernel, hand the result to back_project, and check it puts the
pulse back where it started. If that fails, Study 3's contamination-timing
estimates -- and the weather coupling in Study 5 that depends on them -- are
worthless.
"""

from __future__ import annotations

import numpy as np
import pytest

from cyclospora.config import INCUBATION_PMF_DAYS, REPORTING_DELAY_PMF_DAYS_PRIOR
from cyclospora.stats.deconvolution import (
    DelayKernel,
    back_project,
    compose_pmfs,
    pmf_from_dict,
)


def _kernel() -> DelayKernel:
    return DelayKernel(
        compose_pmfs(
            pmf_from_dict(INCUBATION_PMF_DAYS),
            pmf_from_dict(REPORTING_DELAY_PMF_DAYS_PRIOR),
        )
    )


def test_pmf_from_dict_normalises():
    pmf = pmf_from_dict({1: 2.0, 3: 2.0})
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf[1] == pytest.approx(0.5)
    assert pmf[3] == pytest.approx(0.5)
    assert pmf[0] == 0.0


def test_compose_pmfs_adds_means():
    a = pmf_from_dict({2: 1.0})
    b = pmf_from_dict({5: 1.0})
    composed = DelayKernel(compose_pmfs(a, b))
    assert composed.mean_delay == pytest.approx(7.0)


def test_kernel_rejects_degenerate_input():
    with pytest.raises(ValueError):
        DelayKernel(np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        DelayKernel(np.array([-1.0, 2.0]))


def test_recovers_a_single_contamination_pulse():
    kernel = _kernel()
    n_days = 200
    truth = np.zeros(n_days)
    truth[60:65] = 400.0  # a five-day contamination event

    observed = np.convolve(truth, kernel.pmf)[:n_days]
    estimate = back_project(observed, kernel, iterations=500, smooth_window=5)

    # Ignore the weakly-identified tail, as the docstring instructs callers to.
    usable = estimate[: n_days - kernel.max_delay]
    peak_day = int(np.argmax(usable))
    assert 58 <= peak_day <= 66, f"pulse recovered at day {peak_day}, expected ~60-65"

    # Mass should concentrate in the true window rather than smear across the season.
    in_window = usable[55:70].sum()
    assert in_window / usable.sum() > 0.7


def test_recovers_two_separated_pulses():
    """Separable contamination events must stay separable -- this is what lets
    Study 5 line contamination timing up against distinct weather events."""
    kernel = _kernel()
    n_days = 260
    truth = np.zeros(n_days)
    truth[40:45] = 300.0
    truth[140:145] = 300.0

    observed = np.convolve(truth, kernel.pmf)[:n_days]
    estimate = back_project(observed, kernel, iterations=600, smooth_window=5)
    usable = estimate[: n_days - kernel.max_delay]

    first = usable[20:70]
    second = usable[120:170]
    trough = usable[80:110]

    assert first.max() > 3 * trough.max()
    assert second.max() > 3 * trough.max()


def test_shifts_mass_earlier_than_observed():
    kernel = _kernel()
    days = np.arange(200)
    observed = np.exp(-((days - 120) ** 2) / (2 * 15**2)) * 100

    estimate = back_project(observed, kernel, iterations=300)
    usable = estimate[: 200 - kernel.max_delay]

    obs_centroid = float(days @ observed / observed.sum())
    est_centroid = float(np.arange(usable.size) @ usable / usable.sum())
    # Exposure precedes reporting by roughly the kernel's mean delay.
    assert est_centroid < obs_centroid - 0.5 * kernel.mean_delay


def test_zero_counts_give_zero_exposures():
    assert np.all(back_project(np.zeros(50), _kernel()) == 0)


def test_rejects_bad_counts():
    kernel = _kernel()
    with pytest.raises(ValueError):
        back_project(np.array([1.0, -2.0, 3.0]), kernel)
    with pytest.raises(ValueError):
        back_project(np.array([1.0, np.nan]), kernel)
    with pytest.raises(ValueError):
        back_project(np.zeros((2, 2)), kernel)
