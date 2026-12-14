import numpy as np
from scratch.semisynthetic_production import coverage_summary, mean_interval


def test_unknown_coverage_keeps_repetition_denominator():
    report = coverage_summary([1, 1, 0, -1])
    assert report['denominator'] == 4
    assert report['estimate'] is None
    assert report['full_lower'] == .5 and report['full_upper'] == .75
    assert report['ci_low'] < .5 < .75 < report['ci_high']


def test_coverage_failure_is_an_observed_event():
    report = coverage_summary([1, 0, 0, 0])
    assert report['estimate'] == .25
    assert report['unresolved'] == 0


def test_one_repetition_is_not_a_monte_carlo_interval():
    assert not mean_interval([.1])['mc_interval_available']


def test_paired_difference_cancels_shared_oracle_offset():
    ols = np.array([.1, .2, .4])
    wls = np.array([.11, .19, .38])
    a = mean_interval(wls-ols)
    b = mean_interval((wls+.75)-(ols+.75))
    for key in ['mean', 'ci_low', 'ci_high']:
        np.testing.assert_allclose(a[key], b[key], atol=1e-15)
