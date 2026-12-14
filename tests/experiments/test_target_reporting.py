"""Coverage reporting preserves the prespecified repetition denominator."""

import numpy as np
import pytest
from experiments.envelopes.target_reporting import coverage_summary
from experiments.envelopes.core import wilson_interval


def test_unknown_coverage_retains_all_repetitions():
    result = coverage_summary([1, 1, 0, -1])
    assert np.isnan(result['estimate'])
    assert result['denominator'] == 4
    assert result['full_lower'] == .5
    assert result['full_upper'] == .75
    assert result['ci_low'] == wilson_interval(2, 4)[0]
    assert result['ci_high'] == wilson_interval(3, 4)[1]


def test_complete_coverage_uses_repetitions_not_customers():
    result = coverage_summary([1]*190+[0]*10)
    assert result['denominator'] == 200
    assert result['estimate'] == .95
    np.testing.assert_allclose([result['ci_low'], result['ci_high']], wilson_interval(190, 200))


def test_invalid_indicator_is_not_a_failure():
    with pytest.raises(ValueError):
        coverage_summary([1, 2])
