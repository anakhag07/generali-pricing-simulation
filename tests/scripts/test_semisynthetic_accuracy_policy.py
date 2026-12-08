from copy import deepcopy
import pytest
from scratch.semisynthetic_accuracy_policy import validate_report


def valid_report():
    return dict(included_repetitions=[0, 1], expected_repetitions=[0, 1],
                missing_repetitions=[], audit_failures=[], unresolved_coverage=0,
                calibrated_gap_failures=1, status='unresolved',
                audits=[dict(repetition=0, status='passed', calibrated_gap_failures=0),
                        dict(repetition=1, status='passed', calibrated_gap_failures=1)])


def test_approved_gap_flags_are_retained():
    report = valid_report()
    original = deepcopy(report)
    validate_report(report, [0, 1])
    assert report == original


@pytest.mark.parametrize('field,value', [
    ('missing_repetitions', [2]), ('audit_failures', [{'exception': 'checksum changed'}]),
    ('unresolved_coverage', 1), ('included_repetitions', [0]), ('calibrated_gap_failures', 0),
])
def test_approval_does_not_waive_other_failures(field, value):
    report = valid_report()
    report[field] = value
    with pytest.raises(AssertionError):
        validate_report(report, [0, 1])
