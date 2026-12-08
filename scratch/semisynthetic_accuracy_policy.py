"""Apply the user's approved accuracy-reporting policy without changing numerics.

Finite certified gap-target misses are retained as accuracy flags. Missing work,
failed replay, changed artifacts, infeasibility and unresolved coverage still fail.
The original numerical driver, strict auditor and their contracts stay frozen.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys

from experiments.provenance import file_record, write_json_atomic
from scratch.semisynthetic_target_supremum import DEFAULT_CONFIG, checked, load, read
from scratch.semisynthetic_production import operations_check, require_gate


def check_policy(output):
    path = output.parent/'launch/accuracy-reporting-policy.json'
    policy = read(path)
    assert policy['user_approved'] is True
    assert policy['policy'] == 'retain_finite_gap_target_misses_without_blocking_execution'
    assert policy['unchanged_gap_target'] == 1e-6
    checked(policy['numerical_contract'])
    checked(policy['original_operations_contract'])
    for source in policy['sources']:
        checked(source)
    operations_check(output)
    return policy, file_record(path)


def validate_report(report, expected):
    """The approved exception applies only to finite accuracy-target misses."""
    assert report['included_repetitions'] == expected
    assert report['expected_repetitions'] == expected
    assert not report['missing_repetitions']
    assert not report['audit_failures']
    assert report['unresolved_coverage'] == 0
    assert len(report['audits']) == len(expected)
    assert [a['repetition'] for a in report['audits']] == expected
    assert all(a['status'] == 'passed' for a in report['audits'])
    assert report['calibrated_gap_failures'] == sum(a['calibrated_gap_failures'] for a in report['audits'])
    if report['calibrated_gap_failures']:
        assert report['status'] == 'unresolved'
    else:
        assert report['status'] == 'passed'


def verify_saved_artifacts(report):
    gaps, flags, count = [], 0, 0
    for audit in report['audits']:
        summary = read(checked(audit['summary']))
        assert summary['all_feasible'] and summary['completed_arms'] == 15
        assert len(summary['arms']) == 15
        for arm in summary['arms']:
            checked(arm['allocation']); checked(arm['calibration']['band'])
            assert arm['feasible'] and arm['selected_acceptance'] >= .88
            assert -.1-1e-12 <= arm['selected_min_action'] <= arm['selected_max_action'] <= .2+1e-12
            for value in [arm['global_gap_upper_bound'], arm['selected_objective'],
                          arm['selected_true_profit'], arm['certificate']['upper_bound']]:
                assert math.isfinite(value)
            gap = arm['global_gap_upper_bound']
            assert gap >= 0
            assert arm['global_gap_pass'] == (gap <= 1e-6)
            gaps.append(gap); flags += int(not arm['global_gap_pass']); count += 1
    assert flags == report['calibrated_gap_failures']
    return dict(allocations=count, gap_target_misses=flags, maximum_certified_gap=max(gaps))


def release(output):
    policy, policy_record = check_policy(output)
    strict_path = checked(policy['strict_validation_gate'])
    report = read(strict_path)
    validate_report(report, list(range(5)))
    assert report['operations_contract']['sha256'] == file_record(output.parent/'launch/production-contract.json')['sha256']
    assert report['numerical_contract']['sha256'] == file_record(output/'contract.json')['sha256']
    assert report['resume_check']['status'] == 'passed'
    evidence = verify_saved_artifacts(report)
    gate = {**report, 'status': 'passed',
        'status_semantics': 'Permission to execute under the user-approved reporting policy; accuracy flags remain unresolved.',
        'accuracy_status': report['status'], 'strict_validation_gate': file_record(strict_path),
        'approved_accuracy_policy': policy_record, 'release_evidence': evidence}
    write_json_atomic(output.parent/'launch/validation-gate.json', gate)
    require_gate(output)
    print({'execution_gate': 'passed', 'accuracy_status': report['status'], **evidence}, flush=True)


def collect(output):
    _, policy_record = check_policy(output)
    config = read(DEFAULT_CONFIG)
    # Run the frozen collector. It deliberately exits nonzero on accuracy flags;
    # accept that outcome only after checking its complete, unchanged audit record.
    result = subprocess.run([sys.executable, '-m', 'scratch.semisynthetic_production', '--stage', 'collect'])
    destination = output.parent/'report'
    report_path = destination/'verification.json'
    report = read(report_path)
    validate_report(report, list(range(config['repetitions'])))
    assert report['complete'] is True and report['planned_repetitions'] == config['repetitions']
    assert result.returncode == (1 if report['calibrated_gap_failures'] else 0)
    evidence = verify_saved_artifacts(report)
    status = 'complete_with_accuracy_flags' if evidence['gap_target_misses'] else 'complete'
    execution = dict(experiment='Semisynthetic experiment', status=status,
        repetitions=config['repetitions'], frozen_audit=file_record(report_path),
        accuracy_target_met=not bool(evidence['gap_target_misses']),
        user_approved_policy=policy_record, frozen_collector_exit_code=result.returncode,
        note='Every gap bound and target-miss flag is retained in verification.json and per_repetition_metrics.csv.',
        **evidence)
    write_json_atomic(destination/'execution-status.json', execution)
    with (destination/'RESULTS.txt').open('a') as stream:
        stream.write(f'Execution status: {status}; continuation with finite gap-target misses was explicitly approved.\n')
    print(execution, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['release', 'collect'], required=True)
    args = parser.parse_args()
    config = read(DEFAULT_CONFIG)
    output = Path(config['output'])
    load(config, output)
    if args.stage == 'release':
        release(output)
    else:
        collect(output)


if __name__ == '__main__':
    main()
