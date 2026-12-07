"""Render a fixed completed repetition prefix without modifying production inputs."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

from experiments.envelopes.target_reporting import collect_target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('--repetitions', type=int, default=100)
    args = parser.parse_args()
    result = collect_target(args.project, interim_repetitions=args.repetitions)
    print(f'Interim report: {len(result["included_repetitions"])} / {result["planned_repetitions"]} planned repetitions.')
    print(Path(args.project)/'interim-report')
