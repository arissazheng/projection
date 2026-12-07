"""Re-run the archived TUM pilot and check each move against its saved CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .thin_support_pilot import run

ARCHIVE = Path(__file__).resolve().parent.parent / 'examples' / 'tum_thin_support_pilot.csv'
ANNOTATIONS = Path(__file__).resolve().parent.parent / 'examples' / 'tum_carry_annotations.json'


def mismatches(actual, expected):
    """Return row positions that differ, preserving ordering and empty cells."""
    n = max(len(actual), len(expected))
    differences = []
    for index in range(n):
        if index >= len(actual) or index >= len(expected):
            differences.append(index + 1)
            continue
        observed = {key: str(actual[index][key]) for key in expected[index]}
        if observed != expected[index]:
            differences.append(index + 1)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tum_directory', type=Path, help='Extracted Freiburg 1 desk sequence')
    args = parser.parse_args()
    with ARCHIVE.open(newline='') as stream:
        expected = list(csv.DictReader(stream))
    actual, _ = run(args.tum_directory, ANNOTATIONS)
    differences = mismatches(actual, expected)
    print(f'Compared {len(actual)} replay rows with {len(expected)} archived rows.')
    if differences:
        raise SystemExit(f'Replay differs at 1-indexed row positions: {differences}')
    print('All replay rows match the archive.')


if __name__ == '__main__':
    main()
