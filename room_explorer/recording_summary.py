"""Summarize Room Explorer session recordings for the paper.

Reads events.jsonl from one or more folders in .room-explorer/recordings/ and prints, per session:
hand-tracking coverage, time spent in each pose, grabs, drops, hold durations, and the time from
first pointing at an object to picking it up.

python -m room_explorer.recording_summary .room-explorer/recordings/*  [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load(folder: Path) -> list[dict]:
    path = folder / 'events.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def summarize(folder: Path) -> dict:
    events = load(folder)
    hand = [e for e in events if e['type'] == 'hand' and 'action' not in e]
    actions = [e for e in events if e['type'] == 'hand' and 'action' in e]
    duration = (events[-1]['t'] - events[0]['t']) / 1000 if len(events) > 1 else 0.0
    tracked = [e for e in hand if e.get('landmarks')]
    poses = Counter(e.get('pose') or 'none' for e in tracked)

    grabs = [e for e in actions if e['action'] == 'grab']
    releases = [e for e in actions if e['action'] == 'release']
    holds = [r['t'] - g['t'] for g, r in zip(grabs, releases) if r['t'] >= g['t']]

    # Time from the first sample that highlights an object to the grab of that object.
    aim_times = []
    aiming_since: dict[str, float] = {}
    for e in events:
        if e['type'] != 'hand':
            continue
        if e.get('action') == 'grab':
            start = aiming_since.pop(e['object'], None)
            if start is not None:
                aim_times.append(e['t'] - start)
            aiming_since.clear()
        elif e.get('hovered') and not e.get('held'):
            aiming_since.setdefault(e['hovered'], e['t'])

    median = lambda xs: sorted(xs)[len(xs) // 2] / 1000 if xs else None
    return {
        'session': folder.name,
        'seconds': round(duration, 1),
        'hand_samples': len(hand),
        'hand_tracked_fraction': round(len(tracked) / len(hand), 3) if hand else None,
        **{f'pose_{name}_fraction': round(count / len(tracked), 3) for name, count in sorted(poses.items())},
        'grabs': len(grabs),
        'releases': len(releases),
        'median_hold_s': median(holds),
        'median_aim_to_grab_s': median(aim_times),
        'objects_moved': len({e['object'] for e in grabs}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    rows = [summarize(folder) for folder in args.folders if (folder / 'events.jsonl').is_file()]
    if not rows:
        parser.error('No events.jsonl found in the given folders.')
    for row in rows:
        print(json.dumps(row))
    if args.csv:
        fields = sorted({key for row in rows for key in row}, key=lambda k: (k != 'session', k))
        with args.csv.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
