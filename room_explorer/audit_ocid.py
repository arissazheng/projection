"""Inventory matching ARID20 tabletop modalities in a full OCID tar or prefix."""
from __future__ import annotations

import argparse
import asyncio
import json
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath


MODALITIES = {'rgb', 'depth', 'label', 'pcd'}


def inventory(archive, *, allow_prefix=False):
    frames = defaultdict(set)
    truncated = False
    with tarfile.open(archive, 'r|gz') as stream:
        try:
            for member in stream:
                parts = PurePosixPath(member.name).parts
                if not member.isfile() or len(parts) < 7 or parts[-6:-4] != ('ARID20', 'table'):
                    continue
                view, sequence, modality, filename = parts[-4:]
                if view not in {'top', 'bottom'} or modality not in MODALITIES:
                    continue
                # Consume the member before counting it; a prefix can cut a payload.
                with stream.extractfile(member) as data:
                    if len(data.read()) != member.size:
                        raise tarfile.ReadError('Incomplete data member')
                frames[(view, sequence, PurePosixPath(filename).stem)].add(modality)
        except (EOFError, tarfile.ReadError):
            if not allow_prefix:
                raise
            truncated = True
    return frames, truncated


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--allow-prefix', action='store_true')
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--table', default='ocid-arid20-table-prefix-audit')
    args = parser.parse_args()
    frames, truncated = inventory(args.archive, allow_prefix=args.allow_prefix)
    rows = []
    for view in ('top', 'bottom'):
        group = {key: mods for key, mods in frames.items() if key[0] == view}
        usable = [key for key, mods in sorted(group.items()) if MODALITIES <= mods]
        rows.append(dict(view=view, archive_prefix=truncated, frame_keys=len(group),
                         rgb_depth_mask=sum({'rgb', 'depth', 'label'} <= mods for mods in group.values()),
                         all_modalities=len(usable)))
        print(view, 'complete frame keys:', usable)
    print(json.dumps(rows, indent=2))
    if args.capture:
        import qualia
        receipt = await qualia.table(args.table,
                                     title='Modality completeness in sampled OCID archive').write(rows, row_ids=[r['view'] for r in rows])
        print(receipt['claim_id'])


if __name__ == '__main__':
    asyncio.run(main())
