"""Fetch prespecified HILO checksums-verified ZIP members, without a full download."""
import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError
from zipfile import ZipFile

from tqdm import tqdm

from room_explorer.public_zip_range import RangeReader

URL = 'https://zenodo.org/records/15263380/files/HILO_Dataset.zip?download=1&purpose=mesh-reference'
SIZE = 39463178421
SCENES = ('scene_00_s0_c1', 'scene_13_s0_c1', 'scene_48_s0_c1')
ELEVATION = 7


def fetch(out, budget, scenes):
    stream = RangeReader(URL, SIZE, budget * 2**20)
    with ZipFile(stream) as archive:
        names = set(archive.namelist())
        root = 'HILO_Dataset'
        folder = f'{root}/HILO_Scenes'
        models = f'{root}/HILO_Objects/simplified'
        calib = [next(n for n in names if n.startswith(folder + '/') and n.endswith(f'params_arc{ids}.json'))
                 for ids in ('0123', '4567')]
        files = set(calib)
        for scene in scenes:
            prefix = f'{folder}/{scene}'
            pose_name = f'{prefix}/object_pose_wrt_arc0_image7.json'
            object_poses = json.loads(archive.read(pose_name))
            files.update(f'{models}/{obj["Model"]}_simplified.obj' for obj in object_poses)
            files.update([pose_name, f'{prefix}/camera_poses.json', f'{prefix}/arc0_image7_wrt_table.json'])
            files.update(f'{prefix}/depth_undistorted/arc{i}_image{ELEVATION}.png' for i in range(8))
        missing = files - names
        if missing:
            raise FileNotFoundError(sorted(missing))
        for name in tqdm(sorted(files, key=lambda n: archive.getinfo(n).header_offset), desc='Checksummed HILO members'):
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.stat().st_size == archive.getinfo(name).file_size:
                continue
            try:
                payload = archive.read(name)
            except CalledProcessError as error:
                if error.returncode not in (28, 35, 52, 56):
                    raise
                payload = archive.read(name)
            target.write_bytes(payload)
    print(f'{len(files)} members; {stream.downloaded / 2**20:.1f} MiB transferred')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--budget-mib', type=int, default=128)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    args = p.parse_args()
    fetch(args.out, args.budget_mib, args.scenes)


if __name__ == '__main__':
    main()
