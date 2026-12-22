#!/usr/bin/env python3
"""Selectively unpack nuScenes + Occ3D and prepare PriorOcc4D-next.

Run from the PriorOcc repository, e.g.
  python tools/prepare_nuscenes_next.py --autodl --stage list
  python tools/prepare_nuscenes_next.py --autodl /mnt/occ/gts.zip
  python tools/prepare_nuscenes_next.py /mnt/archives --dry-run
  python tools/prepare_nuscenes_next.py /mnt/archives
  python tools/prepare_nuscenes_next.py --stage verify
Only use your own trusted local info PKLs. No PKLs are extracted from archives.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import pickle
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile


ROOT = Path('data/nuscenes')
TAG = 'bevdetv2-nuscenes'
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
TABLES = {t + '.json' for t in (
    'category attribute visibility instance sensor calibrated_sensor ego_pose '
    'log scene sample sample_data sample_annotation map').split()}
PARTS = ('meta', 'cameras', 'lidar', 'occ', 'priors')
FORMATS = ('.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz2', '.tar.xz', '.txz', '.zip')
VERSIONS = ('v1.0-trainval', 'v1.0-mini', 'v1.0-test')


AUTODL_PUBLIC = (Path('/root/autodl-pub'), Path('/autodl-pub/data'))
AUTODL_DISKS = {'fs': Path('/root/autodl-fs'), 'local': Path('/root/autodl-tmp')}


def mounted(disk):
    # A Docker bind mount can share a device with its parent.
    disk = disk.resolve()
    mounts = Path('/proc/self/mountinfo')
    return disk.is_dir() and (disk.is_mount() or (mounts.is_file() and any(
        line.split()[4] == str(disk) for line in mounts.read_text().splitlines())))


def autodl_inputs(version):
    # Discover by archive basename. Different machines can expose different parents.
    for parent in AUTODL_PUBLIC:
        public = parent / 'nuScenes'
        if not public.is_dir() and parent.is_dir():
            public = next((p for p in parent.iterdir()
                           if p.name.lower() == 'nuscenes' and p.is_dir()), public)
        if not public.is_dir():
            continue
        selected = []
        split = version.split('-')[-1]
        for f in public.rglob('*'):
            name = f.name.lower()
            if not name.endswith(FORMATS) or not f.is_file():
                continue
            if any(word in name for word in ('lidarseg', 'panoptic', 'can_bus', 'map-expansion')):
                continue
            if split in name or 'occ3d' in name or name.startswith('gts'):
                selected.append(f)
        if any(split in f.name.lower() for f in selected):
            print(f'Public source: {public}')
            return selected
    raise ValueError(f'No public {version} archives found. Copy the instance path from '
                     'AutoDL 公开数据 and pass it as a source with --data-root instead of --autodl.')


def check_mount(root, listing):
    for disk in AUTODL_DISKS.values():
        if disk.resolve() != root and disk.resolve() not in root.parents:
            continue
        if not mounted(disk):
            msg = f'{disk} is not mounted. Check AutoDL storage and restart the instance.'
            if not listing:
                raise ValueError(msg)
            print(f'WARNING: {msg}')
        else:
            print(f'{disk}: {shutil.disk_usage(disk).free/2**30:.1f} GiB free (check account quota)')


def select_member(name, version):
    """Return a canonical relative output path, never an archive-supplied prefix."""
    if name.startswith('/') or '\\' in name or '\0' in name:
        return None
    parts = PurePosixPath(name).parts
    if len(parts) < 2 or '..' in parts or 'sweeps' in parts or '__MACOSX' in parts:
        return None
    if any(other in parts for other in VERSIONS if other != version):
        return None
    parent, base = parts[-2:]
    if ((parent == version and base in TABLES)
            or (parent == 'maps' and base.lower().endswith('.png'))):
        return 'meta', Path(parent, base)
    if len(parts) < 3:
        return None
    folder = parts[-3]
    if folder == 'samples':
        if parent in CAMERAS and base.lower().endswith(('.jpg', '.jpeg')):
            return 'cameras', Path(folder, parent, base)
        if parent == 'LIDAR_TOP' and base.endswith('.pcd.bin'):
            return 'lidar', Path(folder, parent, base)
        if (len(parts) >= 4 and parts[-4] == 'seg_2d_labels'
                and parent in CAMERAS and base.endswith('.png')):
            return 'priors', Path('seg_2d_labels', folder, parent, base)
    if (base == 'labels.npz' and re.fullmatch(r'scene-\d{4}', folder)
            and re.fullmatch(r'[a-fA-F0-9]{32}', parent)):
        return 'occ', Path('gts', folder, parent, base)
    return None


def find_archives(inputs, version):
    found = set()
    for item in inputs:
        if not item.exists():
            raise FileNotFoundError(item)
        if item.is_dir() and item.name == 'gts':
            found.add(item.resolve())
            continue
        for f in item.rglob('*') if item.is_dir() else (item,):
            name = f.name.lower()
            if not name.endswith(FORMATS) or not f.is_file():
                if f == item:
                    raise ValueError(f'Unsupported archive: {item}')
                continue
            if not any(name.startswith(v) for v in VERSIONS if v != version):
                found.add(f.resolve())
    if inputs and not found:
        raise ValueError(f'No supported archives for {version}: {inputs}')
    return sorted(found)


def members(archive):
    if archive.is_dir():
        for f in archive.glob('scene-*/*/labels.npz'):
            if f.is_file() and not f.is_symlink():
                yield f.relative_to(archive).as_posix(), f.stat().st_size, lambda: f.open('rb')
    elif archive.suffix.lower() == '.zip':
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                kind = stat.S_IFMT(m.external_attr >> 16)
                if not m.is_dir() and kind in (0, stat.S_IFREG):
                    yield m.filename, m.file_size, lambda: z.open(m)
    else:
        with tarfile.open(archive, 'r:*') as t:
            for m in t:
                if m.isfile():
                    yield m.name, m.size, lambda: t.extractfile(m)
                t.members.clear()  # The nuScenes blobs contain millions of sweeps.


def destination(root, rel):
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'Refusing symlink inside extraction target: {path}')
    return path


@contextmanager
def atomic_write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as f:
        try:
            yield f
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def unpack(archive, root, version, parts, preview):
    """Skip completed compressed archives when their selected files are intact."""
    info = archive.stat()
    key = (str(archive), info.st_size, info.st_mtime_ns, version, sorted(parts), 1)
    digest = hashlib.sha256(repr(key).encode()).hexdigest()
    manifest = destination(root, Path('.priorocc', digest + '.json'))
    if not archive.is_dir() and manifest.is_file():
        records = json.loads(manifest.read_text())
        if all((root / rel).is_file() and (root / rel).stat().st_size == size
               for rel, size in records):
            print(f'[cached] {archive.name}: {len(records)} files', flush=True)
            return 0
    print(f'[scan] {archive}', flush=True)
    records, counts = [], Counter()
    nbytes = reused = 0
    for name, size, opener in members(archive):
        selected = select_member(name, version)
        if not selected or selected[0] not in parts:
            continue
        group, rel = selected
        if not size:
            raise ValueError(f'Empty archive member: {name}')
        target = destination(root, rel)
        records.append((rel.as_posix(), size))
        counts[group] += 1
        if target.exists():
            if not target.is_file() or target.stat().st_size != size:
                raise ValueError(f'Size conflict, existing file preserved: {target}')
            reused += 1
            continue
        nbytes += size
        if not preview:
            with opener() as src, atomic_write(target) as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
                if out.tell() != size:
                    raise IOError(f'Incomplete member: {name}')
    if not preview and not archive.is_dir():
        with atomic_write(manifest) as out:
            out.write(json.dumps(records).encode())
    print(f'  {dict(counts)} reused={reused}, new={nbytes/2**30:.3f} GiB', flush=True)
    return nbytes


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def check_raw(version):
    """Catch missing blobs and missing Occ3D before invoking expensive jobs."""
    meta = ROOT / version
    missing = sorted(t for t in TABLES if not nonempty(meta / t))
    if missing:
        raise ValueError(f'Missing {meta} metadata: {missing}')
    for entry in json.loads((meta / 'map.json').read_text()):
        if not nonempty(ROOT / entry['filename']):
            raise ValueError(f"Missing map: {entry['filename']}")
    scenes = {s['token']: s['name'] for s in json.loads((meta / 'scene.json').read_text())}
    samples = json.loads((meta / 'sample.json').read_text())
    if not scenes or not samples:
        raise ValueError(f'Empty metadata: {meta}')
    labels = {s['token']: ROOT / 'gts' / scenes[s['scene_token']] / s['token'] / 'labels.npz'
              for s in samples}
    missing = [p for p in labels.values() if not nonempty(p)]
    if missing:
        raise ValueError(f'Missing {len(missing)} Occ3D labels, e.g. {missing[0]}. '
                         'Supply the separate Occ3D nuScenes gts archive or extracted gts/.')
    for sensor in (*CAMERAS, 'LIDAR_TOP'):
        folder = ROOT / 'samples' / sensor
        if not folder.is_dir() or sum(1 for p in folder.iterdir() if p.is_file()) < len(labels):
            raise ValueError(f'Incomplete {folder}, expected at least {len(labels)} keyframes')
    return labels


def info_path(folder, split, forecast=False):
    suffix = '_forecast_2s' if forecast else ''
    return folder / f'{TAG}_infos_{split}{suffix}.pkl'


def build_indices(version, rebuild):
    """Use repository converters. Publish only complete index files."""
    splits = ('train', 'val')
    base = [info_path(ROOT, s) for s in splits]
    forecast = [info_path(ROOT, s, True) for s in splits]
    new_base = rebuild or not all(map(nonempty, base))
    if not new_base and all(map(nonempty, forecast)) and (
            min(f.stat().st_mtime_ns for f in forecast) >=
            max(f.stat().st_mtime_ns for f in base)):
        return
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='.next-') as name:
        tmp = Path(name)
        flags = ['--root-path', str(ROOT), '--version', version,
                 '--extra-tag', tmp.name + '/' + TAG]
        env = dict(os.environ, PYTHONPATH=str(Path.cwd()) + os.pathsep +
                   os.environ.get('PYTHONPATH', ''))
        if new_base:
            subprocess.run([sys.executable, 'tools/create_data_bevdet.py', *flags],
                           env=env, check=True)
        else:
            for p in base:
                (tmp / p.name).symlink_to(p.resolve())
        subprocess.run([sys.executable, 'tools/create_4d_forecast_infos.py', *flags],
                       env=env, check=True)
        publish = (base if new_base else []) + forecast
        for p in publish:
            if not nonempty(tmp / p.name):
                raise ValueError(f'Converter did not produce {p.name}')
        for p in publish:
            os.replace(tmp / p.name, p)


def read_index(path, version):
    if not nonempty(path):
        raise ValueError(f'Missing {path}. Run --stage index first.')
    with path.open('rb') as f:
        data = pickle.load(f)
    if data.get('metadata', {}).get('version') != version or not data['infos']:
        raise ValueError(f'Empty index or wrong version: {path}. Check --version and --rebuild.')
    return data


def check_occ(path, check_shape):
    if not nonempty(path):
        raise ValueError(f'Missing Occ3D target: {path}')
    keys = ('semantics', 'mask_camera', 'mask_lidar')
    with zipfile.ZipFile(path) as z:
        if not all(k + '.npy' in z.namelist() for k in keys):
            raise ValueError(f'Invalid Occ3D fields: {path}')
    if check_shape:
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            if not all(data[k].shape == (200, 200, 16) for k in keys):
                raise ValueError(f'Expected Occ3D 200x200x16 arrays: {path}')


def frame_paths(info):
    return (Path(info['occ_path']) / 'labels.npz', Path(info['lidar_path']),
            *(Path(info['cams'][cam]['data_path']) for cam in CAMERAS))


def check_indices(version, labels):
    """Check 3D and 4D coverage before allocating any teacher GPU memory."""
    from create_4d_forecast_infos import build_forecast

    seen, jobs = set(), {}
    for split in ('train', 'val'):
        base = read_index(info_path(ROOT, split), version)
        frames = {}
        for i, frame in enumerate(base['infos']):
            token = frame['token']
            if token in seen:
                raise ValueError(f'Duplicate sample: {token}')
            seen.add(token)
            paths = frame_paths(frame)
            if labels is not None and labels.get(token) != paths[0]:
                raise ValueError(f'Metadata/Occ3D mismatch: {token}. Check --rebuild.')
            check_occ(paths[0], i == 0)
            for p in paths[1:]:
                if not nonempty(p):
                    raise ValueError(f'Missing keyframe: {p}')
            frames[token] = (frame['timestamp'], frame['scene_token'], paths)
        del base
        path = info_path(ROOT, split, True)
        data = read_index(path, version)
        infos = data['infos']
        if [f['token'] for f in infos] != sorted(frames, key=lambda t: frames[t][0]):
            raise ValueError(f'Different 3D and 4D samples: {path}. Use --rebuild.')
        count = 0
        stats = Counter()
        for i, f in enumerate(infos):
            paths = frame_paths(f)
            expected = build_forecast(infos, i, str(ROOT), stats)
            if (frames[f['token']] != (f['timestamp'], f['scene_token'], paths)
                    or f.get('forecast') != expected):
                raise ValueError(f'Stale or truncated index: {path} at {i}. Use --rebuild.')
            if expected is None:
                continue
            count += 1
            if split == 'train':
                for cam, image in zip(CAMERAS, paths[2:]):
                    jobs[image] = (Path('seg_2d_labels/samples') / cam / image.name).with_suffix('.png')
        if not count or count != data['metadata'].get('forecast_valid_total'):
            raise ValueError(f'Empty or truncated forecast index: {path}. Use --rebuild.')
        print(f'[{split}] 3D={len(frames)}, 4D={count}', flush=True)
        del data, infos, frames
    if labels is not None and seen != labels.keys():
        raise ValueError('Incomplete train/val indices. Check missing blobs and use --rebuild.')
    return jobs


def valid_prior(image, target):
    if not target.is_file():
        return False
    from PIL import Image
    with Image.open(image) as source:
        size = source.size
    try:
        with Image.open(target) as prior:
            if prior.format != 'PNG' or prior.mode != 'L' or prior.size != size:
                return False
            prior.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def run_teacher(pending, args):
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm
    from generate_2d_seg_labels import CITYSCAPES_TO_NUSCENES
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable for SegFormer. Use a CUDA host or --device cpu.')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    model_id = str(args.model or 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024')
    try:
        processor = SegformerImageProcessor.from_pretrained(model_id, local_files_only=True)
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_id, local_files_only=True).to(args.device).eval()
    except OSError as exc:
        raise ValueError('No usable offline SegFormer-B2 Cityscapes model. '
                         'Pass --model /path/to/local/HF_directory or supply cached PNGs.') from exc
    mapping = np.array([CITYSCAPES_TO_NUSCENES[i] for i in range(19)], dtype=np.uint8)
    # Map before nearest-neighbour upsampling to avoid 19 full-resolution scans.
    import cv2
    cv2.setNumThreads(1)
    with torch.no_grad(), tqdm(total=len(pending), unit='img', desc='SegFormer-B2') as bar:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            images = []
            for path, _ in batch:
                with Image.open(path) as source:
                    images.append(source.convert('RGB'))
            inputs = processor(images=images, return_tensors='pt')
            logits = model(**{k: v.to(args.device) for k, v in inputs.items()}).logits
            if logits.shape[:2] != (len(batch), len(mapping)):
                raise ValueError('Expected a Cityscapes 19-class SegFormer.')
            predictions = mapping[logits.argmax(dim=1).cpu().numpy()]
            del logits
            for (_, target), rgb, pred in zip(batch, images, predictions):
                mask = cv2.resize(pred, rgb.size, interpolation=cv2.INTER_NEAREST)
                with atomic_write(target) as out:
                    Image.fromarray(mask).save(out, format='PNG', compress_level=1)
                bar.update(1)


def prepare_priors(jobs, args):
    pending = []
    for image, rel in jobs.items():
        target = destination(ROOT, rel)
        if not valid_prior(image, target):
            pending.append((image, target))
    print(f'[priors] required={len(jobs)}, missing or invalid={len(pending)}', flush=True)
    if not pending or args.stage == 'index':
        return
    if args.stage == 'verify':
        raise ValueError(f'Missing or invalid prior: {pending[0][1]}. Run --stage priors.')
    run_teacher(pending, args)
    for image, target in pending:
        if not valid_prior(image, target):
            raise ValueError(f'Prior failed verification: {target}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sources', nargs='*', type=Path, help='Archive directories, tar/zip files or extracted gts directory')
    parser.add_argument('--version', choices=VERSIONS[:2], default=VERSIONS[0])
    parser.add_argument('--autodl', action='store_true',
                        help='Use public nuScenes archives and default to /root/autodl-tmp/data/nuscenes')
    parser.add_argument('--data-root', type=Path,
                        help='Data disk directory. Link data/nuscenes to it if absent.')
    parser.add_argument('--stage', choices=('all', 'list', 'extract', 'index', 'priors', 'verify'),
                        default='all', help='list only shows paths. index stops before GPU. priors/verify use local indices.')
    parser.add_argument('--parts', nargs='+', choices=PARTS, default=PARTS,
                        help='Archive groups to unpack (default: all Next inputs)')
    parser.add_argument('--dry-run', action='store_true', help='Estimate extraction only. No writes or model.')
    parser.add_argument('--rebuild', action='store_true', help='Regenerate local 3D and 4D indices')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model', type=Path, help='Local Hugging Face SegFormer-B2 Cityscapes directory')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.stage in ('priors', 'verify') and (args.sources or args.rebuild or args.dry_run):
        parser.error('priors/verify require local data and indices, omit archives, --rebuild and --dry-run')
    if args.autodl:
        if args.data_root is None:
            name = 'nuscenes' if args.version == VERSIONS[0] else 'nuscenes-mini'
            args.data_root = AUTODL_DISKS['local'] / 'data' / name
        if args.stage not in ('priors', 'verify'):
            args.sources.extend(autodl_inputs(args.version))
    if args.data_root is None:
        args.data_root = ROOT
    if (args.stage in ('list', 'extract') or args.dry_run) and not args.sources:
        parser.error('specify archive paths or a directory')
    archives = find_archives(args.sources, args.version)
    if args.model:
        args.model = args.model.resolve()
    if args.data_root != ROOT:
        args.data_root = args.data_root.resolve()
    if not Path('tools/create_4d_forecast_infos.py').is_file():
        os.chdir(Path(__file__).resolve().parents[1])
    if not Path('tools/create_4d_forecast_infos.py').is_file():
        parser.error('Run from the PriorOcc repository root.')
    sys.path.insert(0, str(Path('tools').resolve()))
    root = args.data_root.resolve()
    check_mount(root, args.stage == 'list')
    if args.stage == 'list':
        print(f'Destination: {root}')
        for archive in archives:
            print(archive)
        if ROOT.exists() and ROOT.resolve() != root:
            print(f'WARNING: {ROOT} already points to {ROOT.resolve()}')
        if not (root / 'gts').is_dir():
            print('Occ3D required: include a gts archive/directory unless already in a listed archive.')
        return
    if (ROOT.exists() or ROOT.is_symlink()) and ROOT.resolve() != root:
        raise ValueError(f'{ROOT} already points to {ROOT.resolve()}. Refusing to replace it.')
    print(f'Data: {root} ({args.version}), archives={len(archives)}', flush=True)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=True)
        if ROOT.resolve() != root:
            ROOT.parent.mkdir(parents=True, exist_ok=True)
            ROOT.symlink_to(root, target_is_directory=True)
    total = sum(unpack(f, root, args.version, args.parts, args.dry_run) for f in archives)
    if archives:
        print(f'New extraction: {total/2**30:.3f} GiB excluding indices and generated PNGs.')
    if args.dry_run or args.stage == 'extract':
        return
    labels = None
    if args.stage in ('all', 'index'):
        labels = check_raw(args.version)
        build_indices(args.version, args.rebuild)
    jobs = check_indices(args.version, labels)
    prepare_priors(jobs, args)
    if args.stage == 'index':
        print('CPU preparation complete. Next: python tools/prepare_nuscenes_next.py --stage priors')
    else:
        print('Next data checks passed. No training started.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError, tarfile.TarError,
            zipfile.BadZipFile, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        sys.exit(f'ERROR: {error}')
