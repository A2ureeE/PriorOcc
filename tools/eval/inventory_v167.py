"""Audit the local mini dataset, compressed sources and initialization provenance.

No extraction, network access, inference or training. The independent raw
chronology and sensor transforms are shared with the v154 audit.
"""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import resource
import sys
import tarfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src, capture_v154 as capture


def digest_stream(handle):
    value = sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        value.update(chunk)
    return value.hexdigest()


def sdk_splits(path, names):
    """Read the local SDK's literal scene lists without running its modules."""
    need = ('train_detect', 'train_track', 'val', 'test', 'mini_train', 'mini_val')
    all_names, seen = set(names), {}
    for stmt in ast.parse(path.read_text()).body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            if key in need:
                items = ast.literal_eval(stmt.value)
                src.check(len(set(items)) == len(items), 'Repeated SDK scene')
                seen[key] = set(items)
    src.check(set(seen) == set(need), 'Incomplete local SDK')
    seen['train'] = seen['train_track'] | seen['train_detect']
    for keys in [('train', 'val', 'test'), ('mini_train', 'mini_val')]:
        sets = [seen[k] & all_names for k in keys]
        src.check(sum(map(len, sets)) == len(all_names) == len(set().union(*sets)),
                  'Splits incomplete or overlapping')
    return {k: sorted(v & all_names) for k, v in seen.items()}


def scan_archive(path, expected_jpegs, expected_labels):
    """Read only member names and identified metadata, never extract any files."""
    cameras, masks, labels, versions, nested = set(), set(), set(), {}, {}
    entries, duplicates = 0, 0
    with tarfile.open(path, 'r|gz', bufsize=1024*1024) as stream:
        for member in stream:
            if not member.isfile():
                continue
            p = PurePosixPath(member.name)
            entries += 1
            if (p.parent.name in capture.CAMS and p.parent.parent.name == 'samples'
                    and p.suffix.lower() in ('.jpg', '.jpeg', '.png')):
                # seg_2d_labels/samples/CAM_*/X.png is the mask for samples/CAM_*/X.jpg.
                # The same stem names in these sibling roots do not represent extra cameras.
                is_mask = len(p.parts) > 3 and p.parts[-4] == 'seg_2d_labels'
                rel = '/'.join((p.with_suffix('.jpg') if is_mask else p).parts[-3:])
                group = masks if is_mask else cameras
                duplicates += int(rel in group)
                group.add(rel)
            elif p.name == 'labels.npz':
                key = tuple(p.parts[-3:-1])
                duplicates += int(key in labels)
                labels.add(key)
            elif p.name == 'scene.json':
                src.check(0 < member.size < 20 << 20, 'Invalid scene metadata')
                with stream.extractfile(member) as f:
                    scenes = [r['name'] for r in json.load(f)]
                versions[str(p)] = sorted(scenes)
            elif p.name.endswith(('.tar.gz', '.tgz', '.zip')):
                with stream.extractfile(member) as f:
                    nested[str(p)] = digest_stream(f)
    return dict(archive=path.name, bytes=path.stat().st_size, files=entries,
                duplicate_records=duplicates, metadata=versions, nested=nested,
                camera_files=len(cameras), extra_camera_files=len(cameras-expected_jpegs),
                mask_files=len(masks), unpaired_masks=len(masks-expected_jpegs),
                gt_samples=len(labels), gt_scenes=sorted({a for a, _ in labels}),
                extra_gt_samples=len(labels-expected_labels),
                extra_gt_scenes=sorted({a for a, _ in labels-expected_labels}),
                first_extra_camera=sorted(cameras-expected_jpegs)[:1])


def source_files(names, tokens, records):
    """Constrain the inventory to this project's nuScenes root and two archives."""
    root = src.RAW
    cameras = set()
    for rec in records:
        for key in capture.CAMS:
            row = rec[key][0]
            rel = row['filename']
            src.check((root/rel).is_file(), 'Missing JPEG')
            cameras.add(rel)
    actual = {p.relative_to(root).as_posix() for c in capture.CAMS
              for p in (root/'samples'/c).glob('*.jpg')}
    truth = {(p.parent.parent.name, p.parent.name) for p in (root/'gts').glob('*/*/labels.npz')}
    src.check(len(cameras) == 6*len(tokens) and actual == cameras, 'Extra or missing keyframes')
    src.check(truth == set(zip(names, tokens)), 'Extra or missing GT')
    archives = [root.parents[1]/'nuscenes_upload.tgz', root/'gts (1).tar.gz']
    rows = [scan_archive(p, cameras, truth) for p in archives]
    known = {p.name: src.sha(p) for p in archives[1:]}
    for row in rows:
        print('Archive scan', row, flush=True)
        for sub, digest in row['nested'].items():
            src.check(known.get(PurePosixPath(sub).name) == digest, 'Unverified nested package')
    versions = sorted(p.parent.name for p in root.glob('v*/scene.json'))
    src.check(versions == ['v1.0-mini'], 'Additional unpacked metadata')
    return dict(camera_keyframes=len(cameras), gt_files=len(truth), metadata=versions,
                archives=rows, active_scenes=sorted(set(names)))


def source_weights():
    """Bind the source checkpoint and tensor export to the earlier equality audit."""
    origin = src.read(src.ROOT/'v130_encoder.json')
    checkpoint = src.RAW.parents[1]/origin['checkpoint']
    export = src.BASE/'student_backbone.npz'
    original_hash, exported_hash = src.sha(checkpoint), src.sha(export)
    src.check((original_hash, exported_hash) == (origin['sha256'], origin['export']),
              'Unexpected checkpoint or tensor-only export')
    obj = torch.load(checkpoint, weights_only=True, map_location='cpu')
    src.check(sorted(obj) == sorted(origin['keys']), 'Checkpoint metadata changed')
    layers = Counter(k.split('.')[0] for k in obj['state_dict'])
    return dict(source=checkpoint.name, sha256=original_hash, export=exported_hash,
                keys=sorted(obj), epoch=int(obj['epoch']), updates=int(obj['updates']),
                num_tensors=len(obj['state_dict']), modules=dict(layers),
                exact_training_samples='unknown', prior_match=origin['encoder_state_keys_equal'],
                depth=origin['verified_tensors'])


def groups(names, logs):
    """Classify every held scene relative to its own training subset."""
    rows = []
    for fold, held in list(src.PAIRS.items())+[('dev', src.EXCLUDED)]:
        fit = [s for s in src.SIX if s not in held]
        for scene in held:
            same_log = [s for s in fit if logs[s]['logfile'] == logs[scene]['logfile']]
            same_map = [s for s in fit if logs[s]['location'] == logs[scene]['location']]
            rows.append(dict(fold=fold, scene=scene, frames=names.count(scene),
                             complete=names.count(scene)-6, driving_log=logs[scene]['logfile'],
                             location=logs[scene]['location'], shared_log='|'.join(same_log),
                             shared_map='|'.join(same_map)))
    return rows


def timing(names, records, logs, pack):
    """Compare the acquired six-camera timestamp to the nominal LiDAR clock."""
    from tools.eval.check_student_windows import reference_motion
    actual = reference_motion(pack)
    rows, xy = [], {}
    for i, (scene, record) in enumerate(zip(names, records)):
        laser, ego, _ = record[capture.TOP]
        xy.setdefault(scene, []).append(ego[:2, 3])
        offsets = []
        for j, key in enumerate(capture.CAMS):
            image, rig, cal = record[key]
            offsets.append(image['timestamp']-laser['timestamp'])
            sx, sy = 704/image['width'], 256/image['height']
            resize = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
            k = resize @ np.asarray(cal['camera_intrinsic'])
            s2e = capture.relative(ego, rig) @ capture.matrix(cal)
            np.testing.assert_allclose(pack['K'][i, j].numpy(), k, rtol=0, atol=1.e-4)
            np.testing.assert_allclose(pack['s2e'][i, j].numpy(), s2e, rtol=0, atol=5.e-6)
        new_scene = not i or names[i-1] != scene
        src.check(bool(pack['has_prev'][i]) != new_scene, 'Invalid history reset')
        delta = np.eye(4)
        if not new_scene:
            previous = records[i-1][capture.TOP]
            src.check(previous[0]['timestamp'] < laser['timestamp']+min(offsets), 'Previous overlap')
            delta = capture.relative(ego, previous[1])
        np.testing.assert_allclose(actual[i].numpy(), delta, rtol=0, atol=5.e-6)
        rows.append(dict(scene=scene, index=i, lidar=laser['timestamp'],
                         v86_error=float(np.abs(pack['prev2cur'][i].numpy()-delta).max()),
                         fitted_error=float(np.abs(actual[i].numpy()-delta).max()),
                         earliest_us=min(offsets), latest_us=max(offsets),
                         after_lidar=sum(o > 0 for o in offsets),
                         **dict(zip(capture.CAMS, offsets))))
    distance = []
    for a, b in itertools.combinations(sorted(xy), 2):
        if logs[a]['location'] != logs[b]['location']:
            continue
        delta = np.array(xy[a])[:, None, :]-np.array(xy[b])[None, :, :]
        d = np.linalg.norm(delta, axis=-1)
        same = logs[a]['logfile'] == logs[b]['logfile']
        distance.append(dict(a=a, b=b, location=logs[a]['location'], same_log=int(same),
                             min_ego_m=float(d.min()), min_extent_gap_m=max(0., float(d.min()-80*2**.5)),
                             pairs_potentially_overlapping=int((d <= 80*2**.5).sum())))
    return rows, distance


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names, tokens, anchors = src.chronology(src.RAW)
    _, records = capture.metadata(tokens)
    folder = src.RAW/'v1.0-mini'
    native = {r['token']: r for r in src.read(folder/'log.json')}
    logs = {r['name']: native[r['log_token']] for r in src.read(folder/'scene.json')}
    rows = groups(names, logs)
    splits, hashes = [], {}
    for env in ('avnl', 'flash'):
        base = Path('/home/azure/miniconda3/envs')/env/'lib'
        sdk, = base.glob('python*/site-packages/nuscenes/utils/splits.py')
        splits.append(sdk_splits(sdk, names))
        hashes[env] = src.sha(sdk)
    src.check(splits[0] == splits[1] and splits[0]['train'] == list(src.SIX)
              and splits[0]['val'] == list(src.EXCLUDED), 'Split mismatch')
    pack = src.load(src.BASE/'v86_rgb.pt')
    src.check(names == pack['scenes'] and tokens == [Path(s).parent.name for s in pack['gt_paths']],
              'Invalid feature order')
    frames, distance = timing(names, records, logs, pack)
    del pack
    source = source_weights()
    print('Verified raw chronology, SDK intersections and encoder', flush=True)
    inventory = source_files(names, tokens, records)
    inventory.update(sdk=splits[0], sdk_hash=hashes, pretrain=source, train_windows=len(anchors),
                     unique_logs=len({r['driving_log'] for r in rows}), after_lidar_frames=sum(
                         r['after_lidar'] > 0 for r in frames), after_lidar_jpegs=sum(
                         r['after_lidar'] for r in frames), latest_us=max(r['latest_us'] for r in frames),
                     earliest_us=min(r['earliest_us'] for r in frames),
                     peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    for name, items in [('splits', rows), ('timing', frames), ('pairs', distance)]:
        src.save(out/(name+'.csv'), items)
    (out/'inventory.json').write_text(json.dumps(inventory, indent=2)+'\n')
    print(inventory)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=src.ROOT/'v167_inventory')
    run(ap.parse_args().out)
