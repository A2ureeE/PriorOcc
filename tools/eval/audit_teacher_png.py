"""Offline train-only audit of v10.3's SegFormer PNGs before surface masking.

Rebuild the cached FP16 histograms from raw PNG indices using integer counts.
Compare filtering legacy IDs after pooling with ignoring them before pooling.
The latter assumes identical underlying predictions, not a new SegFormer run.
No RGB, occupancy labels, validation PNGs, GPU or model forward are needed.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.bench_local_segformer import CONFIG, CURRENT, LEGACY
from tools.eval.decompose_priorocc_iou import NAMES


def mapping(config):
    labels = json.loads(config.read_text())['id2label']
    names = [labels[str(i)] for i in range(len(labels))]
    expected = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
                'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
                'truck', 'bus', 'train', 'motorcycle', 'bicycle']
    if names != expected:
        raise ValueError('Unexpected Cityscapes label order')
    if tuple('construction_vehicle' if s == 'const_veh' else s for s in source.CLASS_NAMES) != NAMES:
        raise ValueError('Inconsistent Occ3D class order')
    if LEGACY.tolist() != [11,13,15,15,1,15,8,8,16,14,255,7,7,4,10,3,9,6,2]:
        raise ValueError('Unexpected legacy generator mapping')
    if not np.array_equal(np.where(np.isin(LEGACY, [8, 9]), 255, LEGACY), CURRENT):
        raise ValueError('Expected only legacy cone and trailer mappings to be removed')
    return dict(cityscapes=names, occ3d=NAMES, ignore=255, legacy=LEGACY.tolist(),
                current=CURRENT.tolist(), change='7658b33 as documented in doc/priorocc_v7_audit.md',
                unsupported_ids=sorted(set(range(17)) - set(CURRENT.tolist())))


def frames(root, pack, train):
    """Join by sample token and camera using independent mini metadata."""
    def table(name):
        return json.loads((root / 'v1.0-mini' / (name + '.json')).read_text())
    scenes = {s['token']: s['name'] for s in table('scene')}
    samples = sorted(table('sample'), key=lambda s: (scenes[s['scene_token']], s['timestamp']))
    views = {samples[i]['token']: {} for i in train}
    seen = set()
    for item in table('sample_data'):
        token = item['sample_token']
        path = Path(item['filename'])
        cam = path.parent.name
        if token not in views or not item['is_key_frame'] or cam not in source.CAM_ORDER:
            continue
        if path in seen or cam in views[token] or (item['width'], item['height']) != (1600, 900):
            raise ValueError(f'Duplicate or unexpected camera for {token} {cam}')
        seen.add(path)
        views[token][cam] = root / 'seg_2d_labels' / path.with_suffix('.png')
    for i in train:
        token = samples[i]['token']
        if (Path(pack['gt_paths'][i]).parent.name != token or
                scenes[samples[i]['scene_token']] != pack['scenes'][i] or len(views[token]) != 6):
            raise ValueError(f'Cache and six-camera metadata differ in frame {i}')
        yield i, [views[token][cam] for cam in source.CAM_ORDER]


def pixel_counts(data, modes):
    with Image.open(io.BytesIO(data)) as image:
        if image.format != 'PNG' or image.mode not in ('L', 'P') or image.size != (1600, 900):
            raise ValueError(f'Expected an indexed or grayscale PNG, got {image.mode} {image.size}')
        modes[image.mode] += 1
        # Deliberately retain palette indices. RGB conversion changes label IDs.
        labels = np.asarray(image)
        hist = cv2.calcHist([labels], [0], None, [256], [0, 256]).ravel().astype(np.int64)
        if labels.dtype != np.uint8 or hist.sum() != labels.size or not np.isin(hist.nonzero()[0], LEGACY).all():
            raise ValueError(f'Unexpected PNG label IDs {hist.nonzero()[0]}')
        resized = np.asarray(Image.fromarray(labels).resize((704, 256), Image.NEAREST))
    blocks = resized.reshape(16, 16, 44, 16).transpose(0, 2, 1, 3).reshape(704, 256)
    # Index 17 is only a local bin for 255 and is discarded before pooling.
    ids = np.minimum(blocks, 17) + 18 * np.arange(704, dtype=np.int32)[:, None]
    counts = np.bincount(ids.ravel(), minlength=704 * 18).reshape(16, 44, 18)
    return hist, counts.transpose(2, 0, 1)


def pool(counts):
    n = counts.sum(1, keepdims=True)
    p = counts.astype(np.float32) / np.maximum(n, 1).astype(np.float32)
    return np.where(n > 2, p, 0.).astype(np.float16)


def compare(counts, cached):
    """Use the actual v10.3 input transform, checked against independent pooling."""
    original = counts[:, :17]
    expected = pool(original)
    unequal = expected != cached.numpy()
    if unequal.any():
        raise ValueError(f'{unequal.sum()} cached values differ, first at {np.argwhere(unequal)[0]}')
    clean = original.copy()
    clean[:, 8:10] = 0
    n = clean.sum(1)
    legacy = original.sum(1)
    enabled = (legacy > 2) & (n > 0)
    q = bench.pv7.mapped_cityscapes(cached).numpy()
    if (not np.array_equal(q > 0, (clean > 0) & enabled[:, None]) or
            not np.allclose(q.sum(1), enabled, atol=1.e-6, rtol=0)):
        raise ValueError('Unexpected v10.3 label support or probability mass')
    ideal = clean / np.maximum(n[:, None], 1)
    ideal *= enabled[:, None]
    err = np.abs(q - ideal).max()
    if err > 5.e-4:
        raise ValueError('Unexpected v10.3 label proportions')
    # Alternative ordering, ignore 8/9 before the >1% threshold and FP16 storage.
    current = pool(clean).astype(np.float32)
    current /= np.maximum(current.sum(1, keepdims=True), 1.e-8)
    common = n > 2
    tv = .5 * np.abs(q - current).sum(1)
    changed = common & (q.argmax(1) != current.argmax(1))
    stats = Counter(cells=n.size, fp16_elements=expected.size, cache_mismatches=0,
                    original_valid=int((legacy > 2).sum()), filtered_valid=int(enabled.sum()),
                    original_dropped=int((legacy <= 2).sum()),
                    legacy_only_dropped=int(((legacy > 2) & (n == 0)).sum()),
                    legacy_mixed_renormalized=int((enabled & (legacy > n)).sum()),
                    postfilter_one_pixel=int((enabled & (n == 1)).sum()),
                    postfilter_two_pixels=int((enabled & (n == 2)).sum()),
                    postfilter_le_quarter=int((enabled & (n <= 64)).sum()),
                    postfilter_le_half=int((enabled & (n <= 128)).sum()),
                    postfilter_full=int((n == 256).sum()),
                    ignore_first_valid=int(common.sum()), common_argmax_changed=int(changed.sum()),
                    common_tv_sum=float(tv[common].sum(dtype=np.float64)),
                    postfilter_pixel_mass=float(n[enabled].sum() / 256))
    return stats, q.sum((0, 2, 3), dtype=np.float64), float(err), float(tv[common].max(initial=0))


def audit(run_path, config):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    labels = mapping(config)
    run = json.loads(run_path.read_text())
    args = run['args']
    pack = bench.input_cache(ROOT / args['cache'], mmap=True)
    train, val = bench.scene_split(pack['scenes'], args['fold'])
    if (train != run['train'] or val != run['val'] or args['fold'] != 5 or len(train) != 242
            or not set(bench.V9_TEACHER).issubset(args['variants'])
            or pack['segs'].shape != (404, 6, 17, 16, 44) or pack['segs'].dtype != torch.float16):
        raise ValueError('Expected the v10.3 fold-5 mini training run')
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in map(Path, (bench.__file__, bench.pv7.__file__))}
    if hashes['priorocc_v7.py'] != run['sources']['priorocc_v7.py']:
        raise ValueError('The teacher implementation differs from the archived run')
    raw, resized = np.zeros(256, np.int64), np.zeros(18, np.int64)
    seen, mass = np.zeros_like(raw), np.zeros(17)
    modes, stats = Counter(), Counter()
    worst_err = worst_tv = 0.
    png_digest, seg_digest = hashlib.sha256(), hashlib.sha256()
    for i, paths in frames(source.DATA_ROOT, pack, train):
        batch = []
        for path in paths:
            data = path.read_bytes()
            png_digest.update(hashlib.sha256(data).digest())
            h, c = pixel_counts(data, modes)
            raw += h
            seen += h > 0
            batch.append(c)
        counts = np.stack(batch)
        resized += counts.sum((0, 2, 3))
        cached = pack['segs'][i]
        seg_digest.update(cached.numpy().tobytes())
        delta, m, err, tv = compare(counts, cached)
        stats.update(delta)
        mass += m
        worst_err, worst_tv = max(worst_err, err), max(worst_tv, tv)
    if sum(modes.values()) != 1452 or stats['cells'] != 1452 * 704:
        raise ValueError('Incomplete audit')
    stats['max_error_vs_exact_counts'] = worst_err
    stats['max_common_tv'] = worst_tv
    stats['mean_common_tv'] = stats.pop('common_tv_sum') / stats['ignore_first_valid']

    def histogram(a):
        # The ignore bin is last for both the raw (256) and pooled (18) counts.
        return {**{i: int(a[i]) for i in range(17)}, 255: int(a[-1])}

    return dict(fold=5, split='train', frames=len(train), cameras=source.CAM_ORDER,
                png_modes=modes, mapping=labels, pixel_counts=histogram(raw),
                pngs_with_id=histogram(seen), resized_pixel_counts=histogram(resized),
                teacher_mass_per_id=mass.tolist(), observed_teacher_ids=np.flatnonzero(mass).tolist(),
                comparison=stats, cache=args['cache'], source_sha256=hashes,
                training_source_sha256={k: run['sources'][k] for k in hashes},
                sha256_of_png_digests=png_digest.hexdigest(), train_segs_sha256=seg_digest.hexdigest(),
                scope='Before fill/correct masks. The file audit cannot prove PNG provenance or teacher accuracy.',
                comparison_rule='Compare mapped_cityscapes on legacy FP16 cache to setting 8 and 9 to 255 before pooling. Common means >2 surviving pixels in both. TV is half L1 distance. Pixel mass counts each retained pixel as 1/256 of a cell.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'work_dirs/v103_geometry/run.json')
    parser.add_argument('--config', type=Path, default=CONFIG / 'config.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit(args.run, args.config)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(result['png_modes'], result['comparison'])
