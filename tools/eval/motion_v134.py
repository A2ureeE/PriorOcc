"""Training-scene motion diagnostics for the v134 gate envelope.

All prediction variants are evaluated over the full camera-visible mask.
Only afterwards, use the project's matched target box definitions for
entered, vacated, moving and stationary subsets. No motion label is fitted.
"""
import argparse
import csv
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import approximation_v134 as extra
from tools.eval import audit_path_motion as motion
from tools.eval import components_v134 as core
from tools.eval import forecast_paths as fp


MAIN = Path('experiment_reports/v134_train')
CHECK = Path('experiment_reports/v134_verify')
EXTRA = ('linear', 'quadratic', 'cubic', 'quartic', 'unsigned', 'world_only_correction',
         'local_quadratic', 'world_quadratic_only', 'no_semantic_bias')
METHODS = ('II', 'CI', 'CC', 'CI_upper', 'union_I') + tuple('CI_upper_'+method for method in EXTRA)
STATUSES = ('moving', 'parked', 'stopped', 'standing')
SUBSETS = ('target', 'entered', 'vacated')
INDEX = ('scene', 'anchor', 'target', 'step', 'track', 'class', 'attribute', 'subset', 'voxels')
RECOVERY = ('lost_at_CI', 'regained_at_upper', 'new_at_upper', 'removed_at_upper', 'retained_at_CI')


def build_strata(pack, train, sites):
    """Recover only the visible portion of the training masks already used for scoring."""
    if set(train) != set(sites) or set(pack['scenes'][i] for i in train) != set(core.TRAIN):
        raise ValueError('This probe only accepts the full training fold')
    labels, valid = {}, {}
    for i, (selected, gt) in sites.items():
        values = np.full(200*200*16, 255, np.uint8)
        values[selected] = gt
        labels[i] = torch.from_numpy(values.reshape(200, 200, 16))
        valid[i] = labels[i] < 18
    return motion.Strata(pack, train, labels, valid)


class Readout:
    def __init__(self, heads):
        self.ii, self.cc = heads
        self.upper = extra.restored(heads)
        self.tables = [core.parameters(heads, k) for k in range(5)]

    def __call__(self, query, k):
        oi, oc, ou = [h.occupancy(query, k).argmax(1) != 17 for h in (self.ii, self.cc, self.upper)]
        si, sc = [h(query, k)[:, :17].argmax(1) for h in (self.ii, self.cc)]
        rows = [si.masked_fill(~oi, 17), si.masked_fill(~oc, 17), sc.masked_fill(~oc, 17),
                si.masked_fill(~ou, 17), si.masked_fill(~(oi | oc), 17)]
        ids = ou.nonzero().flatten()
        params = self.tables[k]
        if len(ids):
            obs = core.normalize(query.index_select(0, ids))
            pair, delta = core.mix(obs, params[0]['SI'], 'both'), core.changes(obs)
        for method in EXTRA:
            pred = torch.full_like(si, 17)
            if len(ids):
                pred[ids] = extra.scores(pair, delta, params, 'SI', method)[0]
            rows.append(pred)
        return torch.stack(rows).numpy().astype(np.uint8)


def instance_counts(pred, cls):
    """Per-instance hits and paired recovery for same-class and nonfree tests."""
    flags = np.stack((pred == cls, pred != 17), -1)
    before, hybrid, envelope = flags[0], flags[1], flags[3]
    lost = before & ~hybrid
    terms = (lost, lost & envelope, ~before & ~hybrid & envelope,
             hybrid & ~envelope, before & hybrid)
    counts = flags.sum(1)
    details = np.stack([t.sum(0) for t in terms], -1)
    return counts, details


def collect(batches, readout, strata, sites, methods=METHODS):
    if tuple(methods[:5]) != METHODS[:5]:
        raise ValueError('Expected II, CI, CC, CI_upper and union_I paired controls first')
    index, hits, paired, tracks = [], [], [], {}
    cm = np.zeros((len(methods), 6, 5, 18, 18), np.int64)
    for (s, k, anchor, target), parts in groupby(batches, lambda batch: (batch[0], batch[1], *batch[5:7])):
        if target != anchor+k:
            raise ValueError('Anchor-target mismatch')
        selected, truth = sites[target]
        chunks, offset = [], 0
        for _, _, query, y, _, _, _, ids in parts:
            end = offset + len(ids)
            np.testing.assert_array_equal(selected[offset:end], ids)
            np.testing.assert_array_equal(truth[offset:end], y)
            chunks.append(readout(query, k))
            offset = end
        pred = np.concatenate(chunks, axis=1)
        if pred.shape != (len(methods), len(truth)):
            raise ValueError('Incomplete visible-grid prediction')
        for j, row in enumerate(pred):
            cm[j, s, k] += core.cpu.confusion(truth, row)
        # Target boxes and future poses are only used after every decision.
        for track, c, status, subset, flat in strata.subsets(anchor, target):
            ix = np.searchsorted(selected, flat)
            if len(ix) == 0 or ix.max() >= len(selected) or not np.array_equal(selected[ix], flat):
                raise ValueError('Motion group includes a non-visible position')
            if not np.all(truth[ix] == (17 if subset == 'vacated' else c)):
                raise ValueError('Motion group does not match GT')
            ident = tracks.setdefault(track, len(tracks))
            index.append((s, anchor, target, k, ident, c, STATUSES.index(status),
                          SUBSETS.index(subset), len(ix)))
            count, credit = instance_counts(pred[:, ix], c)
            hits.append(count)
            paired.append(credit)
    return dict(cm=cm, index=np.asarray(index, np.int32), tracks=np.array(list(tracks)),
                hits=np.asarray(hits, np.int32), recovery=np.asarray(paired, np.int32))


def check_data(data, reference, supplementary):
    expected, actual = reference['cm'], supplementary['cm']
    for j, name in enumerate(METHODS):
        for source, names in [(expected, core.NAMES), (actual, extra.NAMES)]:
            if name in names:
                np.testing.assert_array_equal(data['cm'][j], source[names.index(name)])
    counts, recovery = data['hits'], data['recovery']
    lost, regained, new, removed, retained = np.moveaxis(recovery, -1, 0)
    np.testing.assert_array_equal(counts[:, 0], lost+retained)
    np.testing.assert_array_equal(counts[:, 3], counts[:, 1]+regained+new-removed)
    if np.any(counts < 0) or np.any(counts > data['index'][:, -1, None, None]):
        raise ValueError('Invalid counts for a tracked instance')


def check_support(data, path):
    """Separate v119 transport replay, with the same training-scene box protocol."""
    observed = defaultdict(lambda: np.zeros(2, np.int64))
    for row, counts in zip(data['index'], data['hits']):
        scene, _, _, step, _, label, state, region, n = row
        for scope in ('all', core.TRAIN[scene]):
            observed[scope, step, label, STATUSES[state], SUBSETS[region]] += (n, counts[0, 0])
    with path.open(newline='') as stream:
        before = {(r['scene'], int(r['step']), int(r['category']), r['status'], r['region']):
                  (int(r['voxels']), int(r['fixed_flux'])) for r in csv.DictReader(stream)}
    if observed.keys() != before.keys() or any(x[0] != before[k][0] for k, x in observed.items()):
        raise ValueError('Different training motion populations under v119 and v134')
    return dict(source=str(path), sha256=core.paired.digest(path), groups=len(observed),
                max_II_hit_count_diff=int(max(abs(x[1]-before[k][1]) for k, x in observed.items())))


def run(out, main=MAIN, check=CHECK):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = fp.tr.bench.input_cache(core.cpu.RGB, mmap=True)
    train, _ = fp.tr.bench.scene_split(pack['scenes'], 5)
    names, anchors = fp.tr.fc.chronology(pack, train)
    if 'segs' in pack or len(anchors) != 206 or sorted(set(names)) != list(core.TRAIN):
        raise ValueError('Expected RGB-only training fold')
    sites, digest = core.cpu.choose_sites(pack, train, 1)
    previous = json.loads((main/'metadata.json').read_text())
    verified = json.loads((check/'methods.json').read_text())
    if previous['site_digest'] != digest or tuple(verified['references']) != extra.NAMES:
        raise ValueError('Replayed site identities or approximation recipes disagree')
    strata, times = build_strata(pack, train, sites), fp.frame_times(pack)
    out.mkdir(parents=True)
    meta = dict(scenes=core.TRAIN, site_digest=digest, device='cpu', threads=1,
                methods=METHODS, records=[], index=INDEX, recovery=RECOVERY, subsets=SUBSETS,
                status=STATUSES, motion_source=core.paired.digest(Path(motion.__file__)))
    key = None
    with torch.inference_mode():
        for seed in (0, 1):
            start = time.monotonic()
            ckpt, info, heads, hashes = core.paired.load_pair(seed, pack, fp)
            saved = next(r for r in previous['records'] if r['seed'] == seed)
            path, other = main/saved['file'], check/f'errors_{seed}.npz'
            if (hashes != saved['routes'] or saved['checkpoint'] != info['sha256']
                    or core.paired.digest(path) != saved['archive']
                    or core.paired.digest(other) != verified['files'][other.name]):
                raise ValueError('Inconsistent paired source')
            model = fp.tr.bench.RealV7BenchModel(info['model'], pack['depth_w'], pack['depth_b']).eval()
            model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            if model.requires_prior or not model.student:
                raise ValueError('Single-frame internal RGB student required')
            print('Motion scoring, seed', seed, flush=True)
            batches = core.query_batches(model, train, set(anchors), pack, sites, times,
                                         fp, with_addresses=True)
            data = collect(batches, Readout(heads), strata, sites)
            with np.load(path, allow_pickle=False) as old, np.load(other, allow_pickle=False) as supp:
                check_data(data, old, supp)
            if key is not None:
                for k in ('index', 'tracks'):
                    np.testing.assert_array_equal(data[k], key[k])
            key = {k: data[k] for k in ('index', 'tracks')}
            file = out/f'motion_{seed}.npz'
            np.savez_compressed(file, **data)
            rec = dict(seed=seed, file=file.name, archive=core.paired.digest(file),
                       checkpoint=info['sha256'], routes=hashes, seconds=time.monotonic()-start)
            other_probe = Path(f'experiment_reports/v119_transport_{seed}/regions.csv')
            if other_probe.is_file():
                rec['v119_check'] = check_support(data, other_probe)
            meta['records'].append(rec)
            print('Verified all methods, seed', seed, len(data['index']), round(rec['seconds'], 1), flush=True)
    (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


def aggregate(hits, sizes, tracks):
    """Voxel, equal instance-frame and equal track rates."""
    if not len(hits) or len(sizes) != len(tracks) or len(hits) != len(sizes) or sizes.min() <= 0:
        raise ValueError('Need nonempty matched instances with positive support')
    ids, ix = np.unique(tracks, return_inverse=True)
    ratios = hits/sizes[:, None, None]
    sums = np.zeros((len(ids), *hits.shape[1:]))
    np.add.at(sums, ix, ratios)
    track_rates = sums / np.bincount(ix)[:, None, None]
    return (100.*hits.sum(0)/sizes.sum(), 100.*ratios.mean(0),
            100.*track_rates.mean(0), len(ids))


def by_class(cm, methods=METHODS):
    counts = cm.sum(1)
    for k in range(5):
        for c in (4, 7):
            for j, name in enumerate(methods):
                a = counts[j, k]
                gt, tp = a[c].sum(), a[c, c]
                fp_count = a[:, c].sum()-tp
                yield dict(seconds=k*.5, label=core.ref.NAMES[c], method=name,
                           gt=gt, tp=tp, fp=fp_count, iou=100.*tp/max(1, gt+fp_count))


def group_rows(data, mask, tags, methods=METHODS):
    track, sizes = data['index'][mask, 4], data['index'][mask, 8]
    hits = data['hits'][mask]
    voxel, box, per_track, n = aggregate(hits, sizes, track)
    for j, name in enumerate(methods):
        yield dict(**tags, method=name, boxes=len(hits), tracks=n, voxels=sizes.sum(),
                   same_class=hits[:, j, 0].sum(), nonfree=hits[:, j, 1].sum(),
                   same_class_pct=voxel[j, 0], nonfree_pct=voxel[j, 1],
                   box_avg_same_class_pct=box[j, 0], track_avg_same_class_pct=per_track[j, 0],
                   vs_CI=voxel[j, 0]-voxel[1, 0], vs_II=voxel[j, 0]-voxel[0, 0],
                   vs_CI_nonfree=voxel[j, 1]-voxel[1, 1])


def credit_rows(data, mask, tags):
    values = data['recovery'][mask].sum(0)
    hits = data['hits'][mask].sum(0)
    boxes = int(mask.sum())
    n = data['index'][mask, -1].sum()
    for j, criterion in enumerate(('same_class', 'nonfree')):
        yield dict(**tags, criterion=criterion, boxes=boxes, voxels=n, II=hits[0, j], CI=hits[1, j],
                   CI_upper=hits[3, j], union_I=hits[4, j], **dict(zip(RECOVERY, values[j])))


def motion_rows(data, methods=METHODS):
    rows = dict(motion=[], recovery=[], by_scene=[], by_track=[], class_counts=list(by_class(data['cm'], methods)))
    scene, _, _, step, track, cls, state, region, _ = data['index'].T
    keys = sorted(set(zip(step.tolist(), cls.tolist(), state.tolist(), region.tolist())))
    for k, c, status, subset in keys:
        mask = (step == k) & (cls == c) & (state == status) & (region == subset)
        tags = dict(seconds=k*.5, label=core.ref.NAMES[c], attribute=STATUSES[status], subset=SUBSETS[subset])
        rows['motion'].extend(group_rows(data, mask, tags, methods))
        rows['recovery'].extend(credit_rows(data, mask, tags))
        if k != 4 or status != STATUSES.index('moving'):
            continue
        for i, s in enumerate(core.TRAIN):
            for scope, selected in (('only', mask & (scene == i)), ('delete', mask & (scene != i))):
                if selected.any():
                    rows['by_scene'].extend(group_rows(data, selected, dict(scope=scope, scene=s, **tags), methods))
        for ident in np.unique(track[mask]):
            found = mask & (track == ident)
            record = dict(**tags, scene=core.TRAIN[scene[found][0]], track=str(ident))
            rows['by_track'].extend(credit_rows(data, found, record))
    return rows


def summarize(out, root):
    meta = json.loads((root/'metadata.json').read_text())
    if (tuple(meta['methods']) != METHODS or tuple(meta['index']) != INDEX or
            tuple(meta['recovery']) != RECOVERY or tuple(meta['status']) != STATUSES or
            tuple(meta['subsets']) != SUBSETS or tuple(meta['scenes']) != core.TRAIN):
        raise ValueError('Motion archive has a different grouping')
    all_rows = []
    for rec in meta['records']:
        path = root/rec['file']
        if core.paired.digest(path) != rec['archive']:
            raise ValueError('Motion archive changed')
        with np.load(path, allow_pickle=False) as data:
            all_rows.append((rec['seed'], motion_rows(dict(data))))
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    for name in all_rows[0][1]:
        tables = [record[name] for _, record in all_rows]
        if len(set(map(len, tables))) != 1:
            raise ValueError('Different motion support between seeds')
        rows = [dict(seed=seed, **r) for seed, batch in all_rows for r in batch[name]]
        for group in zip(*tables):
            mean = dict(seed='mean')
            for key, x in group[0].items():
                if isinstance(x, str) or key in ('seconds', 'boxes', 'tracks', 'voxels', 'gt'):
                    if any(item[key] != x for item in group):
                        raise ValueError('Mismatched groups between seeds')
                    mean[key] = x
                else:
                    mean[key] = np.mean([item[key] for item in group])
            rows.append(mean)
        core.ref.save(out/f'{name}.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--main', type=Path, default=MAIN)
    cli.add_argument('--verify', type=Path, default=CHECK)
    cli.add_argument('--report-from', type=Path)
    settings = cli.parse_args()
    if settings.report_from is None:
        run(settings.out, settings.main, settings.verify)
    summarize(settings.out, settings.report_from or settings.out)
