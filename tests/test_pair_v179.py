"""Small fabricated runs exercise v179 offline. No synthetic result enters an experiment."""
import csv
import gzip
import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import pair_v179 as audit, counts_v179 as cm, stream_v175 as stream


def write(path, obj):
    path.write_text(json.dumps(obj), encoding='utf-8')


def index_at(root):
    root.mkdir()
    meta = dict(version='v1.0-trainval', input_tables={'sample.json': 'a'*64},
                externally_supplied_prior=False, training_weights=[1.]*18)
    for split, ordered in [('train', ['train1']), ('val', ['val2', 'val3'])]:
        rows, frames, active, samples = [], [], [], 0
        for scene in ordered:
            ids = [scene+str(j) for j in range(9)]
            for i, token in enumerate(ids):
                eligible = 2 <= i < 5
                use = eligible or split == 'val'
                if eligible:
                    active.append(len(frames))
                rows.append(dict(token=token, scene=scene, log=scene, frame=len(frames),
                                 sample=samples if use else '', eligible=int(eligible),
                                 prev=ids[i-1] if i else '', next=ids[i+1] if i < 8 else '',
                                 sample_us=500000*i, history='|'.join(ids[i-2:i+1]) if eligible else '',
                                 future='|'.join(ids[i+1:i+5]) if eligible else ''))
                samples += int(use)
                frames.append(token)
        payload = dict(schema=1, version=meta['version'], hashes=meta['input_tables'], cams=cm.CAMERAS,
                       split=split, scenes=ordered, active=active, frames=frames)
        digest = sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        meta[split] = dict(identity=digest, frames=len(frames), windows=len(active),
                           scenes=len(ordered), samples=samples)
        with (root/(split+'.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write(root/'manifest.json', meta)
    return meta


def signature(meta, mode):
    return dict(version='v175', data=meta['version'], initialization='backbone', mode=mode,
                batch=2, epochs=1, samples=4096, seed=0, train_windows=meta['train']['samples'],
                validation_frames=meta['val']['samples'], train_id=meta['train']['identity'],
                val_id=meta['val']['identity'], origins=dict(backbone='a'*64), torch='2.0',
                runtime=dict(numpy='2', Pillow='1', torchvision='3', triton='4'),
                code={k+'.py': 'a'*64 for k in audit.COMMON | audit.EXTRA[mode]},
                learning_rates=[.0001, .003, .00001])


def scores(x):
    valid = x[:, 1].sum((1, 2)) > 0
    result = stream.protocol['summarize'](x.sum(0), len(x), int(valid.sum()))
    result.update({k+'_matched_3d': v for k, v in stream.protocol['scores'](x[valid, 0].sum(0)).items()})
    return dict(result, loaded_targets=len(x))


def save_scores(folder, dataset, counts, student):
    folder.mkdir(exist_ok=True)
    path = folder/'counts.npz'
    with path.open('wb') as f:
        np.savez_compressed(f, counts=counts, **{k: dataset[k] for k in ('scenes', 'valid', 'tokens')})
    write(folder/'scores.json', dict(counts=cm.digest(path), student=student, scores=scores(counts)))


@pytest.fixture
def runs(tmp_path, monkeypatch):
    a, b, index, out = [tmp_path/k for k in ('ref', 'new', 'index', 'report')]
    meta = index_at(index)
    for path, mode in ((a, 'reflect'), (b, 'joint_z')):
        path.mkdir()
        sig = signature(meta, mode)
        data = cm.inventory(index, sig)
        write(path/'run.json', sig)
        model = {'weights': torch.ones(18), 'spatial.bn.num_batches_tracked': torch.tensor(2),
                 'encoder.bn.running_mean': torch.zeros(2)}
        row = dict(epoch=1, n=3, batches=2, loss=7., norm=5., **dict.fromkeys(audit.BASE_LOSSES, 1.))
        if path == b:
            model[audit.KERNEL] = torch.ones(17, 2, 9)
            row['readout_joint_z'] = 1.
        monkeypatch.setattr(audit, 'SCHEMA', audit.schema(model))
        torch.save(model, path/'student.pt')
        student = cm.digest(path/'student.pt')
        write(path/'student.json', dict(identity=sig, sha256=student, curves=[row]))
        order = np.random.default_rng(np.random.SeedSequence([131, 0, 0])).permutation(3)
        visits = {data['train'][i]: 1 for i in order}
        opt = dict(param_groups=[dict(params=[i], initial_lr=lr, lr=0., fused=True, weight_decay=.0001)
                                 for i, lr in enumerate(sig['learning_rates'])],
                   state={i: dict(step=torch.tensor(2.)) for i in range(3)})
        slot = dict(identity=sig, state=dict(step=2, curves=[row], samples=0, stats={}), model=model,
                    opt=opt, visits=visits, schedule=dict(T_max=2, last_epoch=2, base_lrs=sig['learning_rates']))
        torch.save(slot, path/'slot0.pt')
        write(path/'current.json', dict(identity=sig, step=2, file='slot0.pt', sha256=cm.digest(path/'slot0.pt')))
        counts = np.zeros((18, 5, 18, 18), np.int32)
        for i, k in np.argwhere(data['valid']):
            counts[i, k, 17, 17] = 100
            counts[i, k, 7, 7] = 19+i+k
            counts[i, k, 7, 17 if path == a else 7] += 4
            counts[i, k, 10, 3] = 6
        save_scores(path/'evaluation', data, counts, student)
    return a, b, index, out, data


def run(runs):
    a, b, index, out, _ = runs
    return audit.pair(a, b, out, index=index, require_checkpoint=True)


def test_offline_recalculation_and_reporting(runs):
    rows = run(runs)
    out = runs[3]
    assert sum(r['metric'] == 'mIoU' and r['delta'] > 0 for r in rows) == 7
    assert next(r['reference'] for r in rows if r['metric'] == 'truck_as_bus_rate') == 100.
    assert cm.read(out/'audit.json')['checked_both_slots']
    for key, size in (('classes', 7*18), ('scenes', 2*len(rows)), ('leave_one_out', 2*len(rows))):
        with (out/(key+'.csv')).open() as f:
            assert len(list(csv.DictReader(f))) == size
    with pytest.raises(FileExistsError):
        run(runs)


def test_reduced_evidence_and_separate_evaluation(runs):
    a, b, index, out, _ = runs
    for p in (a, b):
        (p/'current.json').unlink()
        (p/'slot0.pt').unlink()
    (b/'evaluation').rename(b/'alternate')
    audit.pair(a, b, out, index=index, candidate_eval=b/'alternate')
    assert cm.read(out/'audit.json')['checked_both_slots'] is False
    with pytest.raises(ValueError, match='Shared evaluation'):
        audit.pair(a, b, out.parent/'another', index=index, candidate_eval=a/'evaluation')


def test_live_protocol_file_inventory(tmp_path):
    from tools.eval import student_run_v175 as runner
    class Data(list):
        pass
    train, val = Data([1]), Data([2])
    train.identity, val.identity = 'a'*64, 'b'*64
    # The identity function only hashes input bytes. No model or data is loaded.
    source = tmp_path/'backbone'
    source.write_bytes(b'test')
    for mode in audit.EXTRA:
        opts = SimpleNamespace(mode=mode, version='v1.0-mini', init='backbone', seed=0, batch=4, epochs=6)
        audit.signature(runner.identity(opts, train, val, {'backbone': source}))


@pytest.mark.parametrize('change,reason', [
    ('batch', 'Unmatched batch'), ('seed', 'Unmatched seed'), ('rate', 'budget'),
    ('code', 'Different code'), ('teacher', 'markers'), ('marker', 'markers'),
    ('visits', 'visits'), ('order', 'first epoch'), ('scheduler', 'scheduler'),
    ('step', 'optimizer updates'), ('betas', 'group options'),
    ('network', 'differs from final'), ('curve', 'Inconsistent loss'),
    ('counter', 'BN counters'), ('checkpoint', 'Missing final'), ('origin', 'Unmatched origins'),
    ('binding', 'Unbound'), ('scores', 'reproduce'), ('token', 'timeline'), ('future', 'future target'),
    ('support', 'histograms'), ('index', 'Window or target'), ('extra', 'code inventory')])
def test_fail_closed(runs, change, reason):
    _, b, index, out, data = runs
    ev = b/'evaluation'
    sig = cm.read(b/'run.json')
    info, reported = cm.read(b/'student.json'), cm.read(ev/'scores.json')
    slot = audit.load(b/'slot0.pt')
    pointer = cm.read(b/'current.json')
    if change in ('batch', 'seed'):
        sig[change] += 1
    if change == 'origin':
        sig['origins']['backbone'] = 'b'*64
    if change == 'rate':
        sig['learning_rates'][1] /= 2
    if change in ('code', 'extra'):
        sig['code']['x.py' if change == 'extra' else 'protocol_v150.py'] = 'b'*64
    if change == 'marker':
        del info['curves'][0]['readout_joint_z']
    if change == 'teacher':
        info['curves'][0]['loss_teacher'] = .01
    if change == 'curve':
        info['curves'][0]['loss'] = 0
    if change == 'visits':
        slot['visits'][data['tokens'][0]] = 1
    if change == 'order':
        slot['visits'] = dict(reversed(slot['visits'].items()))
    if change == 'scheduler':
        slot['schedule']['last_epoch'] -= 1
    if change == 'step':
        slot['opt']['state'][0]['step'] -= 1
    if change == 'betas':
        slot['opt']['param_groups'][0]['betas'] = (.7, .9)
    if change == 'network':
        slot['model'][audit.KERNEL] *= 2
    if change == 'counter':
        model = audit.load(b/'student.pt')
        model['spatial.bn.num_batches_tracked'] -= 1
        torch.save(model, b/'changed.pt')
        (b/'changed.pt').replace(b/'student.pt')
        info['sha256'] = cm.digest(b/'student.pt')
    if change == 'checkpoint':
        (b/'current.json').unlink()
    if change == 'binding':
        reported['student'] = 'a'*64
    if change == 'scores':
        reported['scores']['mIoU_avg'] += .001
    if change == 'index':
        path = index/'val.csv'
        path.write_text(path.read_text().replace('val20|val21|val22', 'wrong'))
    write(b/'run.json', sig)
    write(b/'student.json', info)
    write(ev/'scores.json', reported)
    if change in ('token', 'future', 'support'):
        counts = np.load(ev/'counts.npz')['counts']
        if change == 'token':
            data['tokens'] = list(reversed(data['tokens']))
        else:
            k = 1 if change == 'future' else 0
            i = 2 if k else 0
            counts[i, k, 7, 7] -= 1
            counts[i, k, 17, 7] += 1
        save_scores(ev, data, counts, info['sha256'])
    if change in ('network', 'order', 'scheduler', 'step', 'visits', 'betas'):
        torch.save(slot, b/'slot1.pt')
        pointer.update(file='slot1.pt', sha256=cm.digest(b/'slot1.pt'))
        write(b/'current.json', pointer)
    with pytest.raises(ValueError, match=reason):
        run(runs)
    assert not out.exists()


@pytest.mark.parametrize('seed', (0, 1))
def test_mini_reference_support_and_temporal_origin(seed):
    sig = signature(cm.read(audit.MINI/'manifest.json'), 'reflect')
    source = cm.read(audit.ARCHIVE/f'Real_v96_both_{seed}.json')
    sig.update(initialization='mini', seed=seed, origins={k: source[k+'_origin']
               for k in ('backbone', 'spatial', 'route')})
    audit.signature(sig)
    data = cm.inventory(audit.MINI, sig)
    counts = np.zeros((162, 5, 18, 18), np.int32)
    path = audit.ARCHIVE/'counts.csv.gz'
    with gzip.open(path, 'rt') as stream_file:
        rows = [row for row in csv.reader(stream_file) if row[0] == str(seed)]
    assert len(rows) == 714
    counts[data['valid']] = np.asarray([r[6:] for r in rows], np.int32).reshape(714, 18, 18)
    cm.mini_support(path, data, counts, seed)
    original = scores(counts)
    for key, (metrics, _) in cm.views(cm.aggregate(counts)).items():
        for metric in cm.PRIMARY:
            assert metrics[metric] == pytest.approx(original[metric+'_'+key], abs=1.e-10)
    counts[0, 0, 7, 7] += 1
    with pytest.raises(ValueError, match='mini GT'):
        cm.mini_support(path, data, counts, seed)
    alternate = audit.ROOT/'experiment_reports/v136/base_winner'/f'Real_v96_both_{seed}.json'
    assert cm.read(alternate)['sha256'] == sig['origins']['spatial']
    sig['origins']['route'] = cm.digest(alternate)
    with pytest.raises(ValueError, match='temporal origin'):
        audit.signature(sig)


@pytest.mark.parametrize('mode', sorted(audit.EXTRA))
def test_accepted_arm_diagnostics(mode):
    sig = dict(mode=mode, batch=4, train_windows=9, epochs=1)
    row = dict(epoch=1, n=9, batches=3, norm=1, **dict.fromkeys(audit.BASE_LOSSES, 1.))
    if mode in audit.MEAN:
        row.update(v166_mean=int(mode != 'nopair'))
        if mode != 'raymean':
            del row['loss_pair']
    elif mode in audit.HISTORY:
        row['history_'+mode] = 1.
    elif mode in audit.CUTS:
        del row['loss_pair']
        row['loss_cut_geometry'] = .01
        row['loss_'+mode] = .001
    elif mode in audit.HEIGHT:
        row['readout_'+mode] = 1.
    elif mode in audit.PAIR:
        row.update(v176_win=.5, v176_shift=.9, v176_positive=.2, v176_original=1.,
                   v176_pairs=42., v176_projected=int(mode == 'projected_pair'))
    row['loss'] = sum(v for k, v in row.items() if k.startswith('loss_'))
    assert audit.check_curves(sig, [row]) == 3
