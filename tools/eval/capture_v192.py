"""Cross-scene students, with complete held driving logs for every evaluation.

Frozen CPU export only. A test log is absent from the student's local spatial
and RGB fits AND every observation used to fit the corresponding probe.
No teacher is loaded during the image forward pass.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import capture_v184 as old, outer_camera_v164 as camera


p, outer = old.p, camera.outer
WORK = Path('work_dirs/v192_probe')
LOGS = Path('experiment_reports/v167_inventory/splits.csv')
REFERENCE = Path('experiment_reports/v184/reflect/manifest.json')
MODELS = Path('work_dirs/v164_finetune')
SCORED = Path('experiment_reports/v164')
digest = p.ar.digest


def partitions(folds, logs):
    """Drop each held scene whose driving log also contains a training scene."""
    names = [name for pair in folds.values() for name in pair]
    if len(set(names)) != len(names) or set(names) != set(logs) or not all(logs.values()):
        raise ValueError('Need one complete scene partition')
    out = {}
    for key, held in folds.items():
        train = sorted(set(names).difference(held))
        observed = {logs[s] for s in train}
        accepted = [s for s in held if logs[s] not in observed]
        out[key] = dict(train=train, test=accepted, excluded=sorted(set(held).difference(accepted)))
    return out


def protocol():
    with LOGS.open() as file:
        logs = {r['scene']: r['driving_log'] for r in csv.DictReader(file) if r['fold'] != 'dev'}
    plan = partitions(outer.FOLDS, logs)
    if {k: r['test'] for k, r in plan.items()} != {
            'A': ['scene-0061', 'scene-0655'], 'B': ['scene-0757'], 'C': []}:
        raise ValueError('Changed original logs')
    return logs, plan


def frozen(fold, seed, pack, data, plan, reference):
    """Audit both the v130 spatial start and v164 RGB finetune before loading."""
    key = f'{fold}_{seed}_reflect'
    path = MODELS/(key+'.pt')
    source = SCORED/(key+'.json')
    record = json.loads(source.read_text())
    result = json.loads(path.with_suffix('.json').read_text())
    if (record.pop('counts') != digest(source.with_suffix('.npz')) or record != result
            or record['sha256'] != digest(path)):
        raise ValueError('Inconsistent v164 model or score')
    identity = record['identity']
    train = plan['train']
    fits = [i for i, s in enumerate(pack['scenes']) if s in train]
    held = [i for i, s in enumerate(pack['scenes']) if s in outer.FOLDS[fold]]
    anchors = [i for i in data.ids if i in fits]
    if (any(j not in fits for i in anchors for j in range(i-2, i+5))
            or set(fits).intersection(held) or len(fits)+len(held) != 242):
        raise ValueError('Cross-split window')
    root = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    origin = json.loads((root/'protocol.json').read_text())
    origin.pop('argv', None)
    student = json.loads((root/'student.json').read_text())
    legacy = dict(fold=fold, seed=seed, train=fits, train_scenes=train, train_anchors=anchors,
                  test_scenes=list(outer.FOLDS[fold]), student='Real_v109_both', epochs=6)
    if (student['protocol'] != origin or any(origin[k] != v for k, v in legacy.items())
            or student['sha256'] != digest(root/'student.pth')
            or origin['hashes'][str(old.TEACHER)] != reference['teacher_sha']
            or origin['pretraining']['export'] != digest(p.ar.BACKBONE)):
        raise ValueError('Different four-scene starting point')
    current = dict(fold=fold, seed=seed, mode='reflect', training=train, train_frames=fits,
                   anchors=anchors, held=held, initial_student=origin['student'],
                   variant=camera.train.BASE_MODEL, teacher_during_finetune=False, batch=4,
                   epochs=6, spatial=student['sha256'], routes=digest(root/'routes.json'),
                   order_sha256=camera.order_sha(anchors, seed))
    if (any(identity[k] != v for k, v in current.items())
            or identity['code'][p.ar.MANIFEST.name] != digest(p.ar.MANIFEST)
            or identity['code'][p.ar.BACKBONE.name] != digest(p.ar.BACKBONE)
            or len(record['training']) != 6
            or any(v['actual_samples'] != len(anchors) for v in record['training'])):
        raise ValueError('Different training scenes or starting weights')
    model = camera.train.new_model(camera.train.BASE_MODEL).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    if (model.training or model.projector is not None or model.spatial.requires_prior
            or getattr(model.spatial, 'live_transform', None) is not None):
        raise ValueError('Unexpected inference mode')
    return model, dict(seed=seed, model=record['sha256'], score=digest(source),
                       start=digest(root/'protocol.json'), spatial=origin['student'],
                       teacher_before_finetune=True, teacher_during_finetune=False,
                       pretraining=origin['pretraining']['training_scenes'])


def observe(models, row, index, scene, matched):
    image = old.frame_for(row)
    estimates = old.captures(models, 'reflect', image)
    for estimate in estimates:
        del estimate['_accepted']
    values = {k: torch.stack([z[k] for z in estimates]) for k in estimates[0]}
    truth = old.truth(image, row)
    record = dict(index=index, scene=scene, token=row['token'], labels=old.digest_labels(truth),
                  hits=int((truth['hc'] >= 0).sum()))
    if matched != record:
        raise ValueError('Window or first surfaces differ from v184')
    values.update(truth)
    values['land'] = torch.stack([old.landing(image.points, row['gt'][0], row['mask'][0],
                                             v['candidate']) for v in estimates])
    return values, record


def sources():
    files = (Path(__file__), Path(old.__file__), Path(old.base.__file__),
             Path(camera.__file__), Path(outer.__file__), LOGS, REFERENCE)
    return {str(path.resolve().relative_to(Path.cwd())): digest(path) for path in files}


@torch.inference_mode()
def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == WORK):
        raise ValueError('Use CPU and a separate smoke output')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start = p.now()
    files = {**p.sources(), **sources()}
    logs, plan = protocol()
    ref = json.loads(REFERENCE.read_text())['cache']
    previous = {v['index']: v for v in ref['frames']}
    pack, data, scenes = old.base.train_only()
    if sorted(data.ids) != sorted(previous) or scenes != sorted(logs):
        raise ValueError('Different original training windows')
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for fold, spec in plan.items():
        if not spec['test']:
            continue
        out = args.out/fold
        out.mkdir()
        models, states = zip(*(frozen(fold, z, pack, data, spec, ref) for z in (0, 1)))
        observed, outputs = [], {}
        for scene in spec['train']+spec['test']:
            ids = [i for i in data.ids if pack['scenes'][i] == scene]
            if args.smoke:
                ids = ids[:1]
            print(p.now(), 'begin', fold, scene, len(ids), flush=True)
            chunks = []
            for i in ids:
                values, record = observe(models, data.rows[i], i, scene, previous[i])
                chunks.append(values)
                observed.append(record)
            path = out/(scene+'.npz')
            with path.open('xb') as file:
                np.savez(file, ids=np.array(ids), **{k: torch.stack(
                    [v[k] for v in chunks]).numpy() for k in chunks[0]})
            outputs[path.name] = digest(path)
            del chunks, values
            print(p.now(), 'done', fold, scene, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  flush=True)
        results[fold] = dict(models=states, frames=observed, outputs=outputs)
        del models
    total = sum(r['scene'] in plan[k]['test'] for k, v in results.items() for r in v['frames'])
    if total != (3 if args.smoke else 103):
        raise ValueError('Not the complete log-clean test subset')
    info = dict(argv=sys.argv, start=start, end=p.now(), smoke=args.smoke, logs=logs, plan=plan,
                test=total, original_windows=digest(p.ar.MANIFEST), files=files, folds=results,
                device='cpu', threads=torch.get_num_threads(), teacher_sha=ref['teacher_sha'],
                torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (args.out/'manifest.json').open('x') as file:
        json.dump(info, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=WORK)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
