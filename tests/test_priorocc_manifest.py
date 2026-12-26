"""CPU checks for the one-frame deployment parity audit."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from tools.eval import check_student_manifest as audit


@pytest.fixture
def sample(tmp_path):
    names = [s for s, n in audit.bench.MINI_SIZES.items() for _ in range(n)]
    train, val = audit.bench.scene_split(names, 5)
    variant = audit.bench.SURFACE_STUDENTS[0]
    args = dict(cache='work_dirs/v86_rgb.pt', fold=5, n_seeds=2, variants=[variant])
    (tmp_path / 'run.json').write_text(json.dumps(dict(args=args, train=train, val=val)))
    ckpts = [tmp_path / f'{variant}_{i}.pth' for i in range(2)]
    for ckpt in ckpts:
        torch.save({}, ckpt)
    is_val = torch.zeros(len(names), dtype=torch.bool)
    is_val[audit.bench.scene_split(names, 0)[1]] = True
    k = torch.tensor([[2., 0., 2.5], [0., 2., 2.5], [0., 0., 1.]])
    pose = torch.eye(4)
    pose[0, 3] = 5.
    pack = dict(scenes=names, is_val=is_val, gt_paths=[f'{names[0]}/a/labels.npz'],
                K=k.repeat(1, 6, 1, 1), s2e=pose.repeat(1, 6, 1, 1),
                feats=torch.ones(1), depth_w=None, depth_b=None)
    return pack, ckpts


def test_guard_split_cache_and_student_identity(sample, tmp_path):
    pack, ckpts = sample
    assert audit.train_frame(pack, ckpts)[0] == 0
    with pytest.raises(ValueError, match='segmentation'):
        audit.train_frame(dict(pack, segs=None), ckpts)
    with pytest.raises(ValueError, match='original student'):
        audit.train_frame(pack, [tmp_path / 'Real_v82_order_0.pth'])
    with pytest.raises(ValueError, match='variant or seed'):
        audit.train_frame(pack, [tmp_path / 'Real_v8_pair_0.pth'])
    with pytest.raises(ValueError, match='variant or seed'):
        audit.train_frame(pack, [tmp_path / (audit.bench.SURFACE_STUDENTS[0] + '_2.pth')])
    run = tmp_path / 'run.json'
    meta = json.loads(run.read_text())
    meta['train'].pop(0)
    run.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='split'):
        audit.train_frame(pack, ckpts)


def test_independent_alignment_and_manifest_cleanup(sample, tmp_path, monkeypatch):
    pack, ckpts = sample
    root = tmp_path / 'mini'
    meta = root / 'v1.0-mini'
    meta.mkdir(parents=True)
    monkeypatch.setattr(audit.source, 'DATA_ROOT', root)
    q = [1., 0., 0., 0.]
    tables = dict(
        scene=[dict(name=pack['scenes'][0], first_sample_token='a')],
        ego_pose=[dict(token=t, translation=[x, 0., 0.], rotation=q)
                  for t, x in [('ref', 200.), ('capture', 203.)]],
        calibrated_sensor=[dict(token='sensor', translation=[2., 0., 0.], rotation=q,
                                camera_intrinsic=[[1., 0., 1.], [0., 1., 1.], [0., 0., 1.]])],
        sample_data=[dict(sample_token='a', is_key_frame=True, filename='samples/LIDAR_TOP/x.bin',
                          ego_pose_token='ref')])
    for channel in audit.source.CAM_ORDER:
        path = root / 'samples' / channel / 'x.png'
        path.parent.mkdir(parents=True)
        Image.new('RGB', (352, 128)).save(path)
        tables['sample_data'].append(dict(sample_token='a', is_key_frame=True,
                                          filename=path.relative_to(root).as_posix(),
                                          ego_pose_token='capture', calibrated_sensor_token='sensor'))
    for name, records in tables.items():
        (meta / (name + '.json')).write_text(json.dumps(records))

    paths = []
    cache = tmp_path / 'cache.pt'
    torch.save(pack, cache)
    out = tmp_path / 'report.json'
    args = SimpleNamespace(cache=cache, out=out, device=torch.device('cpu'), backbone=None,
                           checkpoints=ckpts)
    reference = np.full((200, 200, 16), 17, dtype=np.uint8)
    reference[0, 0, 0] = 1

    def predict(path, backbone, ckpt, device):
        paths.append(path)
        data = json.loads(path.read_text())
        assert set(data) == {'cams'} and len(data['cams']) == 6
        assert all(set(c) == {'img_path', 'K', 's2e'} for c in data['cams'])
        pred = reference.copy()
        if ckpt == ckpts[1]:
            pred[0, 0, :2] = 2
        return pred

    monkeypatch.setattr(audit.deploy, 'predict', predict)
    monkeypatch.setattr(audit, 'cached_prediction', lambda *args: reference)
    monkeypatch.setattr(torch.backends.cuda.matmul, 'allow_tf32', False)
    monkeypatch.setattr(torch.backends.cudnn, 'allow_tf32', False)
    audit.run(args)
    assert len(paths) == 2 and not paths[0].exists()
    assert str(tmp_path) not in out.read_text()
    first, second = json.loads(out.read_text())['comparisons']
    assert first['different'] == 0 and second['different'] == 2
    assert second['free_occupied_flips'] == second['occupied_class_changes'] == 1
    for key in ('K', 's2e'):
        args.out = tmp_path / (key + '.json')
        torch.save(dict(pack, **{key: pack[key] + 1e-4}), cache)
        with pytest.raises(ValueError, match='calibration mismatch'):
            audit.run(args)
        assert not args.out.exists()
    assert len(paths) == 2
