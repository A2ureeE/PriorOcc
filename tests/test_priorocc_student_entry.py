"""Check RGB-only student deployment and the matching training targets on CPU."""
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
import torch

from tools.eval import check_priorocc_v7_images as smoke
from tools.eval import predict_priorocc_v8 as deploy


def test_identically_shaped_students_cannot_exchange_saved_weights(tmp_path):
    early = tmp_path/'Real_v90_early_0.pth'
    height = tmp_path/'Real_v90_height_0.pth'
    early.write_bytes(b'early')
    height.write_bytes(b'height')
    record = dict(args=dict(variants=['Real_v90_early','Real_v90_height'],fold=5),
                  checkpoints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (early,height)})
    (tmp_path/'run.json').write_text(json.dumps(record))
    assert deploy.student_settings(early)==('Real_v90_early',True)
    smoke.bench.verify_fold(height,5)
    early.write_bytes(height.read_bytes())
    with pytest.raises(ValueError,match='content'):
        deploy.student_settings(early)
    with pytest.raises(ValueError,match='content'):
        smoke.bench.verify_fold(early,5)


def test_legacy_and_aligned_run_metadata_and_explicit_overrides(tmp_path):
    checkpoint = tmp_path / 'Real_v8_pair_0.pth'
    assert deploy.student_settings(checkpoint) == ('Real_v8_pair', False)
    assert deploy.student_settings(tmp_path / 'weights.pth') == ('Real_v8_student', False)
    assert smoke.training_settings(checkpoint) == (smoke.bench.CACHE_FILE, 0)
    run = tmp_path / 'run.json'
    for name, aligned in [('index_v1.pt', False), ('mini_aligned.pt', True), ('v86_rgb.pt', True)]:
        cache = Path('work_dirs') / name
        run.write_text(json.dumps(dict(args=dict(cache=str(cache), fold=5))))
        assert deploy.student_settings(checkpoint) == ('Real_v8_pair', aligned)
        assert deploy.student_settings(checkpoint, not aligned)[1] == (not aligned)
        assert smoke.training_settings(checkpoint) == (smoke.bench.ROOT / cache, 5)
        assert smoke.training_settings(checkpoint, tmp_path / name, 1) == (tmp_path / name, 1)
    run.write_text(json.dumps(dict(args=dict(cache='unknown.pt'))))
    with pytest.raises(ValueError, match='pixel-center'):
        deploy.student_settings(checkpoint)
    assert deploy.student_settings(checkpoint, True)[1]


def test_surface_smoke_uses_visible_training_gt_without_segmentation(monkeypatch):
    grid = dict(x=(0., 2., 1.), y=(0., 2., 1.), z=(0., 1., 1.))
    monkeypatch.setattr(smoke.bench, 'GRID_CFG', grid)
    pts = torch.zeros(1, 2, 2, 2, 3)
    pts[..., 0] = torch.tensor([1., 3.])
    pts[:, 1, :, :, 1] = 1.
    gt = torch.tensor([7, 17, 17, 15]).view(1, 2, 2, 1)
    visible = torch.ones_like(gt, dtype=torch.bool)
    offline = torch.zeros(1, 17, 2, 2)
    offline[:, 4] = 1.
    pack = {'segs': [offline]}
    for variant in smoke.bench.SURFACE_STUDENTS:
        q, pairs = smoke.training_targets(variant, {}, 0, pts, gt, visible)
        assert q[0, 7, 0, 0] == q[0, 15, 0, 0] == .5
        assert len(pairs) == 8 and not q[:, 4].any()
        q2, pairs2 = smoke.training_targets(variant, pack, 0, pts, gt, visible)
        torch.testing.assert_close(q2, q)
        torch.testing.assert_close(pairs2, pairs)
        q0, pairs0 = smoke.training_targets(variant, {}, 0, pts, gt, ~visible)
        assert not q0.any() and len(pairs0) == 0
    q, pairs = smoke.training_targets('Real_v8_pair', pack, 0, pts, gt, visible)
    torch.testing.assert_close(q, offline)
    assert len(pairs) == 8


def test_predict_surface_student_needs_only_six_images_and_calibration(tmp_path, monkeypatch):
    # Neither the training cache nor a sample index exists. The encoder and
    # model are lightweight stubs, the manifest and image preprocessing are real.
    variant = smoke.bench.SURFACE_STUDENTS[0]
    ckpt = tmp_path / (variant + '_0.pth')
    torch.save({}, ckpt)
    (tmp_path / 'run.json').write_text(json.dumps(dict(args=dict(
        cache='work_dirs/v86_rgb.pt', variants=[variant]))))
    image = tmp_path / 'frame.png'
    Image.new('RGB', (352, 256)).save(image)
    pose = torch.eye(4)
    pose[1, 3] = 1.25
    k = [[70., 0., 125.], [0., 80., 70.], [0., 0., 1.]]
    camera = dict(img_path=image.name, K=k, s2e=pose.tolist())
    manifest = tmp_path / 'views.json'
    manifest.write_text(json.dumps(dict(cams=[camera] * 6)))

    class Encoder(torch.nn.Module):
        depth_w = depth_b = None

        def forward(self, x):
            assert x.shape == (6, 3, 256, 704)
            return x

    class Model(torch.nn.Module):
        def __init__(self, name, *args):
            super().__init__()
            assert name == variant

        def forward(self, features, intrinsics):
            assert intrinsics[:, 0, 2].eq(250.5).all()
            assert intrinsics[:, 1, 2].eq(70.).all()
            return torch.arange(18.).expand(1, 200, 200, 16, 18)

    def frustum(poses, intrinsics, device):
        torch.testing.assert_close(poses, pose.expand(6, 4, 4))
        return intrinsics

    monkeypatch.setattr(deploy.source, 'FrozenFlashOccBackbone', lambda _: Encoder())
    monkeypatch.setattr(deploy.source, 'build_index', lambda: pytest.fail('Unexpected dataset lookup'))
    monkeypatch.setattr(deploy.bench, 'RealV7BenchModel', Model)
    monkeypatch.setattr(deploy.bench, 'make_frustum_ego', frustum)
    pred = deploy.predict(manifest, None, ckpt, torch.device('cpu'))
    assert pred.shape == (200, 200, 16) and (pred == 17).all()
