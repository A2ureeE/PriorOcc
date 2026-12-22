"""2 Hz metadata, geometry, matching and evaluation. No nuScenes or CUDA."""
import pickle
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
UTILS = ROOT / 'projects/mmdet3d_plugin/models/model_utils'
infos = runpy.run_path(str(TOOLS / 'create_4d_forecast_infos.py'))
check = runpy.run_path(str(TOOLS / 'eval/check_4d.py'))
motion = runpy.run_path(str(UTILS / 'ego_residual.py'))
config = runpy.run_path(str(ROOT / 'projects/configs/priorocc/priorocc-4d-r50-lite.py'))
TIMES = [0.5, 1., 1.5, 2.]


def test_p0_metadata_and_legacy_are_independent(tmp_path):
    frames = []
    for scene in ('a', 'b'):
        for i in range(11):
            path = tmp_path / (scene + str(i))
            path.mkdir()
            np.savez(path / 'labels.npz', semantics=i)
            frames.append(dict(scene_token=scene, token=path.name, occ_path=str(path),
                               timestamp=len(frames) * 500000))
    for split in ('train', 'val'):
        (tmp_path / f'test_infos_{split}.pkl').write_bytes(pickle.dumps(
            dict(infos=frames[::-1], metadata=dict(version='mini'))))
    create = infos['create_forecast_infos']
    args = (str(tmp_path), 'test', 'v1.0-mini')
    create(*args, legacy=True)
    legacy = tmp_path / 'test_infos_val_forecast.pkl'
    before = legacy.read_bytes()
    create(*args)
    assert legacy.read_bytes() == before
    assert pickle.loads(before)['infos'][2]['forecast']['future_indices'] == [4, 6, 8]
    p0 = tmp_path / 'test_infos_val_forecast_2s.pkl'
    dataset = pickle.loads(p0.read_bytes())
    fc = [r['forecast'] for r in dataset['infos']]
    assert dataset['metadata']['forecast_valid_total'] == 10
    assert [i for i, item in enumerate(fc) if item] == [2, 3, 4, 5, 6, 13, 14, 15, 16, 17]
    assert fc[2]['history_tokens'] == ['a0', 'a1', 'a2']
    assert fc[2]['future_tokens'] == ['a3', 'a4', 'a5', 'a6']
    assert fc[2]['horizons_sec'] == TIMES
    assert [int(np.load(Path(p) / 'labels.npz')['semantics'])
            for p in fc[2]['future_occ_paths']] == [3, 4, 5, 6]
    fc[2]['future_occ_paths'].reverse()
    p0.write_bytes(pickle.dumps(dataset))
    with pytest.raises(AssertionError):
        infos['verify_forecast_pkl'](p0)
    create(*args, max_samples=2)
    sample = pickle.loads(p0.read_bytes())
    assert sum(bool(r['forecast']) for r in sample['infos']) == 2
    assert sample['metadata']['forecast_valid_total'] == 10


def test_new_config_keeps_original_history_and_head_budget():
    model = config['model']
    assert list(model['horizons_sec']) == TIMES
    assert sum(model['future_loss_weights']) == pytest.approx(2.2)
    assert model['num_adj'] == 2
    for split in ('train', 'val', 'test'):
        data = config['data'][split]
        assert data['ann_file'].endswith('_forecast_2s.pkl')
        assert list(data['expected_horizons']) == TIMES
        assert list(range(*data['multi_adj_frame_id_cfg'])) == [1, 2]
    head = motion['EgoResidualPredictor'](
        hidden=model['forecast_hidden'], steps=len(TIMES), step_seconds=TIMES[0])
    assert sum(p.numel() for p in head.parameters()) <= 91446


def test_half_second_grids_match_integer_steps_with_turns_and_flips():
    ego_grids = motion['ego_grids']
    past = torch.eye(4).repeat(4, 1, 1)
    curr = past.clone()
    curr[:, :2, 3] = torch.tensor([1.1, -0.75])
    angles = torch.tensor([0., 0.72, -1.9, 3.14])
    c, s = angles.cos(), angles.sin()
    curr[:, :2, :2] = torch.stack((c, -s, s, c), dim=1).view(4, 2, 2)
    aug = torch.eye(3).repeat(4, 1, 1)
    aug[1, 0, 0] = aug[2, 1, 1] = -1.
    old = ego_grids(past, curr, aug, 11, 19, 0.4, 3)
    new = ego_grids(past, curr, aug, 11, 19, 0.4, 4, step_seconds=0.5)
    torch.testing.assert_close(new[:, [1, 3]], old[:, :2], atol=2e-6, rtol=1e-5)
    # Centre of a rectangular grid, straight motion, expressed in metres.
    actual = new[0, :, 5, 9] * torch.tensor([3.8, 2.2])
    torch.testing.assert_close(actual, torch.tensor(TIMES)[:, None] * curr[0, :2, 3])


def test_rigid_supervision_and_forecast_use_the_same_half_steps():
    past = torch.eye(4)[None]
    now = past.clone()
    now[:, 0, 3] = 0.8
    bda = torch.eye(3)[None]
    score = torch.randn(1, 12, 6, 1, 2, requires_grad=True)
    bev = torch.randn(1, 4, 6, 12)
    p = torch.zeros(1, 3, 6, 12)
    head = motion['EgoResidualPredictor'](channels=4, prior_classes=3, output_channels=2,
                                          hidden=8, rank=3, steps=4, step_seconds=0.5)
    outputs = list(head(bev, score, [p, p], past, now, bda))
    assert len(outputs) == 4
    for n, out in enumerate(outputs, 1):
        torch.testing.assert_close(out[:, :-n], score[:, n:], atol=1e-5, rtol=1e-5)
    sum(o.square().mean() for o in outputs).backward()
    grad = head.trunk[-1].weight.grad.reshape(4, -1)
    assert torch.isfinite(grad).all() and (grad.abs().sum(1) > 0).all()
    poses = torch.stack((now, past, past), 1)
    inputs = [None, None, poses, None, None, None, bda]
    labels = torch.full((1, 12, 6, 1), 17)
    labels[:, 7] = 4
    targets = torch.stack([labels.roll(-k, 1) for k in (1, 2, 3, 4)], 1)
    weights = motion['change_weights'](inputs, labels, torch.ones_like(labels),
                                        targets, 0.4, 1., step_seconds=0.5)
    assert len(weights) == 4 and all((w == 1).all() for w in weights)


def test_compare_shared_seconds_and_reject_mismatched_grid():
    slots = check['forecast_slots']
    assert slots(TIMES, TIMES)[1] == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert slots([1, 2, 3], TIMES, True) == ([1., 2.], [(0, 1), (1, 3)])
    with pytest.raises(ValueError):
        slots([1, 2, 3], TIMES)
    with pytest.raises(ValueError):
        slots(TIMES, TIMES[::-1])
    row = dict(anchors='same', samples=10, forecast_history=True, dataset_size=11,
               horizons_sec=TIMES, scores=[[n] * 17 for n in range(5)])
    assert not check['full_run'](row)
    legacy = dict(row, horizons_sec=[1., 2.], scores=[[0] * 17] * 3)
    _, new = check['paired'](legacy, row)
    assert new[:, 0].tolist() == [0, 2, 4]
    assert [r['vru_delta'] for r in check['compare_vru'](legacy, row)] == [0, 2, 4]
    with pytest.raises(ValueError):
        check['paired'](dict(legacy, anchors='different'), row)


def test_lite_train_and_inference_slots(monkeypatch):
    """Run Lite's real training and inference loops with a small surrogate BEV."""
    import sys
    from types import SimpleNamespace as NS

    class Head(torch.nn.Module):
        in_dim, Dz, num_classes = 8, 1, 18

        def forward(self, bev):
            return torch.cat([bev, bev, bev[:, :2]], 1).permute(0, 3, 2, 1).unsqueeze(3)

        def loss(self, logits, labels, mask, voxel_weights=None):
            return dict(loss_occ=logits.mean() * 0 + labels.float().mean())

    class Encoder(torch.nn.Module):
        def __init__(self, **kw):
            super().__init__()
            self.num_frame = kw['num_adj'] + 1
            self.with_prev = kw['with_prev']
            self.align_after_view_transfromation = kw['align_after_view_transfromation']
            self.upsample = self.pre_process = False
            self.semantic_injector = NS(num_classes=17)
            self.img_view_transformer = NS(grid_config=config['grid_config'], collapse_z=True)
            self.occ_head = Head()

    patch = lambda name, **kw: monkeypatch.setitem(sys.modules, name, NS(**kw))
    patch('mmdet3d.models', DETECTORS=NS(register_module=lambda: lambda cls: cls))
    patch('_lite_test.detectors.bevdet_occ', BEVDepth4DOCC=Encoder)
    patch('_lite_test.model_utils.ego_residual', EgoResidualPredictor=motion['EgoResidualPredictor'],
          change_weights=motion['change_weights'])
    patch('_lite_test.model_utils.semantic_injector', semantic_ce=None)
    prior = runpy.run_path(str(UTILS / 'prior_supervision.py'))
    patch('_lite_test.model_utils.prior_supervision', **{k: v for k, v in prior.items()
                                                         if not k.startswith('_')})
    lite = runpy.run_path(str(UTILS.parent / 'detectors/priorocc_4d_lite.py'),
                          run_name='_lite_test.detectors.lite')['PriorOcc4DLite']
    model = lite(**config['model'], transport_weight=.1)
    pose = torch.eye(4)[None]
    bda = torch.eye(3)[None]
    bev = torch.randn(1, 8, 8, 8)
    p = torch.rand(1, 17, 8, 8)
    model._encode = lambda *args: (bev, None, None, ([p, p], pose, pose, bda))
    inputs = [None, None, pose.repeat(1, 18, 1, 1), None, None, None, bda]
    gt = torch.full((1, 8, 8, 1), 4)
    future = torch.stack([gt + i for i in range(4)], dim=1)
    kwargs = dict(img_inputs=inputs, voxel_semantics=gt, mask_camera=torch.ones_like(gt),
                  future_voxel_semantics=future, future_mask_camera=torch.ones_like(future))
    losses = model.forward_train(**kwargs)
    for k, t in enumerate(TIMES):
        assert f'loss_prior_{t:g}s' in losses
        assert losses[f'loss_occ_future_{t:g}s'].item() == pytest.approx(
            (4 + k) * model.future_loss_weights[k])
    assert len(losses) == 9 and not model.occ_head.dynamic_boost_active
    result = model.eval().simple_test(None, None, img=inputs)
    assert result['horizons_sec'] == TIMES and len(result['occ_future']) == 4
    assert all(np.array_equal(out[0], result['occ_current'][0]) for out in result['occ_future'])
    with pytest.raises(ValueError, match='label count'):
        model.forward_train(**dict(kwargs, future_voxel_semantics=future[:, :3]))
