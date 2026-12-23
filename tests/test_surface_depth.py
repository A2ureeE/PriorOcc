"""Exercise the training path without an MMCV installation or a GPU."""
import ast
from contextlib import nullcontext
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'projects/mmdet3d_plugin/models'
ray = SimpleNamespace(**runpy.run_path(str(MODELS / 'model_utils/ray_coupling.py')))


def test_depth_histogram_order_validity_and_class_boundary():
    image = torch.tensor([[[[1., 1.2, 0., 0.], [2., 4.9, 5., float('nan')]],
                           [[0., 2., 1., 3.], [0., 3., 3., 4.]]]])
    counts = ray.patch_depth_counts(image, 2, [1., 5., 1.], 4)
    assert counts.tolist() == [[2, 1, 0, 1], [0]*4, [0, 1, 1, 0], [1, 0, 2, 1]]
    pairs = torch.tensor([[0, 3, 15, 1], [-1]*4, [1, -1, -1, -1], [0, 2, 11, 3]])
    regions = ray.surface_depth_targets(counts, pairs)
    expected = torch.tensor([[1/3, 1/6, 0, .5], [0]*4, [0, .5, .5, 0], [.5, 0, 1/3, 1/6]])
    torch.testing.assert_close(regions, expected)
    torch.testing.assert_close(ray.surface_depth_targets(counts, pairs, 'returns'),
                               counts / counts.sum(1, True).clamp_min(1))
    assert ray.surface_depth_targets(counts, pairs, 'pairs')[2].tolist() == [0, 1, 0, 0]
    # A hidden or contradictory primary may not authorize a farther depth.
    pairs[0, 0], pairs[2, 0] = -1, 2
    for mode in ('regions', 'returns'):
        out = ray.surface_depth_targets(counts, pairs, mode)
        assert out[0].tolist() == [1, 0, 0, 0]
        assert out[2].tolist() == [0, 1, 0, 0]
    with pytest.raises(ValueError):
        ray.patch_depth_counts(image, 3, [1., 5., 1.], 4)


def test_semantic_interval_preserves_rare_surface_and_rejects_missing_boundary():
    counts = torch.tensor([[1., 0., 42., 57.]])
    pairs = torch.tensor([[0, 2, 11, 88]])
    torch.testing.assert_close(ray.surface_depth_targets(counts, pairs)[0, 0], torch.tensor(.5))
    pairs[:, 1] = 1
    torch.testing.assert_close(ray.surface_depth_targets(counts, pairs), counts/100)
    # With one bin on each side the new loss target matches the original.
    pairs[:, 1] = 2
    counts[:, -1] = 0
    torch.testing.assert_close(ray.surface_depth_targets(counts, pairs),
                               ray.surface_depth_targets(counts, pairs, 'pairs'))


def test_real_data_audit_distinguishes_more_returns_from_semantic_reweighting():
    audit = runpy.run_path(str(ROOT / 'tools/eval/audit_teacher_support.py'))['depth_support']
    depth = torch.tensor([[[1., 3., 1., 2.], [3., 3., 1., 1.]]])
    pairs = torch.tensor([[[[0, 2, 11, 8], [0, -1, -1, -1]]]])
    near = torch.tensor([[[7, 4]]])
    report = audit(depth, pairs, near, 7, [1., 5., 1.], ray)
    assert report['depth_observed'] == 2
    assert report['depth_changed_from_pairs'] == 1
    assert report['depth_changed_from_returns'] == report['class_depth_changed_from_returns'] == 1


@pytest.mark.parametrize('mode', ['pairs', 'returns', 'regions'])
def test_actual_depth_loss_uses_selected_training_target(monkeypatch, mode):
    tree = ast.parse((MODELS / 'necks/view_transformer.py').read_text())
    cls = next(n for n in tree.body if getattr(n, 'name', '') == 'LSSViewTransformerBEVDepth')
    methods = [n for n in cls.body if getattr(n, 'name', '') in
               ('get_depth_loss', 'get_downsampled_gt_depth')]
    for method in methods:
        method.decorator_list.clear()
    env = dict(torch=torch, F=F, __package__='_probe.necks', autocast=lambda **kw: nullcontext())
    monkeypatch.setitem(sys.modules, '_probe.model_utils.ray_coupling', ray)
    exec(compile(ast.Module(methods, type_ignores=[]), '<depth loss>', 'exec'), env)
    model = SimpleNamespace(sid=False, D=4, downsample=2, loss_depth_weight=1.,
                            grid_config={'depth': [1., 5., 1.]}, depth_target=mode)
    model.get_downsampled_gt_depth = lambda x: env['get_downsampled_gt_depth'](model, x)
    image = torch.tensor([[[[1., 3.], [3., 4.]]]])
    pairs = torch.tensor([[[[[0, 2, 11, 8]]]]])
    x = torch.tensor([.4, .3, .2, .1], requires_grad=True)
    pred = x.softmax(0)
    value = env['get_depth_loss'](model, image, pred[None, :, None, None], pairs)
    expected = dict(pairs=[.5, 0., .5, 0.], returns=[.25, 0., .5, .25],
                    regions=[.5, 0., 1/3, 1/6])
    reference = F.binary_cross_entropy(pred, torch.tensor(expected[mode]), reduction='sum')
    torch.testing.assert_close(value, reference)
    value.backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    if mode != 'pairs':
        cfg = runpy.run_path(str(ROOT / f'projects/configs/priorocc/priorocc-4d-next-{mode}.py'))
        assert cfg['_base_'] == ['./priorocc-4d-next-balanced.py']
        assert cfg['model'] == {'img_view_transformer': {'depth_target': mode}}
