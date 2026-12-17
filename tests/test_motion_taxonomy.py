"""Independent contract between the 2D teacher, Occ3D channels and both SMPs."""
import ast
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / 'projects/mmdet3d_plugin'
UTIL = PLUGIN / 'models/model_utils'
NAMES = ('others barrier bicycle bus car construction_vehicle motorcycle pedestrian '
         'traffic_cone trailer truck driveable_surface other_flat sidewalk terrain '
         'manmade vegetation').split()


@pytest.fixture(params=['SemanticMotionPrior', 'SemanticMultimodalMotionPrior'])
def pair(request, monkeypatch):
    registry = SimpleNamespace(register_module=lambda: lambda cls: cls)
    monkeypatch.setitem(sys.modules, 'mmdet.models', SimpleNamespace(NECKS=registry))
    monkeypatch.setitem(sys.modules, 'mmcv.cnn', SimpleNamespace(
        build_conv_layer=None, build_norm_layer=None))
    decoder = runpy.run_path(str(UTIL / 'dyn_sta_decoder.py'))['SemanticDynStaSeparator']
    prior = runpy.run_path(str(UTIL / 'semantic_motion_prior.py'))[request.param]
    return decoder, prior


def test_teacher_and_eval_order():
    def literal(path, key):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Assign) and any(
                    getattr(t, 'id', getattr(t, 'attr', '')) == key for t in node.targets):
                return ast.literal_eval(node.value)
        raise AssertionError(key)
    mapping = literal(ROOT / 'tools/generate_2d_seg_labels.py', 'CITYSCAPES_TO_NUSCENES')
    assert [mapping[i] for i in (6, 7, 10, 16)] == [255]*4
    assert [NAMES[mapping[i]] for i in (11, 13, 14, 15, 17, 18)] == [
        'pedestrian', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
    actual = literal(PLUGIN / 'core/evaluation/occ_metrics.py', 'class_names')
    assert actual[:17] == NAMES
    mobile = runpy.run_path(str(UTIL / 'prior_supervision.py'))['MOBILE']
    assert mobile == runpy.run_path(str(UTIL / 'semantic_tracks.py'))['MOBILE_IDS']
    assert mobile == (2, 3, 4, 5, 6, 7, 9, 10)


def test_channel_routing_and_losses(pair):
    decoder, prior = pair
    model = prior()
    x = torch.eye(17).view(17, 17, 1, 1)
    dyn, sta, masks = decoder()(x, torch.ones_like(x[:, :1]))
    assert torch.equal(masks, x)
    assert dyn.flatten().nonzero().flatten().tolist() == [2,3,4,5,6,7,9,10]
    assert sta.flatten().nonzero().flatten().tolist() == [1,8,11,12,13,14,15,16]
    flow = torch.tensor([4., 0.]).reshape(1, 1, 2, 1, 1)
    if hasattr(model, 'mode_logits'):
        flow = flow[:, None].expand(-1, model.num_modes, -1, -1, -1, -1)
        with torch.no_grad():
            model.group_mode_logits[2, 0] = 1.
        assert torch.equal(model.mode_logits(x)[:, 0], x[:, 7, 0, 0])
    for cid, name in enumerate(NAMES):
        mask = masks[cid:cid+1]
        losses = model.regularization_losses(model(flow, mask), mask)
        assert losses['static_flow'].item() == pytest.approx(4. if sta[cid] else 0., abs=1e-5), name
        assert losses['nonrigid_bound'].item() == pytest.approx(
            4. if name == 'pedestrian' else 0., abs=1e-5), name
        expected = {'rigid_vehicle': [3,4,5,9,10], 'rigid_small': [2,6],
                    'nonrigid_ped': [7], 'static': [1,8,11,12,13,14,15,16]}
        for g, group in enumerate(model.group_names):
            assert model.membership[g, cid].item() == (cid in expected[group]), name
    two = torch.cat([flow, flow * 0], -1)
    for other, smooth in [(4, True), (10, False), (2, False)]:
        loss = model.regularization_losses(two, torch.cat([x[4:5], x[other:other+1]], -1))
        assert bool(loss['rigid_smooth'] > 0) == smooth
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    for mask in (x[:1], x[:1]*0):
        torch.testing.assert_close(model(flow, mask), flow)
    torch.testing.assert_close(model(flow, .75*x[:1]+.25*x[4:5]), .875*flow)


def test_checkpoint_cannot_reassign_groups(pair):
    decoder, prior = pair
    dec = decoder()
    dec.load_state_dict(decoder(dynamic_class_ids=list(range(11)),
                                static_class_ids=list(range(11,17))).state_dict())
    assert 8 in dec.static_class_ids and 10 in dec.dynamic_class_ids
    old = prior(class_groups=dict(rigid_vehicle=[0,1,2,3,4], rigid_small=[5,6,7,9],
                                  nonrigid_ped=[8], static=list(range(10,17))))
    old.alpha_logit.data.fill_(7.)
    checkpoint = torch.nn.ModuleDict({'motion': old, 'head': torch.nn.Linear(2,1)}).state_dict()
    model = torch.nn.ModuleDict({'motion': prior(), 'head': torch.nn.Linear(2,1)})
    with pytest.warns(UserWarning, match='Incompatible SMP'):
        model.load_state_dict(checkpoint, strict=True)
    assert model.motion.alpha_logit.item() == 0
    assert model.motion.nonrigid_ids.tolist() == [7]
    assert checkpoint['motion.nonrigid_ids'].tolist() == [8]
    torch.testing.assert_close(model.head.weight, checkpoint['head.weight'])
    model.motion.alpha_logit.data.fill_(3.)
    restored = prior()
    ema = model.motion.state_dict()
    ema['membership'] = ema['membership'] * 0.99999
    restored.load_state_dict(ema, strict=True)
    assert torch.equal(restored.membership, model.motion.membership)
    assert restored.alpha_logit.item() == 3.


def test_legacy_filter_only_on_cityscapes_pngs(monkeypatch, tmp_path):
    from PIL import Image
    import numpy as np
    registry = SimpleNamespace(register_module=lambda: lambda cls: cls)
    monkeypatch.setitem(sys.modules, 'mmdet3d.datasets.builder', SimpleNamespace(PIPELINES=registry))
    loader = runpy.run_path(str(PLUGIN / 'datasets/pipelines/loading_temporal_seg2d.py'))[
        'LoadTemporalSemanticSeg2D']
    path = tmp_path / 'mask.png'
    image = np.array([[7,8,9,10,255]], dtype=np.uint8)
    Image.fromarray(image).save(path)
    for old, expected in [(True, [[7,255,255,10,255]]), (False, image.tolist())]:
        transform = loader(target_size=(1,5), legacy_cityscapes=old)
        assert transform._load_and_resize(path, None).tolist() == expected


def test_version_configs():
    cfg = ROOT / 'projects/configs/priorocc'
    def merged(name):
        local = runpy.run_path(str(cfg / name))
        def merge(left, right):
            for k, v in right.items():
                if isinstance(v, dict) and isinstance(left.get(k), dict):
                    merge(left[k], v)
                else:
                    left[k] = v
            return left
        parent = local.get('_base_', [])
        inherited = merged(parent[0]) if parent and 'priorocc' in parent[0] else {}
        return merge(inherited, local.get('model', {}))
    for suffix in ('smp-sdp-holefill', 'mmodal'):
        cfg_model = merged('priorocc-4d-r50-' + suffix + '.py')
        assert cfg_model['enable_motion_prior']
        assert cfg_model['dyn_sta_decoder']['dynamic_class_ids'] == [2,3,4,5,6,7,9,10]
    ep10 = merged('priorocc-4d-r50-final-p1-depth.py')
    assert not ep10['enable_motion_prior'] and ep10['motion_prior'] is None
    assert ep10['dyn_sta_decoder']['dynamic_class_ids'] == list(range(11))
    height = merged('priorocc-4d-r50-height.py')
    guard = merged('priorocc-4d-r50-guard.py')
    assert height['type'] == 'PriorOcc4DLite'
    assert guard == dict(height, hole_weight=.05, free_weight=.025)
