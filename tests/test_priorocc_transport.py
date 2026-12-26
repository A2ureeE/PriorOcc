import numpy as np
import torch

from tools.eval import forecast_priorocc_mini as fc
from tools.eval import forecast_semantic_transport as tr
from tools.eval.audit_semantic_roles import neutralize, conditional


def test_semantics_neutralized_without_changing_any_mass_or_physical_input():
    x = torch.rand(1,71,10,10)
    y = neutralize(x)
    assert neutralize(None) is None
    assert torch.equal(y[:,:20], x[:,:20])
    a, b = [s[:,20:].reshape(1,3,17,10,10) for s in (x,y)]
    torch.testing.assert_close(a.sum(2), b.sum(2))
    assert b.std(2).max() < 1e-6
    cm = np.zeros((18,18),dtype=int)
    cm[7,7], cm[7,4] = 3, 1
    assert conditional(cm)['acc'] == 75.
    assert conditional(cm)['fg_ped'] == 75.


def test_transport_samples_aligned_older_frames_and_never_wraps():
    poses = np.repeat(np.eye(4)[None],2,axis=0)
    poses[:,0,3] = -.8
    x = torch.arange(12*12*2).reshape(12,12,2)
    ps = tuple((x+1+q*300).float()[...,None] for q in range(3))
    idx = tr.index_map(poses, 1, 12, 12, 'cpu')
    features = tr.gather(ps, idx)
    assert features.shape == (288,4,1)
    for a in range(3):
        expected = fc.warp(ps[2-a].numpy(),np.linalg.matrix_power(fc.planar(poses[1]),1+a),fill=0)
        np.testing.assert_array_equal(features[:,a].numpy(),expected.reshape(-1,1))
    assert torch.equal(features[:,3],ps[2].reshape(-1,1))
    chosen = torch.tensor([2,59,256])
    torch.testing.assert_close(tr.gather(ps,idx,chosen),features[chosen])


def test_routing_identity_on_agreement_and_out_of_view_fallback():
    p = torch.rand(4,18).softmax(-1)
    x = p[:,None,:].repeat(1,4,1)
    x[0,:3] = 0
    x[1,1:3] = 0
    for method in ['static', 'blind', 'semantic']:
        model = tr.Transport(method)
        with torch.no_grad():
            model.routes.normal_()
        torch.testing.assert_close(model(x,3),p)
        x2 = torch.rand(16,4,18).softmax(-1)
        loss = tr.objective(model(x2,1), torch.arange(16))
        loss.backward()
        assert model.routes.grad.abs().sum() > 0 and torch.isfinite(model.routes.grad).all()
        if method == 'static':
            torch.testing.assert_close(model(x2,1),model(x2[:,[0,2,1,3]],1))
        if method == 'blind':
            torch.testing.assert_close(model(x2,1),model(x2.flip(-1),1).flip(-1))


def test_uncertainty_distinguishes_temporal_disagreement_from_shared_ambiguity():
    from tools.eval.forecast_semantic_risk import moments, Risk
    x = torch.zeros(3, 4, 18)
    x[0, :, :2] = .5
    x[1, :2, 0] = 1.
    x[1, 2:, 1] = 1.
    x[2, 3, :2] = .5
    p, disagreement = moments(x, torch.ones(4))
    torch.testing.assert_close(p, x[0, :3])
    assert disagreement[0].sum() == disagreement[2].sum() == 0.
    torch.testing.assert_close(disagreement[1,:2], torch.ones(2))
    assert torch.isfinite(disagreement).all()
    net = Risk(True)
    torch.testing.assert_close(net(p,disagreement), p)
    net(p,disagreement)[:,0].sum().backward()
    assert net.bias.grad.abs().sum() > 0 and net.conflict.grad.abs().sum() > 0


def test_scene_start_and_joint_3d_4d_coverage():
    # A one-frame scene start has no support from either history slot.
    p = torch.rand(3,18).softmax(-1)
    features = torch.stack((p,p*0,p*0,p),1)
    head = tr.Transport('semantic')
    with torch.no_grad():
        head.routes.normal_()
    torch.testing.assert_close(head(features,0),p)
    # Seven frames yield seven 3D labels and exactly one 4D evaluation anchor.
    assert fc.valid_anchors(['s']*7,np.arange(7)*.5)==[2]


def test_paired_reporting_rejects_missing_seed_and_wrong_split(tmp_path):
    import json
    import pytest
    from tools.eval.report_priorocc_joint import score_folder
    (tmp_path/'metrics.csv').write_text(
        'model,seed,method,seconds,scene,checkpoint_sha256\nm,0,copy,0,all,abc\n')
    info = dict(fold=4,train_scenes=[],seed=0,model='m',train_anchors=206,sha256='abc')
    meta = tmp_path/'m_0.json'
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError,match='Training split'):
        list(score_folder(tmp_path,{}))
    info.update(fold=5,train_scenes=sorted(set(tr.bench.MINI_SIZES)-set(tr.bench.FULL_VAL_MINI)))
    meta.write_text(json.dumps(info))
    with pytest.raises(FileNotFoundError,match='m_1'):
        list(score_folder(tmp_path,{}))
