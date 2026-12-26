import torch
import pytest

from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import bench_priorocc_window as window
from tools.eval.run_v95 import stages


def test_teacher_cannot_veto_visible_classes_or_invent_incompatible_labels():
    s = torch.zeros(2,17,1,5)
    q = torch.zeros_like(s)
    s[:,7,:,1:3] = 1.
    s[:,2,:,3] = .5
    s[:,8,:,3] = .5
    q[:,11,:,:2] = 1.
    q[:,2,:,3] = 1.
    q.requires_grad_()
    t = b.pv7.camera_target(s,q,'repair')
    assert not t.requires_grad
    torch.testing.assert_close(t[...,0],q[...,0])
    torch.testing.assert_close(t[...,1:3],s[...,1:3])
    assert (t[:,2,:,3]>.5).all() and (t[:,8,:,3]>0.).all()
    assert not t[...,4].any()
    torch.testing.assert_close(t[...,:4].sum(1),torch.ones_like(s[:,0,:,:4]))
    torch.testing.assert_close(b.pv7.camera_target(s,None,'surface'),s)
    torch.testing.assert_close(b.pv7.camera_target(s,q,'prior'),q)
    with pytest.raises(ValueError):
        b.pv7.camera_target(s,None,'repair')


@pytest.mark.parametrize('name',b.CAMERA_STUDENTS)
def test_internal_prior_drives_occupancy_and_receives_joint_gradient(monkeypatch,name):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(18)
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    x = torch.randn(6,256,3,4)
    xyz = torch.rand(6,88,3,4,3)*3
    torch.manual_seed(25)
    m = b.RealV7BenchModel(name,*init)
    torch.manual_seed(25)
    control = b.RealV7BenchModel('Real_v90_early',*init)
    for key,value in control.state_dict().items():
        torch.testing.assert_close(m.state_dict()[key],value,rtol=0,atol=0)
    assert not m.requires_prior and m.net.early_semantics
    assert sum(p.numel() for p in m.camera_head.parameters()) == 4369
    y,_,aux,_ = m.forward_frame(x,None,xyz,return_aux=True)
    logits = aux['camera_logits']
    assert logits.shape==(6,17,3,4)
    expected = b.pv7.prior_anchor(aux['s_vis_log'],logits.softmax(1),learned=True)
    torch.testing.assert_close(aux['joint'][0],expected)
    y.square().mean().backward()
    g = m.camera_head.weight.grad
    assert torch.isfinite(g).all() and g.abs().sum()>0
    policy = window.semantic_protocol(name)
    assert policy['camera_target']==name.rsplit('_',1)[1]
    assert policy['model_input']=='rgb' and not policy['online_segmentation']


def test_student_deployment_commands_no_prior():
    commands = dict(stages('v100'))
    assert 'work_dirs/v86_rgb.pt' in list(map(str,commands['manifest']))
    for name in b.CAMERA_STUDENTS:
        cmd = commands[name[5:]+'_end']
        assert cmd[cmd.index('--mode')+1]=='rgb'
        assert cmd[cmd.index('--cache')+1]=='work_dirs/v86_rgb.pt'


def test_calibration_scope_excludes_training_only_files():
    from tools.eval import forecast_paths as fp
    pack = {k:torch.arange(3) for k in ('s2e','K','prev2cur','lidar_d')}
    train = dict(pack,segs=torch.ones(4),layout=torch.ones(2))
    for name in b.CAMERA_STUDENTS:
        meta = dict(model=name,calibration=fp.calibration_hash(train,model=name))
        fp.check_inputs(meta,pack)
        with pytest.raises(ValueError):
            fp.check_inputs(meta,dict(pack,K=pack['K']+1))
    with pytest.raises(ValueError):
        fp.check_inputs(dict(model='Real_v98_layout',calibration=fp.calibration_hash(train)),pack)


def test_camera_interventions_cover_all_views_and_preserve_source():
    from tools.eval.audit_prior_ranges import camera_intervention
    from types import SimpleNamespace
    net = SimpleNamespace(variant=b.CAMERA_STUDENTS[1],requires_prior=False)
    q = torch.rand(6,17,2,4).softmax(1)
    ref = q.clone()
    for mode in ('sem_off','global_sem_wrong','view_shift','local_vru_miss'):
        camera_intervention(b,net,mode)
        prior = net.camera_transform(q)
        assert not torch.equal(q,prior)
        if mode=='view_shift':
            torch.testing.assert_close(prior[0],q[-1])
        if mode=='sem_off':
            assert not prior.any()
        torch.testing.assert_close(q,ref)
    camera_intervention(b,net,'clean')
    assert net.camera_transform is None


def test_visible_recovery_counts_only_on_paired_cells():
    from tools.eval.audit_camera_transfer import scores,row
    s = torch.zeros(1,17,1,4)
    s[:,7,:,:2] = 1.
    s[:,4,:,2:] = 1.
    teacher = torch.zeros_like(s)
    teacher[:,7,:,:3] = 1.
    p = s.clone()
    p[:,7,:,0] = 0.
    p[:,11,:,0] = 1.
    stats = row(scores(p,s,teacher,teacher.sum(1)>0))
    assert stats['cells']==3 and stats['teacher_unsupported']==1
    assert stats['recover_pct']==100. and stats['lost_pct']==50.
    assert stats['car_recall_pct']==100. and stats['ped_recall_pct']==50.


def test_live_drift_ignores_invalid_labels_and_reports_binary_flips():
    import numpy as np
    from tools.eval.audit_live_prior import differences
    pred = np.array([0,7,3,10,17])
    old = np.array([1,17,3,7,4])
    gt = np.array([0,7,3,255,17])
    cm,stats = differences(pred,old,gt,np.array([1,1,1,1,0]))
    assert cm.trace()==cm.sum()==3
    assert stats.tolist()==[5,4,3,2,1]
