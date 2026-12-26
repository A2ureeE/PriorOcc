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
