"""Exercise the no-history branch, including the silently different cold-frame rule."""
import torch
from projects.priorocc31.model import Time
from tools.eval import credit_v297 as legacy, overlap_v316 as training
from tools.eval.forecast_paths import PathHead


def test_current_camera_only_excludes_change_relative_to_missing_past():
    module = Time()
    with torch.no_grad():
        module.agreement[:,1,2] = 4.
        module.direction[:,1,2] = 2.
    votes = torch.zeros(5,4,18)
    votes[:,[0,2],4] = .6
    votes[:,[0,2],7] = .4
    times = torch.arange(5)
    sem,joint = module(votes,times)
    expected = legacy.decide(sem,joint)
    assert expected.tolist()==[4]*5
    stale = legacy.decide(*legacy.scores(votes,times,module.tables()))
    assert stale.tolist()==[7]*5
    # For real paired observations the old diagnostic remains a valid check.
    votes[:,[1,3],7] = .8
    votes[:,[1,3],4] = .2
    a,b = module(votes,times)
    other,old = legacy.scores(votes,times,module.tables())
    torch.testing.assert_close(a,other)
    torch.testing.assert_close(b,old)


def test_trainable_overlap_has_same_missing_path_rule():
    torch.manual_seed(352)
    head = PathHead('flux')
    head.occupancy = PathHead('dual')
    base = Time()
    with torch.no_grad():
        for name,p in head.named_parameters():
            p.uniform_(-1.,1.)
            dict(base.named_parameters())[name].copy_(p)
    x = torch.rand(2,5,16,4,18)
    x[:,:,:,[1,3]] = 0.
    k = torch.arange(5)[None,:,None].expand(2,5,16).reshape(-1)
    a,b = base(x.reshape(-1,4,18),k)
    result = training.decisions(head,x)
    assert torch.isfinite(result).all()
    pred = legacy.decide(a,b)
    measured = legacy.decide(result[:,:,0,:,:17],result[:,:,1])
    assert torch.equal(measured.reshape(-1),pred)
