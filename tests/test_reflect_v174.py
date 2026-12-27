import numpy as np
import torch

from tools.eval import full_v174 as full
from tools.eval import reflect_v174 as replay
from tools.eval import shape_v174 as shape


def frame(x):
    data = dict(xy=np.array([[x,100]]),label=np.array([[4]+[17]*15]),
                scores=np.ones((1,16,2)),camera=np.ones((1,4)))
    p = np.zeros((200,200),np.float16)
    p[x,100] = 1.
    return shape.components(data,4),p


def test_two_frame_speed_equals_frozen_short_branch():
    now,p = frame(100)
    old,q = frame(99)
    short = replay.velocity(now,old,p,q,np.eye(3),.5)
    ref = full.measure_changing(now,old,p.astype('f'),q.astype('f'),q.astype('f'),
                                [(1,np.eye(3),.5),(0,np.eye(3),1.)])[0][0]
    assert np.array_equal(short,ref[now.group])
    assert np.allclose(short,[[.8,0.]])
    assert not replay.velocity(now,old,p,p,np.eye(3),.5).any()


def test_sparse_counterfactual_matches_reference_when_no_car_moves():
    torch.manual_seed(144)
    raw = tuple(torch.randn(5,8,3,18).softmax(-1).half() for _ in range(2))
    now = full.m.tp.normalized(raw[1])
    xy = np.array([[2,1],[3,1]])
    patches = full.stage(now,torch.as_tensor(xy),np.zeros((2,2)),1)[0]
    head = full.m.fp.PathHead('flux').eval()
    head.occupancy = full.m.fp.PathHead('dual').eval()
    table = torch.randint(-1,40,(40,3),dtype=torch.int32)
    v = torch.arange(120)
    with torch.inference_mode():
        original = head.decide(full.m.fp.query(raw,table,v),1).numpy()
        predicted = replay.predict(head,raw,table,v,1,patches)
        for name in replay.METHODS:
            assert np.array_equal(predicted[name],original)


def test_forced_motion_affects_source_and_destination_only():
    now = torch.zeros((6,4,2,18))
    now[...,17] = 1.
    now[2,1,0,17],now[2,1,0,4] = .1,.9
    raw = (torch.zeros_like(now).half(),now.half())
    source = torch.tensor([[2,1]])
    patches = full.stage(full.m.tp.normalized(raw[1]),source,np.array([[.8,0.]]),1)[0]
    table = torch.arange(24,dtype=torch.int32)[:,None].expand(-1,3)
    head = full.m.fp.PathHead('flux').eval()
    head.occupancy = full.m.fp.PathHead('dual').eval()
    with torch.inference_mode():
        for h in (head,head.occupancy):
            h.routes[1] = torch.tensor([30.,0.,0.,0.])
        p = replay.predict(head,raw,table,torch.arange(48),1,patches)
    assert np.flatnonzero(p['still']==4).tolist()==[(2*4+1)*2]
    assert np.flatnonzero(p['forward']==4).tolist()==[(3*4+1)*2]
    assert np.flatnonzero(p['reverse']==4).tolist()==[(1*4+1)*2]


def test_short_intervention_never_claims_long_horizon_improvement():
    from tools.eval import report_reflect_v174 as report
    assert [report.route('short',k) for k in range(5)]==['still','forward','forward','still','still']
    assert [report.route('forward',k) for k in range(5)]==['still','forward','forward','forward','forward']
    x = np.array([0.,2.,4.,6.,8.])
    # Short applies only to the first half of the four future horizons.
    records = {('all',k*.5,m):((1,1),np.array([x[k] if m=='forward' else 0.]))
               for k in range(5) for m in report.METHODS}
    by = report.horizons(records)
    assert by['all','future','short'][1][0]==1.5
    assert by['all','future','forward'][1][0]==5.
    assert by['all','future','short'][0]==(4,4)


def test_motion_regions_remain_conditional_on_both_sides():
    from tools.eval import report_reflect_v174 as report
    record = dict(entered=10,vacated=2,target=12)
    record.update(entered_forward_hit=7,vacated_forward_occupied=1,
                  entered_forward_occupied=9,vacated_forward_hit=0)
    assert np.allclose(report.regions(record,'forward',True),[.7,.9,.5,0.,.35])
