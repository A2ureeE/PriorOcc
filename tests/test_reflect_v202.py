import numpy as np
import torch

from tools.eval import reflect_v202 as rgb
from tools.eval import report_reflect_v202 as report


def test_policy_selects_exactly_two_world_paths_only_at_half_second():
    q = torch.zeros(200,200,16,18)
    q[...,17] = 1.
    q[40,70,3,4] = 1.
    q[40,70,3,17] = 0.
    col = torch.tensor([[40,70]])
    view = rgb.flow.View(col,torch.tensor([0]),torch.tensor([[0.,.8]]),1,0.)
    head = rgb.outer.m.fp.PathHead('flux')
    head.occupancy = rgb.outer.m.fp.PathHead('dual')
    table = torch.arange(40000)[:,None].expand(-1,3).clone()
    table[0,:2] = -1
    pair = (q.half(),q.half())
    chosen = np.array([0,8070,8071,8072])*16+3
    with torch.no_grad():
        for k in (1,2):
            short = rgb.flow.patch(q,rgb.flow.plan(q,view,k,False),'forward')
            patches,cost = rgb.build(q,q,(view,view._replace(age=.5)),k,short)
            assert (patches['chosen'][1] is None)==(k==2)
            actual = rgb.readout(head,pair,table,chosen,k,patches)
            expected = rgb.prior.predict(head,pair,table,torch.from_numpy(chosen),k,{'forward':short})
            assert np.array_equal(actual['still'],expected['still'])
            assert np.array_equal(actual['short'],expected['forward'])
            assert np.array_equal(actual['chosen'],actual['joint' if k==1 else 'whole'])
            assert tuple(actual)==rgb.ARMS


def test_paired_metric_drops_ambiguous_windows_and_keeps_parking_separate():
    rows = []
    for i in range(3):
        r = dict(scene=rgb.stats.SCENES[0],anchor=i,step=1,cls=4,status='moving',
                 track='car'+str(i),target=2,entered=2,vacated=2,static=0)
        if i==1:
            r['alias'] = True
        elif i==2:
            r.update(status='parked',static=1,entered=0,vacated=0)
        for arm in rgb.ARMS:
            for region in rgb.stats.REGIONS:
                name = region+'_'+arm
                r[name+'_hit'] = int(i==0)
                r[name+'_occupied'] = int(i==0)
        rows.append(r)
    result = report.regions(rows)
    n,v = result[.5,4,'all','track','chosen','joint']
    assert n[1:3]==(1,1) and v[0]==25.
    assert result[.5,4,'all','track','chosen','static'][1][0]==0.
