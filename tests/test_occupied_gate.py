import copy
import math
import pytest
import torch

from tools.eval import fit_occupied_gate as gate


def test_peak_winner_counts_wrong_occupied_labels_in_false_positives():
    classes = torch.tensor([0,1,1,0,17])
    # The semantic winner at rows 2 and 3 is incorrect. It can only
    # increase the predicted class's union. Keep geometry peak unrelated.
    p = torch.tensor([.75,.8,.5,.25,.2],dtype=torch.double)
    g = torch.zeros(5,18,dtype=torch.double)
    g[:,4] = p
    g[:,17] = 1-p
    g.requires_grad_()
    s = torch.eye(18)[[0,1,0,1,0]].requires_grad_()
    got = gate.eligible(g,s,classes)
    oracle = -sum(math.log(v) for v in [.75,.8,.5,.25,.8])/5
    oracle -= .5*(math.log(.75/2.7)+math.log(.8/2.25))
    assert got.item()==pytest.approx(oracle,abs=1e-12)
    got.backward()
    assert s.grad is None
    assert g.grad[0,4]<0 and g.grad[-1,4]>0


def test_unavailable_and_absent_cases_are_finite():
    x = torch.zeros(6,18,requires_grad=True)
    y = torch.full((6,),17)
    loss = gate.eligible(x,x,y)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        gate.eligible(x,x[:-1],y)


def test_frozen_gate_keeps_exact_semantic_record_and_crossed_geometry():
    rng = torch.Generator().manual_seed(13)
    samples = [(torch.rand(41,6,18,generator=rng),torch.randint(18,(41,),generator=rng)) for _ in range(5)]
    flux = gate.fp.PathHead('flux')
    with torch.no_grad():
        flux.direction.normal_(generator=rng)
    record = flux.record()
    original = copy.deepcopy(record)
    out,report = gate.fit(samples,3,2,record)
    assert len(report)==2 and tuple(out)==gate.MODES
    assert out['cc']['occupancy']==out['ci']['occupancy']
    assert out['cc']['semantic']!=original
    for mode in ('ci','frozen','winner'):
        assert out[mode]['semantic']==original
        assembled = gate.fp.PathHead.restore('fixed_flux',out[mode])
        assert assembled.mode=='flux' and assembled.occupancy.mode=='dual'
        assert assembled.record()==original
    assert out['frozen']['occupancy']!=out['winner']['occupancy']
