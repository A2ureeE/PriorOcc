import torch
import pytest
from tools.eval import fit_v303 as f


def window(j):
    maps = torch.arange(40000,dtype=torch.int).expand(5,3,40000).clone()
    maps[:,0,:2] = -1
    maps[:,1,2:4] = -1
    samples = {s:(torch.randint(0,100,(5,13)),torch.zeros(5,13,dtype=torch.long)) for s in f.t.SEEDS}
    return f.bank.Frame(j,False,maps,samples)


def test_source_gather_yields_both_paths_with_neutral_outside():
    torch.manual_seed(1)
    step = window(3)
    ids = torch.stack([row[0] for row in step.samples.values()])
    pos = f.origins(ids,step.maps)
    now,prev = torch.randn(2,112,20)
    for s in f.t.SEEDS:
        expected = f.x.tr.gather(now,prev,step.maps,ids[s],1)
        active = pos[s]>=0
        actual = torch.stack([value[loc.clamp_min(0)] for value,loc in
                              zip([now,prev,now,prev],pos[s].unbind(-1))],2)
        torch.testing.assert_close(actual*active[...,None],expected)
    with pytest.raises(ValueError):
        f.origins(ids[:,:4],step.maps)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Device unique-site cache')
def test_repeated_sites_are_reused_without_crossing_observations():
    torch.manual_seed(2)
    steps = [window(2),window(3),window(7)]
    draws,unique,n = f.batches(steps)
    assert set(unique)=={1,2,3,6,7}
    table = {k:torch.randn(112,17) for k in unique}
    compressed = torch.cat([torch.zeros(1,17)]+[table[j][q] for j,q in unique.items()])
    assert len(compressed)==n
    for step in steps:
        i = step.index
        ids,_,where = draws[i]
        for s in f.t.SEEDS:
            expected = f.x.tr.gather(table[i],table[i-1],step.maps,ids[s],1)
            torch.testing.assert_close(f.restore(compressed,where[s])[...,:17],expected)
