import pytest
import torch

from tools import fit_priorocc35 as run


def test_file_size_and_indexed_readback(tmp_path):
    x,y = run.mapped(tmp_path,3)
    assert sum(p.stat().st_size for p in tmp_path.iterdir())==run.bank_bytes(3)
    x[1].fill_(3.5)
    y[1].fill_(15)
    take = torch.tensor([2,1])
    assert x.index_select(0,take)[1].eq(3.5).all()
    assert y.index_select(0,take)[1].eq(15).all()
    with pytest.raises(ValueError):
        run.mapped(tmp_path,3)
    with pytest.raises(ValueError):
        run.bank_bytes(0)


def test_training_scenes_cannot_leak():
    run.check_partition(['a','b','c'],['d'],{'b','a'})
    for a,b,c in [(['a'],['a'],{'a'}),(['a'],['b'],{'b'}),(['a'],['b'],{'a','c'})]:
        with pytest.raises(ValueError):
            run.check_partition(a,b,c)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Compare the two fitting loops on a GPU')
def test_batched_optimizer_matches_all_gpu(tmp_path):
    x,y = run.mapped(tmp_path,7)
    rng = torch.Generator().manual_seed(35)
    x.uniform_(.02,1.,generator=rng)
    y.random_(0,18,generator=rng)
    torch.manual_seed(327)
    baseline = run.fit.fit_arm('batch_refit',dict(refit=x,labels=y),0,False)
    torch.manual_seed(327)
    got = run.optimize(x,y,0)
    for k,w in baseline['weights'].items():
        torch.testing.assert_close(torch.tensor(got['weights'][k]),torch.tensor(w),atol=2.e-5,rtol=1.e-4)
