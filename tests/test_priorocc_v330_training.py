import numpy as np
import torch

from projects.priorocc31 import adaptation as a


def test_reference_objective_on_identical_draws():
    rng = torch.Generator().manual_seed(91)
    sem = torch.rand(230,17,generator=rng,requires_grad=True)
    occ = torch.rand(230,18,generator=rng,requires_grad=True)
    y = torch.randint(0,18,(230,),generator=rng)
    totals = y.bincount(minlength=18)[None].float()
    x = a.train.sparse.train_loss(sem,occ,y,a.weights(totals))
    z = a.loss(sem,occ,y,torch.ones(len(y)),totals)
    torch.testing.assert_close(x,z)
    torch.testing.assert_close(torch.autograd.grad(sum(x),(sem,occ)),torch.autograd.grad(sum(z),(sem,occ)))


def test_uniform_matches_sequence_and_population_does_not_depend_on_mode():
    rng = np.random.default_rng(228)
    gt = rng.integers(0,18,size=640000,dtype='i4')
    visible = rng.random(len(gt))<.07
    def read(frame):
        return np.roll(gt,frame),visible
    ids,y = a.sequence.training_points(read,87,327)
    totals = None
    for arm in a.MODES:
        idx,label,weights,all_counts = a.draws(read,87,327,arm)
        if arm=='uniform':
            assert torch.equal(idx,ids) and torch.equal(y,label)
            assert (weights==1.).all()
        if totals is None:
            totals = all_counts
        torch.testing.assert_close(totals,all_counts)
        assert len(idx)==len(torch.unique(idx))==4096
        assert int(all_counts.sum().round())==4096
        if arm!='uniform':
            torch.testing.assert_close(label.bincount(weights,18),totals,rtol=.0001,atol=.0001)
