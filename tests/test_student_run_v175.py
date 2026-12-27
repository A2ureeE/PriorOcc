from types import SimpleNamespace
from pathlib import Path
import json
import random

import numpy as np
import pytest
import torch
from tools.eval import student_run_v175 as run


@pytest.mark.parametrize('seed',[0,1])
def test_mini_start_matches_frozen_reflect_routes_and_rejects_refits(seed):
    file = Path('experiment_reports/v150/reflect')/f'Real_v96_both_{seed}.json'
    row = json.loads(file.read_text())
    origins = {k:row[k+'_origin'] for k in ('spatial','backbone','route')}
    run.check_mini_start(seed,origins)
    for key in origins:
        with pytest.raises(ValueError,match='Mismatched v150'):
            run.check_mini_start(seed,{**origins,key:'changed'})
    with pytest.raises(ValueError):
        run.check_mini_start(1-seed,origins)


def test_auxiliary_camera_recipes_and_strict_inference():
    class Core(torch.nn.Module):
        projector = None
        def configure(self,mode,seed):
            self.options = mode,seed
    for mode in ('joint_z','coarse_z','product_z','projected_pair','uncentered_pair',
                 'cuts_joint','cuts_independent','cuts_marginal','direct','reflect'):
        assert mode in run.recipe(mode).ARMS
        core = run.configure_inference(Core(),mode,1)
        assert not core.training and core.options==(mode,1)
    core.projector = object()
    with pytest.raises(ValueError,match='training dataset'):
        run.configure_inference(core,'reflect')


def model_and_opt():
    net = torch.nn.Linear(5,2)
    net.visits = {}
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6)
    return net,opt,scheduler


def update(net,opt,scheduler,visits):
    opt.zero_grad(set_to_none=True)
    x = torch.randn(2,5)*np.random.random()+random.random()
    net(x).square().mean().backward()
    for token in visits:
        net.visits[token] = net.visits.get(token,0)+1
    opt.step()
    scheduler.step()


def first(tmp_path):
    sig = dict(batch=4,seed=0,epochs=2)
    class Tiny:
        tokens = tuple(str(x) for x in range(10))

        def __len__(self):
            return len(self.tokens)
    ds = Tiny()
    net,opt,sch = model_and_opt()
    order = [[ds.tokens[i] for i in b] for b in run.batches(10,0,0,4)]
    update(net,opt,sch,order[0])
    state = dict(step=1,curves=[],stats={'loss':5.},samples=4)
    run.checkpoint(tmp_path,sig,state,net,opt,sch)
    return sig,ds,(net,opt,sch),order,state


def test_rng_schedule_augmentation_and_rotating_slots(tmp_path):
    sig,ds,trainer,order,state = first(tmp_path)
    update(*trainer,order[1])
    restarted = model_and_opt()
    assert run.resume(tmp_path,sig,*restarted,ds)==state
    update(*restarted,order[1])
    assert restarted[0].visits==trainer[0].visits
    for a,b in zip(trainer[0].parameters(),restarted[0].parameters()):
        assert torch.equal(a,b)
    assert restarted[2].last_epoch==trainer[2].last_epoch==2
    other = dict(state,step=2,samples=8)
    run.checkpoint(tmp_path,sig,other,*restarted)
    assert json.loads((tmp_path/'current.json').read_text())['file']=='slot1.pt'
    assert run.resume(tmp_path,sig,*model_and_opt(),ds)==other
    update(*restarted,order[2])
    end = dict(state,curves=[dict(epoch=1)],step=3,samples=0)
    run.checkpoint(tmp_path,sig,end,*restarted)
    assert run.resume(tmp_path,sig,*model_and_opt(),ds)==end
    assert sorted(p.name for p in tmp_path.glob('*.pt'))==['slot0.pt','slot1.pt']


def test_bad_signature_repeated_update_and_tamper(tmp_path):
    sig,ds,trainer,order,state = first(tmp_path)
    with pytest.raises(ValueError,match='signature'):
        run.resume(tmp_path,dict(sig,seed=1),*model_and_opt(),ds)
    with pytest.raises(ValueError,match='non-increasing'):
        run.checkpoint(tmp_path,sig,state,*trainer)
    (tmp_path/'slot0.pt').write_bytes(b'x')
    with pytest.raises(ValueError,match='damaged'):
        run.resume(tmp_path,sig,*model_and_opt(),ds)


def test_same_length_but_wrong_camera_visits(tmp_path):
    sig,ds,trainer,order,state = first(tmp_path)
    update(*trainer,order[1])
    trainer[0].visits[order[2][0]] = 1
    run.checkpoint(tmp_path,sig,dict(state,step=2,samples=8),*trainer)
    with pytest.raises(ValueError,match='visits'):
        run.resume(tmp_path,sig,*model_and_opt(),ds)


def test_schedule_matches_without_global_index_assumptions():
    ids = [3,5,8,9,12,15,22,35,36,37]
    for seed in [0,1]:
        for epoch in range(6):
            new = run.batches(len(ids),seed,epoch,4)
            assert [[ids[i] for i in x] for x in new]==run.train.batches(ids,seed,epoch)
            assert list(map(len,new))==[4,4,2]
    with pytest.raises(ValueError):
        run.recipe('unknown')


def test_prefetch_adapts_to_small_shared_memory_without_changing_batches():
    assert run.worker_count(2,4,True,64*1024**2)==0
    assert run.worker_count(2,4,True,512*1024**2)==2
    assert run.worker_count(2,4,False,None)==2
    assert run.worker_count(0,4,True,0)==0
    with pytest.raises(ValueError):
        run.worker_count(-1,4,True,2**30)
