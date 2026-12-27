import numpy as np
import pytest
import torch

from tools.eval import camera_v220 as camera
from tools.eval import evaluate_v220 as run
from tools.eval import report_v220 as report


def heads():
    outputs = []
    for delta in (1.,-1.):
        h = camera.fp.PathHead('flux')
        h.occupancy = camera.fp.PathHead('dual')
        h.occupancy.routes.data[:,0] += delta
        h.occupancy.routes.data[:,1] += .5
        h.direction.data[:] = delta
        h.agreement.data[:] = -.25
        outputs.append(h.eval())
    return outputs


def patch(x,cells,new_class):
    ids = torch.full((x.shape[0]*x.shape[1]+1,),-1,dtype=torch.long)
    ids[cells] = torch.arange(len(cells))
    values = torch.zeros(len(cells),16,18)
    values[...,new_class] = 1.
    return run.api.Patch(ids,values,{})


@torch.no_grad()
def test_fast_gather_zero_padding_and_changed_history_equal_explicit_query():
    state = torch.Generator().manual_seed(220)
    now,old = [torch.rand(2,3,16,18,generator=state).softmax(-1).half() for _ in range(2)]
    table = torch.tensor([[-1,0,0],[0,1,1],[1,2,2],[2,3,3],[3,4,4],[4,-1,5]])
    selected = torch.arange(96)
    pair = camera.tp.normalized(now),camera.tp.normalized(old)
    a,b = patch(now,[0,1],4),patch(old,[2,3],17)
    models = heads()
    labels,trace = run.classify(models,*pair,table,1,selected,
                                 {'geometry':(a,b),'current_world':(a,None)})
    for seed,h in enumerate(models):
        for arm in ('still','no_history','geometry','motion_only','current_world'):
            past = torch.zeros_like(old) if arm in ('no_history','motion_only') else old
            direct = camera.fp.query((past,now),table,selected)
            if arm in ('geometry','motion_only','current_world'):
                direct[16:48,0] = a.values.reshape(-1,18).half()
            if arm=='geometry':
                direct[32:64,1] = b.values.reshape(-1,18).half()
            assert np.array_equal(h.decide(direct,1).numpy(),labels[arm][seed])
    assert np.array_equal(trace.reshape(6,16),np.repeat([[0],[1],[3],[2],[0],[0]],16,1))
    first,_ = run.classify(models,pair[0],None,table,1,selected,{})
    assert np.array_equal(first['still'],labels['no_history'])
    assert np.array_equal(first['geometry'],first['motion_only'])


def test_observed_pose_only_replaces_world_projection_and_constant_velocity_is_fixed():
    step = np.eye(4)
    step[0,3] = -.4
    odom = camera.ref.ego_motion.extrapolate([step,step],[.5,.5],'acceleration')
    poses = {0:np.eye(4),1:np.linalg.inv(step),2:np.linalg.inv(step@step)}
    for k in (1,2):
        expected = camera.fp.indices(odom,k,200,200,'cpu')
        actual,d,y = run.observed_table(odom,k,poses,0)
        assert torch.equal(expected,actual)
        assert abs(d)<1e-7 and abs(y)<1.e-7
    poses[2][0,3] += .4
    actual,d,y = run.observed_table(odom,2,poses,0)
    assert np.isclose(d,.4) and abs(y)<1.e-7
    assert torch.equal(expected[:,2],actual[:,2])
    assert actual[0,0]==expected[0,0]+200 and actual[0,1]==expected[0,1]+200


def test_credit_debit_support_disjoint_even_for_opposing_world_paths():
    truth = np.array([4,4,4,4,4,4,4,17])
    mask = {name:np.zeros(len(truth),bool) for name in run.PROBE}
    mask['entered'] = truth==4
    base = np.array([17,17,17,17,4,4,4,17])
    moved = np.array([17,4,17,4,4,17,4,4])
    trace = np.array([0,1,2,3,1,2,3,1])
    label,x = next(run.reach(truth,base,moved,trace,mask))
    assert label=='entered'
    # Sites 2 and 5 are both missed under debit, only site 5 became a miss.
    assert tuple(x)==(7,3,4,2,2,2,1,1,0,2,0,2,1,0,2,0,2)


def test_all_fifteen_layer_tables_compare_to_one_baseline():
    rng = np.random.default_rng(220)
    labels = rng.integers(0,18,(len(run.ARMS),109))
    truth = rng.integers(0,18,109)
    mask = dict(left=np.arange(109)<40,right=np.arange(109)>=40)
    result = run.layers(truth,labels,mask)
    for q,keep in mask.items():
        data = dict(zip(run.ARMS,result[q]))
        report.check_layer(data)
        for i,name in enumerate(run.ARMS):
            row = data[name]
            assert row[1]==((truth==labels[i])&keep).sum()
            assert row[2]==((truth==labels[i])&(truth!=labels[0])&keep).sum()
            assert row[3]==((truth!=labels[i])&(truth==labels[0])&keep).sum()
            assert row[-1]==((labels[i]!=labels[0])&keep).sum()


def test_contrasts_compare_the_same_source_and_reject_nonmatched_counts():
    source = {(.5,'all',name):((138,900),np.array([i])) for i,name in enumerate(run.ARMS)}
    rows = report.differences(source)
    assert rows[.5,'all','image'][1][0]==-run.ARMS.index('no_history')
    assert rows[.5,'all','movement_given_pose'][1][0]==1
    source[.5,'all','pose_geometry'] = (137,900),np.array([12])
    with pytest.raises(ValueError,match='Difference without pair'):
        report.differences(source)
