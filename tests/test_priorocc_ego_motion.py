import numpy as np
import pytest
import torch

from tools.eval import ego_motion as ego, forecast_paths as fp


def se3(arc):
    pose = ego.integrate(np.array(arc))
    m = np.eye(4)
    m[:2,:2], m[:2,3] = pose[:2,:2], pose[:2,2]
    return m


def test_turn_and_nonuniform_time_use_only_measured_past_intervals():
    speed = np.array([-8., .05, .13])
    gaps = [.4,.6]
    deltas = [se3(speed*t) for t in gaps]
    expected = [ego.integrate(speed*.5*k) for k in range(5)]
    for m in ('rate','turn','acceleration','chord'):
        np.testing.assert_allclose(ego.predict(deltas, gaps, m), expected, atol=1e-10)
    with pytest.raises(ValueError):
        ego.predict(deltas, [.5,0.], 'rate')
    assert ego.extrapolate(deltas[:1], gaps[:1], 'acceleration') is deltas[0]


def test_compensate_acceleration_without_rewriting_actual_previous_pose():
    # Previous shifts -0.4m and -0.8m predict -1.2m, then -1.6m.
    deltas = [se3([x,0.,0.]) for x in [-.4,-.8]]
    path = ego.extrapolate(deltas,[.5,.5],'acceleration')
    np.testing.assert_allclose(path.forecast[:,0,2], [0.,-1.2,-2.8,-4.8,-7.2])
    now = fp.indices(path,0,20,1,'cpu')
    assert now[0].tolist() == [0,2,2]
    assert fp.indices(path,1,20,1,'cpu')[0].tolist() == [3,5,2]
    assert fp.indices(path,2,20,1,'cpu')[0].tolist() == [7,9,2]


def test_cache_fingerprint_rejects_camera_changes():
    pack = {k:torch.arange(12).reshape(3,4) for k in ('s2e','K','prev2cur','lidar_d','segs')}
    meta = dict(calibration=fp.calibration_hash(pack))
    fp.check_inputs(meta,pack)
    pack['s2e'][0,0] += 1
    with pytest.raises(ValueError, match='Calibration'):
        fp.check_inputs(meta,pack)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA path kernel')
def test_fused_acceleration_uses_same_origins_as_training():
    pytest.importorskip('triton')
    from tools.eval import path_kernel
    rng = torch.Generator(device='cuda').manual_seed(108)
    obs = tuple(torch.randn(29,31,3,18,device='cuda',generator=rng).softmax(-1).half()
                for _ in range(2))
    deltas = [se3([-.4,.2,.02]),se3([-.8,.3,.08])]
    path = ego.extrapolate(deltas,[.48,.51],'acceleration')
    head = fp.PathHead('flux').cuda()
    with torch.no_grad():
        for param in head.parameters():
            param.normal_(generator=rng)
        actual = path_kernel.predict(obs,path,path_kernel.prepare(head))
        for k in range(5):
            x = fp.query(obs,fp.indices(path,k,29,31,'cuda'))
            p = head(x,k)
            chosen = p.gather(1,actual[k].long().reshape(-1,1)).flatten()
            assert (p.amax(1)-chosen).max() < 1e-6
