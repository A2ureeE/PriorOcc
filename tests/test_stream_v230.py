import numpy as np
import pytest
import torch
from tools.eval import bench_stream_v230 as bench
from tools.eval import stream_v230 as stream


def test_camera_time_is_strictly_past():
    k = torch.eye(3).expand(1,6,3,3)
    p = torch.eye(4).expand(1,6,4,4)
    delta = np.tile(np.eye(4),(2,1,1))
    delta[1,0,3] = 2.
    for gap in ((0.,0.),(0.,.51),(.51,.49)):
        motion,cold = stream.geometry((k,p,delta,np.array(gap)))
        assert cold==(gap[1]==0)
        np.testing.assert_array_equal(stream.t.ego_motion.unpack(motion)[0],delta[1])
    with pytest.raises(ValueError):
        stream.geometry((k,p,delta,np.array([.5,0.])))
    with pytest.raises(ValueError):
        stream.geometry((k,p,delta[:1],np.array([.5,.5])))


def test_steady_timing_excludes_initial_frame():
    r = [dict(name='a',cold=(k==0),ms=v,increment_mib=i)
         for k,(v,i) in enumerate([(200.,40.),(20.,10.),(40.,12.)])]
    row = bench.statistics(r)[0]
    assert row['all']['observations']==3 and row['steady']['observations']==2
    assert row['steady']['per_second']==1000/30 and row['steady']['median']==30
    assert row['steady']['extra_peak_mib']==12 and row['all']['extra_peak_mib']==40
