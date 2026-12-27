import zlib
import numpy as np
import pytest
pytest.importorskip('triton')
from tools.eval import stream_v188 as opt, paired_stream_v188 as bench


def test_cold_warm_and_reset_keep_descriptors_with_observations(monkeypatch):
    model = opt.CertifiedStream.__new__(opt.CertifiedStream)
    model._params = object()
    model.paths = model._config = object()
    model.reset()
    called = []
    def dense(pair,motion,params,first):
        assert first and pair[0] is pair[1] and params is model.paths
        called.append('cold')
        return 0
    def short(pair,motion,params,features,joint):
        assert joint and params is model._params
        assert all(descr[0] is p for p,descr in zip(pair,features))
        called.append('hot')
        return 1
    monkeypatch.setattr(opt.fast.full,'predict',dense)
    monkeypatch.setattr(opt.fast,'predict',short)
    monkeypatch.setattr(opt.fast,'describe',lambda v,c,j:(v,))
    a,b,c = object(),object(),object()
    assert model._read_paths((a,a),None,True)==0
    with pytest.raises(ValueError):
        model._read_paths((b,b),None,False)
    assert model._read_paths((a,b),None,False)==1
    assert model._read_paths((b,c),None,False)==1
    model.reset()
    assert model._cache is None
    with pytest.raises(ValueError):
        model._read_paths((c,a),None,False)
    assert model._read_paths((b,b),None,True)==0
    model.paths = object()
    with pytest.raises(ValueError):
        model._read_paths((b,a),None,False)
    assert called==['cold','hot','hot','cold']


def test_paired_aggregation_does_not_mix_cold_times_or_ignore_label_errors():
    rows = [dict(hot=i>=16,dense_ms=2 if i>=16 else 80,joint_ms=1 if i>=16 else 90,
                 dense_extra=3,joint_extra=4,changed_e2e=int(i<16),changed_readout=0)
            for i in range(324)]
    s = bench.summary(rows)
    assert s['hot']==s['faster']==308 and s['mean_saved_ms']==1.
    assert s['changed_end_to_end']==16 and s['changed_hot_end_to_end']==0
    rows[1]['changed_readout'] = 1
    with pytest.raises(ValueError):
        bench.summary(rows)


def test_scoring_buffer_roundtrip():
    x = (np.arange(3200000,dtype=np.int32)%18).astype(np.uint8)
    j,k,y = next(bench.playback([('a',zlib.compress(x.tobytes(),1))]))
    assert (j,k)==(0,'a') and np.array_equal(x,y.flatten()) and y.shape==(5,200,200,16)
