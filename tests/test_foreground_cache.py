"""Lossless train-only teacher packing, including all valid/ignored extremes."""
import pickle
import numpy as np
import pytest
import torch

from tools.eval import city_supervision as cs,foreground_cache as cache,foreground_transfer as ft


def test_complete_simplex_round_trip():
    p,n = np.indices((257,257),dtype=np.int32)
    valid = (p+n<=256)
    codes = cache.encode(p[valid],n[valid])
    assert set(codes)==set(range(33153))
    np.testing.assert_array_equal(cache.DECODE[codes],np.stack((p[valid],n[valid]),1))
    for a,b in [(1,256),(-1,0),(0,257)]:
        with pytest.raises(ValueError):
            cache.encode(np.array([a]),np.array([b]))


def labels():
    torch.manual_seed(87)
    choice = torch.randint(0,19,(6,1,32,88))
    y = torch.zeros(6,19,32,88,dtype=torch.uint8).scatter_(1,choice,64)
    y[:,:,:2] = 0
    for v in range(6):
        y[v,(11,0,10,12,9,16)[v],:2] = 64
    return y


def test_cache_tokens_dtype_workers_views_and_unknown_codes(tmp_path):
    name = tmp_path/'foreground.npy'
    key = 'a'*32
    table = cache.create(name,{key:labels()})
    with pytest.raises(FileExistsError):
        cache.create(name,{key:labels()})
    with pytest.raises(ValueError):
        cache.ForegroundTable(name,order=cache.CAMERAS[::-1])
    with pytest.raises(ValueError):
        table['b'*32]
    result = pickle.loads(pickle.dumps(table))[key]
    assert result.dtype==torch.int16 and result.shape==(6,2,16,44)
    assert result[:,:,0,0].tolist()==[[256,0],[0,256],[0,0],[256,0],[0,256],[0,0]]
    codes = np.load(name)
    codes['fg_v1'][0,4,3,2]=40000
    bad = tmp_path/'bad.npy'
    np.save(bad,codes,allow_pickle=False)
    with pytest.raises(ValueError):
        cache.ForegroundTable(bad)[key]
    np.save(bad,np.repeat(codes,2),allow_pickle=False)
    with pytest.raises(ValueError):
        cache.ForegroundTable(bad)


@pytest.mark.parametrize('mode',ft.MODES)
def test_value_and_gradient_match_full_histogram_for_two_windows(mode):
    hard = labels()
    target = torch.from_numpy(cache.DECODE[cache.compact(hard)]).permute(0,3,1,2)
    packed = torch.cat((target,target.flip(0)))
    q = cs.distribution(torch.cat((hard,hard.flip(0))))
    z = torch.randn(12,17,16,44,requires_grad=True)
    surface = torch.zeros_like(z)
    surface[:4,7,:4] = 1.
    full = ft.loss(z,q,surface,mode)
    test = ft.from_counts(z,packed,surface,mode)
    torch.testing.assert_close(test,full,rtol=0,atol=0)
    torch.testing.assert_close(torch.autograd.grad(test,z)[0],torch.autograd.grad(full,z)[0],
                               rtol=0.,atol=0.)
    with pytest.raises(ValueError):
        ft.from_counts(z,packed.byte(),surface,mode)
