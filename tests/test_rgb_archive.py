from hashlib import sha256

import pytest
import torch

from tools.eval import rgb_archive as arc


def shard(tmp_path,phase='test',extra=None):
    fields = arc.adapter.INPUT_KEYS
    if phase=='train':
        fields = fields|{'gt','mask','lidar_depth','lidar_path'}
    d = {k:torch.arange(2) for k in fields}
    d['token'] = ['a','b']
    if phase=='train':
        d['lidar_depth'] = torch.arange(12)
        d['lidar_path'] = ['left','right']
    if extra:
        d[extra] = torch.arange(2)
    p = tmp_path/(phase+'_000.pt')
    torch.save(d,p)
    return dict(phase=phase,start=0,name=p.name,n=2,bytes=p.stat().st_size,
                sha256=arc.digest(p),tokens_sha256=sha256(b'a|b').hexdigest())


@pytest.mark.parametrize('phase',['train','test'])
def test_shard_inputs_bound_to_tokens_and_bytes(tmp_path,phase):
    record = shard(tmp_path,phase)
    data = arc.open_shard(tmp_path,record)
    assert data['token']==['a','b']
    for wrong in (dict(n=1),dict(start=8),dict(bytes=10),dict(name='../'+record['name']),
                  dict(tokens_sha256='mismatch'),dict(sha256='bad')):
        with pytest.raises(ValueError):
            arc.open_shard(tmp_path,dict(record,**wrong))


@pytest.mark.parametrize('field',['gt','seg_target','seg_input','foreground_target','lidar_depth','future_pose'])
def test_held_out_inputs_cannot_contain_supervision(tmp_path,field):
    with pytest.raises(ValueError):
        arc.open_shard(tmp_path,shard(tmp_path,extra=field))


def test_mixed_windows_and_cross_split_supervision_rejected():
    with pytest.raises(ValueError):
        arc.Windows({},'test',foreground='labels.npy')
    a = {'token':'a','values':torch.arange(3)}
    b = {'token':'b','values':torch.arange(3)+1}
    assert arc.stack([b,a])['values'].tolist()==[[1,2,3],[0,1,2]]
    for rows in ([],[a,a],[a,dict(b,gt='bad')]):
        with pytest.raises(ValueError):
            arc.stack(rows)
