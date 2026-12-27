from pathlib import Path
import numpy as np
import pytest
from tools.eval import stream_v175 as evaluation


class Panel:
    split = 'val'
    def __init__(self,root):
        self.infos = []
        self.visits = []
        self.valid = []
        for scene in ('a','b'):
            for i in range(9):
                token = scene+str(i)
                folder = root/token
                folder.mkdir()
                gt = np.arange(27,dtype=np.uint8).reshape(3,3,3)%18
                np.savez(folder/'labels.npz',semantics=gt,mask_camera=gt%3!=2)
                fc = None
                if 2<=i<=4:
                    future = [scene+str(j) for j in range(i+1,i+5)]
                    fc = dict(history_tokens=[scene+str(j) for j in range(i-2,i+1)],
                        future_tokens=future,future_occ_paths=[str(root/t) for t in future],
                        horizons_sec=(.5,1.,1.5,2.))
                self.valid.append((True,)+(fc is not None,)*4)
                self.infos.append(dict(scene_token=scene,token=token,occ_path=str(folder),
                                       timestamp=i*500000,forecast=fc))
        self.scenes = [r['scene_token'] for r in self.infos]
        self.tokens = [r['token'] for r in self.infos]

    def __len__(self):
        return len(self.infos)

    def targets(self,i):
        self.visits.append(i)
        with np.load(Path(self.infos[i]['occ_path'])/'labels.npz') as f:
            return f['semantics'],f['mask_camera']

    def records(self):
        for i,token in enumerate(self.tokens):
            grid = (np.arange(27,dtype=np.uint8).reshape(3,3,3)+i)%18
            yield dict(sample_token=token,occ_current=grid,
                       occ_future=np.stack([(grid+k)%18 for k in range(1,5)]))


def test_stream_matches_registered_evaluation(tmp_path):
    ds = Panel(tmp_path)
    summary,counts = evaluation.accumulate(ds,ds.records())
    original = evaluation.protocol['evaluate'](ds.infos,list(ds.records()))
    for k,v in original.items():
        assert summary[k]==pytest.approx(v)
    assert len(ds.visits)==len(ds)==summary['loaded_targets']
    assert counts.shape==(18,5,18,18)
    assert np.count_nonzero(counts.sum((2,3)))==18+6*4
    path = tmp_path/'scores.npz'
    evaluation.save_counts(path,ds,counts)
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f['counts'],counts)
        assert f['tokens'].tolist()==ds.tokens


@pytest.mark.parametrize('case',['reversed','missing','extra','invalid','missing_token','bad_time'])
def test_stream_rejects_partial_or_wrong_data(tmp_path,case):
    ds = Panel(tmp_path)
    rows = list(ds.records())
    if case=='reversed':
        rows.reverse()
    if case=='missing':
        rows.pop()
    if case=='extra':
        rows.append(rows[-1])
    if case=='invalid':
        rows[0]['occ_current'][0,0,0] = 18
    if case=='missing_token':
        del rows[0]['sample_token']
    if case=='bad_time':
        ds.infos[2]['timestamp'] = 1
    with pytest.raises(ValueError):
        evaluation.accumulate(ds,iter(rows))
