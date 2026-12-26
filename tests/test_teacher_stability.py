import pytest
from tools.eval import report_teacher_stability as st


def make():
    return [dict(run=run, method='fixed_flux', seed=seed, scene=scene,
                 miou3d=10+seed+(run=='test'), miou4d=18-seed+(run=='test')*(1 if seed==1 else -2))
            for seed in (0,1) for run in ['base','test']
            for scene in ['all', *[prefix+str(i) for i in range(4) for prefix in ('scene-','without/scene-')]]]


def test_seed_and_scene_are_separate():
    [r] = st.paired(make(),['base','test'],'base')
    assert r['both_seeds_gain']==0
    assert r['scenes_gain']==0 and r['omissions_gain']==0
    assert r['seed0_4d']==-2 and r['seed1_4d']==1 and r['mean_4d']==-.5
    assert r['mean_3d']==1 and r['min_omit_3d']==1
    assert r['min_omit_4d']==-.5


@pytest.mark.parametrize('mode',['missing','dupe','wrong_scene','nan'])
def test_refuse_broken_pairs(mode):
    rows = make()
    if mode=='missing':
        rows.pop()
    if mode=='dupe':
        rows.append(rows[-1])
    if mode=='wrong_scene':
        rows[-1]['scene']='without/scene-9'
    if mode=='nan':
        rows[-1]['miou3d']=float('nan')
    with pytest.raises(ValueError):
        st.paired(rows,['base','test'],'base')
