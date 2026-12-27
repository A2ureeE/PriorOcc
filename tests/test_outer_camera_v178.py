"""Controls for camera-only, matched, non-recurrent outer comparisons."""
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from tools.eval import outer_camera_v178 as fit, outer_replay_v178 as replay


def mock_pack(n=12):
    names = ['A']*6+['B']*6
    return dict(gt_paths=[f'root/{i}/labels.npz' for i in range(n)],
                has_prev=[i not in (0,6) for i in range(n)],scenes=names,
                K=torch.eye(3).repeat(n,6,1,1),s2e=torch.eye(4).repeat(n,6,1,1),
                prev2cur=torch.eye(4).repeat(n,1,1))


def fake_curve(mode):
    losses = ['loss_occ','loss_depth','loss_pair','loss_pvg','loss_visible','loss_ray','loss_temporal']
    if mode.startswith('cuts_'):
        losses.remove('loss_pair')
        losses += ['loss_cut_geometry','loss_'+mode]
    return [dict(epoch=i+1,actual_samples=137,batches=35,first_norms=[.1]*6,
                 seconds=20.,norm=3.,loss=len(losses),**dict.fromkeys(losses,1.)) for i in range(6)]


def test_context_cold_starts_never_reuse_the_other_scenes_last_image_or_pose():
    p = mock_pack()
    items = replay.context(p,list(range(12)),np.arange(12)*.5)
    check = [r for _,r in items]
    assert [r['image_valid'][0].item() for r in check] == [False,True,True,True,True,True]*2
    assert check[6]['gaps'].tolist() == [0.,0.]
    assert check[7]['gaps'].tolist() == [0.,.5]
    assert check[8]['gaps'].tolist() == [.5,.5]
    assert all(set(r) == replay.INPUTS-{'rgb'} for r in check)
    scratch = torch.empty((6,256,704,3),dtype=torch.uint8)
    stream = replay.frames(items,lambda i:scratch.fill_(i+1))
    for i,row in stream:
        assert int(row['rgb'][0,0,0,0,0]) == (0 if i in (0,6) else i)
        assert int(row['rgb'][1,0,0,0,0]) == i+1
    with pytest.raises(ValueError):
        replay.context(p,[0,2,3],np.arange(12)*.5)
    with pytest.raises(ValueError):
        replay.context(p,[1,2],np.arange(12)*.5)
    with pytest.raises(ValueError):
        next(replay.frames([(0,dict(check[0],gt='future'))],lambda _:scratch))


def test_projection_source_is_local_and_teacher_fields_are_forbidden():
    rows = {i:dict.fromkeys(replay.INPUTS | {'gt','mask','lidar_path'}) for i in (2,3)}
    for i,row in rows.items():
        row['token'] = str(i)
    ds = SimpleNamespace(split='train',foreground=None,ids=list(rows),rows=rows,depth={'2':1,'3':2})
    fit.check_subset(ds,list(range(8)),[8,9])
    with pytest.raises(ValueError):
        fit.check_subset(ds,list(range(7)),[7,8])
    for key in ('seg_input','seg_target','foreground_target','future_images'):
        rows[3][key] = 1
        with pytest.raises(ValueError):
            fit.check_subset(ds,list(range(8)),[8,9])
        del rows[3][key]
    ds.depth['held'] = 1
    with pytest.raises(ValueError):
        fit.check_subset(ds,list(range(8)),[8,9])


def test_explicit_candidates_lazy_import_and_no_attached_supervision(monkeypatch):
    requested = []
    spec = SimpleNamespace(Student=fit.reference.views.Student,ARMS={'trade':6},PROTOCOL='tiny',
                           restore=lambda model,meta:None)
    def load(module):
        requested.append(module)
        return spec
    monkeypatch.setattr(fit,'import_module',load)
    assert fit.specifications(['trade']) == {'trade':spec}
    assert requested == ['tools.eval.protocol_v171']
    for invalid in ([],['trade','trade'],['reflect'],['teacher'],['__class__']):
        with pytest.raises(ValueError):
            fit.specifications(invalid)
    spec.attach = lambda _: None
    with pytest.raises(ValueError):
        fit.specifications(['trade'])


@pytest.mark.parametrize('name',['pooled','projected_pair','cuts_joint','cuts_independent'])
def test_same_updates_and_only_the_whitelisted_objective(name):
    rows = fake_curve(name)
    fit.check_curve(rows,137,name)
    rows[1]['batches'] = 34
    with pytest.raises(ValueError):
        fit.check_curve(rows,137,name)
    rows[1]['batches'] = 35
    rows[4]['loss_teacher'] = 0.
    with pytest.raises(ValueError):
        fit.check_curve(rows,137,name)
    with pytest.raises(ValueError):
        fit.check_curve(rows[:5],137,name)
    if name.startswith('cuts_'):
        with pytest.raises(ValueError):
            fit.check_curve(fake_curve('pooled'),137,name)


def test_reloading_v171_must_activate_the_model_level_callback(tmp_path):
    path = tmp_path/'fold.pt'
    class SimpleStudent(torch.nn.Module):
        def __init__(self,*args,**kwargs):
            super().__init__()
            self.head = torch.nn.Linear(1,1)
            self.projector = None
            self.use_history = True
            self.spatial = SimpleNamespace(variant=fit.train.BASE_MODEL,requires_prior=False)
            self.temporal_objective = 'independent'
    torch.save(SimpleStudent().state_dict(),path)
    record = dict(identity=dict(mode='direct'),sha256=fit.outer.digest(path))
    spec = SimpleNamespace(Student=SimpleStudent,restore=lambda m,r:None)
    with pytest.raises(ValueError,match='Unrestored'):
        fit.restore(spec,'direct',path,record)
    spec.restore = lambda model,meta:setattr(model,'rule','direct')
    model = fit.restore(spec,'direct',path,record)
    assert not model.training and model.rule == 'direct'
    with pytest.raises(ValueError,match='Swapped'):
        fit.restore(spec,'pooled',path,record)


def test_cm_drift_preserves_margins_and_all_timesteps():
    index = np.array([[i,i+k,k] for i in (2,3) for k in range(5)])
    old = np.zeros((10,18,18),np.int64)
    old[:,7,7] = 100
    shifted = old.copy()
    shifted[-1,7,7] -= 1
    shifted[-1,7,17] += 1
    result = replay.drift(index,shifted,old)
    assert result['changed_matrices'] == 1 and result['count_l1'] == 2 and result['max_abs'] == 1
    assert result['miou_3d'] == 0. and result['miou_4d'] == pytest.approx(result['miou_2s']/4)
    support = {i:old[0].sum(1) for i in index[:,1]}
    replay.verify(index,shifted,index,support)
    with pytest.raises(ValueError):
        replay.verify(index[::-1],shifted,index,support)
    shifted[-1,7,17] += 1
    with pytest.raises(ValueError):
        replay.verify(index,shifted,index,support)
    with pytest.raises(ValueError):
        replay.drift(index,shifted,old)


def test_full_loop_reads_each_image_once_and_passes_only_causal_fields(monkeypatch):
    for action in ('synchronize','reset_peak_memory_stats','max_memory_allocated'):
        monkeypatch.setattr(torch.cuda,action,lambda:0)
    scene = ['one']*7
    p = mock_pack()
    p['scenes'] = scene
    p['has_prev'] = [False]+[True]*6
    ids = list(range(7))
    records = replay.context(p,ids,np.arange(7)*.5)
    image = torch.empty((6,256,704,3),dtype=torch.uint8)
    tokens = []
    def read(_,i):
        tokens.append(i)
        return image.fill_(i+1)
    stage = SimpleNamespace(host=image,read=read)
    class Model:
        training,projector,use_history = False,None,True
        spatial = SimpleNamespace(requires_prior=False)
        def __call__(self,return_loss,**batch):
            assert not return_loss and set(batch)==replay.INPUTS
            i = int(batch['token'][0])
            assert batch['rgb'][0,:,0,0,0,0].tolist() == [i,i+1]
            pred = np.arange(5,dtype=np.uint8)[:,None,None,None]+i
            return [dict(sample_token=str(i),occ_current=pred[0],occ_future=pred[1:])]
    labels = {i:torch.full((1,1,1),i,dtype=torch.uint8) for i in ids}
    masks = {i:torch.ones_like(y,dtype=torch.bool) for i,y in labels.items()}
    support = {i:np.bincount([i],minlength=18) for i in ids}
    index, counts, info = replay.score(Model(),records,ids,None,stage,ids,scene,{2},
                                     (labels,masks,support))
    assert tokens == ids and info['frames'] == 7 and len(index) == 11
    assert counts.sum() == counts.trace(axis1=1,axis2=2).sum() == 11


def test_joint_seeds_are_never_accidentally_pooled_before_iou(monkeypatch,tmp_path):
    scenes = list(replay.audit.src.SIX)
    monkeypatch.setattr(replay.audit,'subsets',lambda:[('all',scenes)])
    for fold,held in fit.outer.FOLDS.items():
        ix = np.asarray([(scenes.index(s),0,k) for s in held for k in range(5)])
        for seed in (0,1):
            for mode in ['reflect','direct']:
                counts = np.zeros((len(ix),18,18),np.int64)
                counts[:,7,17 if seed==1 and mode=='direct' else 7] = (1,10)[seed]
                np.savez(tmp_path/f'{fold}_{seed}_{mode}.npz',index=ix,counts=counts)
    replay.contrasts(dict(scenes=scenes),tmp_path,['reflect','direct'])
    with (tmp_path/'contrasts.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert [r['seed'] for r in rows] == ['0','1','mean']
    assert np.allclose([float(r['miou_4d']) for r in rows],[0.,-100/17,-50/17])


def test_registered_counts_reproduce_all_old_subset_and_class_deltas(monkeypatch):
    reports = Path(__file__).resolve().parents[1]/'experiment_reports'
    prior = reports/'v167_outer'
    if not (prior/'ledger.csv').is_file() or not (reports/'v164'/'A_0_longer.npz').is_file():
        pytest.skip('Optional archived score comparison')
    names = {int(r['anchor']):r['scene'] for r in replay.audit.read_table(prior/'ledger.csv')}
    scores = {(r['subset'],r['seed']):r
              for r in replay.audit.read_table(prior/'contrasts.csv')}
    classes = {(r['subset'],r['seed'],r['label']):r
               for r in replay.audit.read_table(prior/'classes.csv')}
    subsets = {r['subset']:r['scenes'].split('|') for r in scores.values()}
    result = {}
    monkeypatch.setattr(replay.audit,'subsets',lambda:subsets.items())
    monkeypatch.setattr(fit.outer.report,'write',lambda p,rows:result.update({p.name:rows}))
    replay.contrasts(dict(scenes=names),reports/'v164',['reflect','longer'])
    assert len(result['contrasts.csv']) == len(scores)
    assert len(result['classes.csv']) == len(classes)
    # The original study used longer as the reference, so the signs reverse.
    for r in result['contrasts.csv']:
        old = scores[r['subset'],str(r['seed'])]
        assert max(abs(r[k]+float(old[k])) for k in r.keys()-{'seed','mode','subset'}) < 1.e-10
    for r in result['classes.csv']:
        old = classes[r['subset'],str(r['seed']),r['label']]
        assert max(abs(r[k]+float(old['delta_'+k])) for k in replay.audit.ENDS) < 1.e-10
