import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.create_4d_forecast_infos import build_forecast


PLUGIN = Path(__file__).resolve().parents[1]/'projects'/'mmdet3d_plugin'
metric = SimpleNamespace(**runpy.run_path(str(PLUGIN/'core/evaluation/priorocc_joint.py')))


@pytest.fixture
def miniature(tmp_path):
    infos,results = [],[]
    for scene in ('one','two'):
        for i in range(8):
            token = scene+str(i)
            root = tmp_path/scene/token
            root.mkdir(parents=True)
            gt = np.array([7,17,4,255],dtype=np.uint8).reshape(2,2,1)
            mask = np.array([1,1,0,1],dtype=np.uint8).reshape(gt.shape)
            np.savez(root/'labels.npz',semantics=gt,mask_camera=mask)
            infos.append(dict(scene_token=scene,token=token,timestamp=i*500000,occ_path=str(root)))
            pred = np.array([7,17,1,7],dtype=np.uint8).reshape(gt.shape)
            results.append(dict(sample_token=token,occ_current=[pred],occ_future=[[pred]]*4))
    from collections import Counter
    for i,info in enumerate(infos):
        info['forecast'] = build_forecast(infos,i,tmp_path,Counter())
    return infos,results


def test_keeps_boundary_frames_but_only_complete_future_windows(miniature):
    infos,results = miniature
    assert metric.timeline(infos)=={2,3,10,11}
    results[0]['occ_current'] = np.full((2,2,1),17,dtype=np.uint8)
    results[0].pop('occ_future')
    results[2]['occ_future'][1] = np.full((2,2,1),17,dtype=np.uint8)
    scores = metric.evaluate(infos,iter(results))
    assert scores['frames_3d']==16 and scores['anchors_4d']==4
    assert scores['mIoU_3d']==pytest.approx(100*15/16/17)
    assert scores['mIoU_1.0s']==pytest.approx(75/17)
    assert scores['mIoU_avg']==pytest.approx(93.75/17)
    assert scores['geo_avg']==scores['ped_avg']==93.75


@pytest.mark.parametrize('failure',['token','forecast','path','time','prediction','shape','length','extra'])
def test_errors_cannot_quietly_change_the_denominator(miniature,failure):
    infos,results = miniature
    if failure=='token':
        results[1],results[2] = results[2],results[1]
    elif failure=='forecast':
        infos[2]['forecast'] = None
    elif failure=='path':
        infos[2]['forecast']['future_occ_paths'].reverse()
    elif failure=='time':
        infos[4]['timestamp'] += 400000
    elif failure=='prediction':
        results[0]['occ_current'][0][0,0] = 18
    elif failure=='shape':
        results[2]['occ_future'][0] = np.zeros((1,2,2),dtype=int)
    elif failure=='length':
        results.pop()
    else:
        results.append(results[0])
    with pytest.raises(ValueError):
        metric.evaluate(infos,results)


def test_formal_dataset_dispatch_and_boundary_loading(miniature,monkeypatch):
    infos,results = miniature
    class Parent:
        def __init__(self,**kwargs):
            self.load_interval,self.data_root = 1,None
            self.data_infos = self.load_annotations('example')
        def load_annotations(self,path):
            return infos
    monkeypatch.setitem(sys.modules,'mmdet3d.datasets.builder',SimpleNamespace(
        DATASETS=SimpleNamespace(register_module=lambda:lambda x:x)))
    monkeypatch.setitem(sys.modules,'_joint.datasets.nuscenes_dataset_occ',
                        SimpleNamespace(NuScenesDatasetOccpancy=Parent))
    monkeypatch.setitem(sys.modules,'_joint.core.evaluation.occ_metrics',SimpleNamespace(Metric_mIoU=None))
    monkeypatch.setitem(sys.modules,'_joint.core.evaluation.priorocc_joint',metric)
    dataset = runpy.run_path(str(PLUGIN/'datasets/nuscenes_4d_forecast_dataset.py'),
                             run_name='_joint.datasets.forecast')['NuScenes4DOccForecastDataset']
    d = dataset(filter_invalid_forecast=False,expected_horizons=metric.HORIZONS)
    assert len(d.data_infos)==16
    assert d.evaluate(results,metric=['joint_fixed17'])['mIoU_avg']==pytest.approx(100/17)
    legacy = dataset(expected_horizons=metric.HORIZONS)
    assert len(legacy.data_infos)==4
    with pytest.raises(ValueError,match='unfiltered'):
        legacy.evaluate(results,metric='joint_fixed17')
