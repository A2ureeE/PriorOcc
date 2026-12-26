import numpy as np
import pytest
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from tools.eval import bench_causal_camera as bench
from tools.eval.camera_ingest import CameraReader


def test_readers_reproduce_every_byte_and_view_order(tmp_path):
    files = []
    for i in range(6):
        path = tmp_path/f'cam{i}.jpg'
        rgb = np.random.default_rng(i).integers(0,256,(480,800,3),dtype=np.uint8)
        Image.fromarray(rgb).save(path,quality=89)
        files.append(path)
    with CameraReader() as reader, ThreadPoolExecutor(6) as pool:
        a = bench.io.reference(pool,files)
        b = reader(files)
        assert torch.equal(a,b)
        buf = torch.empty_like(b)
        for items in (files,list(reversed(files))):
            batch_view = reader.collect_into(reader.submit(items),buf)
            assert batch_view.data_ptr()==buf.data_ptr()
            assert torch.equal(batch_view,a if items==files else a.flip(0))
        with pytest.raises(ValueError):
            reader.collect_into(reader.submit(files),buf[:5])
        batch = [files,list(reversed(files)),files]
        for mode in bench.MODES:
            items = list(bench.read_frames(mode,reader,pool,batch))
            assert len(items)==3
            for expected,(_,got) in zip((a,a.flip(0),a),items):
                assert torch.equal(expected,got)
        with pytest.raises(ValueError):
            reader(files[1:])
        with pytest.raises(FileNotFoundError):
            reader([tmp_path/'missing']+files[1:])


def test_overlap_returns_current_bytes_before_next_results_are_inspected():
    events = []
    class Reader:
        def __call__(self,paths):
            events.append(('read',paths))
            return paths
        def submit(self,paths):
            events.append(('submit',paths))
            return paths
        def collect(self,paths):
            events.append(('collect',paths))
            return paths
    frames = bench.read_frames('overlap',Reader(),None,[1,2,3])
    assert next(frames)[1]==1
    assert events==[('read',1),('submit',2)]
    assert next(frames)[1]==2
    assert events[-2:]==[('collect',2),('submit',3)]
    assert next(frames)[1]==3
    assert len(events)==5


def test_order_counterbalanced_and_throughput_uses_mean_interval():
    orders = [bench.order_for(i) for i in range(6)]
    assert len(set(orders))==6
    for mode in bench.MODES:
        assert [sum(order[j]==mode for order in orders) for j in range(3)]==[2,2,2]
    rows = [dict(mode=mode,measured=i>=1,latency_ms=100,interval_ms=x)
            for mode in bench.MODES for i,x in enumerate([999.,10.,20.,30.])]
    for result in bench.summary(rows).values():
        assert result['fps']==50 and result['latency']['median_ms']==100


def test_stream_entry_uses_only_current_calibration_and_the_past_gap(monkeypatch):
    import types
    stream = bench.live.stream
    poses = torch.eye(4).expand(6,4,4)
    k = torch.eye(3).expand(6,3,3)
    data = torch.zeros(6,256,704,3,dtype=torch.uint8)
    seen = []
    def push(images,pts,delta,**kw):
        seen.append((images,pts,delta,kw))
        return 'labels'
    obj = types.SimpleNamespace(model=types.SimpleNamespace(requires_prior=False),push=push)
    monkeypatch.setattr(stream,'normalized',lambda x,d:x)
    monkeypatch.setattr(stream.tr.bench,'make_frustum_ego',lambda s,k,d:(s,k))
    assert stream.Stream.push_pixels(obj,data,poses,k,'past',elapsed=.49)=='labels'
    assert seen[0][0] is data and seen[0][1][0] is poses and seen[0][1][1] is k
    assert seen[0][2]=='past' and seen[0][3]['elapsed']==.49
    obj.model.requires_prior=True
    with pytest.raises(ValueError):
        stream.Stream.push_pixels(obj,data,poses,k)
