"""Small real tar/zip fixtures and the production 2s index builder, no GPU."""
import io
import json
from pathlib import Path
import pickle
import sys
import tarfile
import zipfile

import numpy as np
from PIL import Image
import pytest

from tools import prepare_nuscenes_next as prep


TOOLS = Path(prep.__file__).resolve().parent
VERSION = 'v1.0-trainval'


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    Path('tools').mkdir()
    Path('tools/create_4d_forecast_infos.py').symlink_to(TOOLS / 'create_4d_forecast_infos.py')
    return tmp_path


def test_extract_resume_and_parts(repo, monkeypatch):
    folder = repo / 'archives'
    folder.mkdir()
    cam = 'samples/CAM_FRONT/one.jpg'
    lidar = 'samples/LIDAR_TOP/one.pcd.bin'
    label = f"gts/scene-0001/{'a'*32}/labels.npz"
    with tarfile.open(folder / 'v1.0-trainval01_blobs.tgz', 'w:gz') as t:
        for name in [cam, lidar, 'sweeps/CAM_FRONT/two.jpg', 'samples/RADAR_FRONT/one.pcd',
                     'v1.0-mini/scene.json', '../samples/CAM_FRONT/bad.jpg',
                     '/samples/CAM_FRONT/abs.jpg', 'sweeps/LIDAR_TOP/two.pcd.bin',
                     'samples/CAM_WRONG/three.jpg', 'unsafe.pkl']:
            member = tarfile.TarInfo('./wrapped/' + name if not name.startswith(('/', '..')) else name)
            member.size = 3
            t.addfile(member, io.BytesIO(b'abc'))
        link = tarfile.TarInfo('samples/CAM_FRONT/link.jpg')
        link.type, link.linkname = tarfile.SYMTYPE, '/etc/passwd'
        t.addfile(link)
    with zipfile.ZipFile(folder / 'occ.zip', 'w') as z:
        for name in [label, 'maps/one.png', VERSION + '/scene.json',
                     'seg_2d_labels/samples/CAM_FRONT/one.png', 'maps/expansion/foo.json']:
            z.writestr('outer/' + name, b'xyz')
    (folder / 'v1.0-test_blobs.tgz').write_bytes(b'should not read')
    disk = repo / 'disk'
    args = [str(folder), '--data-root', str(disk)]
    prep.main(args + ['--dry-run'])
    assert not disk.exists() and not prep.ROOT.exists()
    prep.main(args + ['--stage', 'extract', '--parts', 'cameras'])
    assert prep.ROOT.resolve() == disk
    assert (disk / cam).read_bytes() == b'abc' and not (disk / lidar).exists()
    tick = (disk / cam).stat().st_mtime_ns
    prep.main(args + ['--stage', 'extract'])
    assert {str(p.relative_to(disk)) for p in disk.rglob('*')
            if p.is_file() and '.priorocc' not in p.parts} == {
                cam, lidar, label, 'maps/one.png', VERSION + '/scene.json',
                'seg_2d_labels/samples/CAM_FRONT/one.png'}
    (disk / lidar).unlink()
    prep.main(args + ['--stage', 'extract'])
    assert (disk / lidar).read_bytes() == b'abc'
    assert (disk / cam).stat().st_mtime_ns == tick
    with monkeypatch.context() as m:
        m.setattr(prep, 'members', lambda _: pytest.fail('rescanned completed archive'))
        prep.main(args + ['--stage', 'extract'])
    (disk / lidar).write_bytes(b'other contents')
    with pytest.raises(ValueError, match='Size conflict'):
        prep.main(args + ['--stage', 'extract'])
    assert (disk / lidar).read_bytes() == b'other contents'


def test_symlink_and_partial_writes(repo):
    out = repo / 'outside'
    out.mkdir()
    prep.ROOT.mkdir(parents=True)
    (prep.ROOT / 'samples').symlink_to(out)
    with zipfile.ZipFile('a.zip', 'w') as z:
        z.writestr('samples/CAM_BACK/f.jpg', b'abc')
    with pytest.raises(ValueError, match='symlink'):
        prep.main(['a.zip', '--stage', 'extract'])
    with pytest.raises(IOError):
        with prep.atomic_write(out / 'partial') as f:
            f.write(b'abc')
            raise IOError('disk full')
    assert not list(out.iterdir())


def data_fixture():
    # Simulate the external BEVDet converter's output from two short scenes.
    tables = {name: [] for name in prep.TABLES}
    buf = io.BytesIO()
    blank = np.zeros((200, 200, 16), dtype=np.uint8)
    np.savez_compressed(buf, semantics=blank, mask_lidar=blank, mask_camera=blank)
    img = io.BytesIO()
    Image.new('RGB', (16, 9)).save(img, format='JPEG')
    with zipfile.ZipFile('data.zip', 'w') as z:
        for j, split in enumerate(('train', 'val')):
            scene = f'scene-{j:04d}'
            tables['scene.json'].append(dict(token=scene, name=scene))
            infos = []
            for i in range(8):
                token = f'{j*8+i:032x}'
                tables['sample.json'].append(dict(token=token, scene_token=scene))
                gt = f'gts/{scene}/{token}'
                z.writestr(gt + '/labels.npz', buf.getvalue())
                lidar = f'samples/LIDAR_TOP/{token}.pcd.bin'
                z.writestr(lidar, b'lidar')
                cams = {}
                for cam in prep.CAMERAS:
                    image = f'samples/{cam}/{token}.jpg'
                    z.writestr(image, img.getvalue())
                    cams[cam] = dict(data_path=str(prep.ROOT / image))
                infos.append(dict(token=token, scene_token=scene, timestamp=i*500000,
                                  occ_path='./' + str(prep.ROOT / gt),
                                  lidar_path=str(prep.ROOT / lidar), cams=cams))
            Path(split + '.pkl').write_bytes(pickle.dumps(
                dict(metadata=dict(version=VERSION), infos=infos)))
        for name, rows in tables.items():
            z.writestr(VERSION + '/' + name, json.dumps(rows))
    Path('tools/create_data_bevdet.py').write_text(
        "import sys, shutil\n"
        "tag = sys.argv[sys.argv.index('--extra-tag') + 1]\n"
        "for split in ['train','val']:\n"
        "    shutil.copy(split + '.pkl', f'data/nuscenes/{tag}_infos_{split}.pkl')\n")


def test_pipeline_only_valid_train_anchors_and_resume(repo, monkeypatch):
    data_fixture()
    calls = []

    def teacher(batch, args):
        calls.append(len(batch))
        for source, target in batch:
            assert int(source.stem, 16) in (2, 3)
            with prep.atomic_write(target) as out:
                Image.new('L', (16, 9), 7).save(out, format='PNG')

    monkeypatch.setattr(prep, 'run_teacher', teacher)
    prep.main(['data.zip', '--stage', 'index'])
    assert not calls
    with pytest.raises(ValueError, match='invalid prior'):
        prep.main(['--stage', 'verify'])
    prep.main(['data.zip'])
    prep.main(['--stage', 'verify'])
    prep.main(['--stage', 'priors'])
    assert calls == [12]
    priors = list((prep.ROOT / 'seg_2d_labels').rglob('*.png'))
    assert len(priors) == 12
    priors[0].write_bytes(b'broken')
    prep.main(['--stage', 'priors'])
    assert calls == [12, 1]
    forecast = prep.info_path(prep.ROOT, 'train', True)
    data = pickle.loads(forecast.read_bytes())
    data['infos'][2]['forecast'] = None
    forecast.write_bytes(pickle.dumps(data))
    with pytest.raises(ValueError, match='truncated'):
        prep.main(['--stage', 'priors'])
    forecast.unlink()
    Path('tools/create_data_bevdet.py').write_text('raise AssertionError()')
    prep.main(['--stage', 'index'])
    assert forecast.is_file()
    next((prep.ROOT / 'gts').rglob('labels.npz')).unlink()
    priors[0].unlink()
    with pytest.raises(ValueError, match='Occ3D'):
        prep.main([])
    assert calls == [12, 1]


def test_autodl_routing_and_mount_guard(repo, monkeypatch, capsys):
    public = repo / 'autodl-pub'
    local = repo / 'autodl-tmp'
    local.mkdir()
    monkeypatch.setattr(prep, 'AUTODL_PUBLIC', (repo / 'unavailable', public))
    monkeypatch.setattr(prep, 'AUTODL_DISKS', {'local': local})
    source = public / 'nuScenes' / 'Fulldatasetv1.0' / 'Trainval'
    source.mkdir(parents=True)
    with zipfile.ZipFile(source / 'v1.0-trainval01_blobs.zip', 'w') as z:
        z.writestr('samples/CAM_FRONT/abc.jpg', b'abc')
    for name in ('can_bus.zip', 'v1.0-test.zip', 'v1.0-mini.zip', 'v1.0-trainval_lidarseg.tgz'):
        (source / name).write_bytes(b'not a valid archive')
    gts = repo / 'original' / 'gts'
    label = Path('scene-0001', 'a' * 32, 'labels.npz')
    (gts / label).parent.mkdir(parents=True)
    (gts / label).write_bytes(b'labels')
    prep.main(['--autodl', '--stage', 'list'])
    summary = capsys.readouterr().out
    assert 'v1.0-trainval01_blobs.zip' in summary and 'lidarseg' not in summary
    with pytest.raises(ValueError, match='not mounted'):
        prep.main(['--autodl', '--stage', 'extract'])
    assert not prep.ROOT.exists()
    monkeypatch.setattr(prep, 'mounted', lambda disk: disk == local)
    prep.main(['--autodl', str(gts), '--stage', 'extract'])
    assert prep.ROOT.resolve() == local / 'data/nuscenes'
    assert (prep.ROOT / 'samples/CAM_FRONT/abc.jpg').read_bytes() == b'abc'
    assert (prep.ROOT / 'gts' / label).read_bytes() == b'labels'
    with pytest.raises(ValueError, match='Refusing to replace'):
        prep.main(['--autodl', '--stage', 'extract', '--data-root', str(repo / 'other')])


def test_teacher_offline_mapping_and_output(repo, monkeypatch):
    import argparse
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch

    loaded = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, name, local_files_only=False):
            assert local_files_only
            loaded.append(name)
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, images=None, return_tensors=None, pixels=None):
            if images is not None:
                return {'pixels': torch.ones(len(images))}
            logits = torch.zeros(len(pixels), 19, 2, 2)
            logits[:, 11] = 1
            return SimpleNamespace(logits=logits)

    monkeypatch.syspath_prepend(str(TOOLS))
    monkeypatch.setenv('HF_HUB_OFFLINE', '0')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '0')
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        SegformerForSemanticSegmentation=FakeModel, SegformerImageProcessor=FakeModel))
    monkeypatch.setitem(sys.modules, 'cv2', SimpleNamespace(
        INTER_NEAREST=0, setNumThreads=lambda n: None,
        resize=lambda img, size, **kw: np.full(size[::-1], img[0, 0], dtype=np.uint8)))
    monkeypatch.setitem(sys.modules, 'tqdm', SimpleNamespace(
        tqdm=lambda **kw: nullcontext(SimpleNamespace(update=lambda n: None))))
    image, output = Path('image.jpg'), Path('out.png')
    Image.new('RGB', (16, 9)).save(image)
    prep.run_teacher([(image, output)], argparse.Namespace(model=None, device='cpu', batch_size=1))
    assert len(loaded) == 2 and prep.valid_prior(image, output)
    with Image.open(output) as result:
        assert result.getextrema() == (7, 7)
