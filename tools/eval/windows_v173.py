"""Native PyTorch two-frame RGB inputs for the camera student.

Each split owns its own geometry and paths. Train exposes only complete
3+4 windows. Validation inputs expose every current frame, including
cold starts. Validation labels require an explicit, separate targets call.
"""
from collections import Counter
from hashlib import sha256
import json
import operator
from pathlib import Path
import runpy
import stat
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import tables_v173 as raw
from tools.eval.tables_v173 import CAMERAS, LIDAR, check


# These two shared numerical adapters have no dependency on MMCV. Loading
# their files directly avoids registration-time imports of legacy CUDA ops.
PLUGIN = ROOT/'projects/mmdet3d_plugin'
window = runpy.run_path(str(PLUGIN/'datasets/priorocc_student_window.py'))
adapter = runpy.run_path(str(PLUGIN/'models/model_utils/priorocc_student_inputs.py'))
check(CAMERAS == window['CAM_ORDER'] == adapter['CAMERAS'], 'Camera orders disagree')
JOINT = PLUGIN/'core/evaluation/priorocc_joint.py'
SHAPE = (200, 200, 16)


def worker_init(worker_id):
    """Use as a spawn-safe DataLoader worker_init_fn, independent of the RNG seed.

    Also set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1
    before launching Python so libraries imported by the parent are bounded.
    """
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if 'cv2' in sys.modules:
        sys.modules['cv2'].setNumThreads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(limits=1, user_api='blas')


def collate(samples):
    """Preserve token/path strings and reject mixing supervised and inference rows."""
    check(samples and len({r['token'] for r in samples}) == len(samples), 'Empty or repeated batch')
    keys = set(samples[0])
    check(keys in (adapter['INPUT_KEYS'], adapter['INPUT_KEYS'] | {'gt', 'mask', 'lidar_path'})
          and all(set(r) == keys for r in samples), 'Unexpected or mixed training and inference fields')
    return default_collate(samples)


def read_target(path):
    with np.load(path, allow_pickle=False) as z:
        gt, mask = z['semantics'], z['mask_camera']
    if gt.shape != SHAPE or gt.dtype.kind not in 'iu' or mask.shape != SHAPE or mask.dtype.kind not in 'biu':
        raise ValueError('Wrong Occ3D shape or dtype at '+str(path))
    if mask.dtype != bool:
        check(mask.min() >= 0 and mask.max() <= 1, 'Nonbinary camera mask at '+str(path))
        mask = mask.astype(bool, copy=False)
    valid = gt[mask]
    check(valid.size and valid.min() >= 0 and valid.max() <= 17, 'Invalid camera-visible class at '+str(path))
    return gt.astype(np.uint8, copy=False), mask


def weights(counts):
    check(counts.shape == (18,) and counts[:17].sum() > 0, 'Missing occupied training classes')
    mass = torch.as_tensor(counts[:17], dtype=torch.float64)
    freq = (mass.mean()/mass.clamp_min(1)).pow(1/3).clamp(.6, 3.)
    freq *= mass.sum()/(mass*freq).sum().clamp_min(1.e-8)
    return torch.cat([freq, torch.ones(1, dtype=torch.float64)]).float()


def calibrated(row, table, root):
    """One BEVDet-compatible observation generated from the raw sensor records."""
    shots = table.shots[row['token']]
    top = shots[LIDAR]
    rot, pos = table.poses[top.pose]
    lidar = table.calibration[top.calibration]
    info = dict(token=row['token'], prev=row['prev'], scene_token=row['scene_token'],
                lidar_timestamp=top.timestamp, ego2global_rotation=rot, ego2global_translation=pos,
                cams={})
    for key in CAMERAS:
        img = shots[key]
        intrinsic = table.calibration[img.calibration]
        r, t = table.poses[img.pose]
        info['cams'][key] = dict(data_path=str(root/img.path), width=img.width, height=img.height,
                cam_intrinsic=intrinsic['camera_intrinsic'], sensor2ego_rotation=intrinsic['rotation'],
                sensor2ego_translation=intrinsic['translation'], ego2global_rotation=r,
                ego2global_translation=t)
    return info, str(root/top.path), adapter['_matrix'](lidar['rotation'], lidar['translation'])


class StudentWindows(Dataset):
    """A split-local index. All sample-facing indices are local, not raw frame IDs."""

    foreground = None

    def __init__(self, root, version, split, table):
        self.root, self.version, self.split = root, version, split
        self.training = split == 'train'
        check(split in ('train', 'val'), 'Expected a train or val split')
        self.infos = [dict(r) for r in getattr(table.rows, split)]
        raw.attach_forecast(self.infos, root)
        active = runpy.run_path(str(JOINT))['timeline'](self.infos)
        self.indices = tuple(sorted(active)) if self.training else tuple(range(len(self.infos)))
        self.ids = range(len(self.indices))
        self.tokens = tuple(self.infos[i]['token'] for i in self.indices)
        self.scenes = tuple(self.infos[i]['scene_name'] for i in self.indices)
        self.valid = tuple((True,)+(i in active,)*4 for i in self.indices)
        self.ordered_scenes = tuple(dict.fromkeys(r['scene_name'] for r in self.infos))
        self.metadata_hashes = dict(table.hashes)
        self.shared_logs = tuple(table.shared_logs)
        self.global_interleavings = table.global_interleavings[0 if self.training else 1]
        self._lookup = dict(zip(self.tokens, self.indices))
        self._counts = None
        self._weights = None
        self._metadata(table)
        self.file_count = Counter()
        self.file_bytes = Counter()
        payload = dict(schema=1, version=version, hashes=self.metadata_hashes,
                       cams=CAMERAS, split=split, scenes=self.ordered_scenes,
                       frames=[r['token'] for r in self.infos], active=sorted(active))
        self.identity = sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def _metadata(self, table):
        n = len(self.infos)
        self._k = np.empty((n, 6, 3, 3), np.float32)
        self._s2e = np.empty((n, 6, 4, 4), np.float32)
        self._size = np.empty((n, 6, 2), np.int32)
        self._motion = np.empty((n, 2, 4, 4), np.float32)
        self._gaps = np.empty((n, 2), np.float64)
        self._images = []
        if self.training:
            self._lidar = []
            self._raw_k = np.empty_like(self._k)
            self._lidar_pose = np.empty((n, 4, 4), np.float32)
        recent = []
        for i, row in enumerate(self.infos):
            entry, lidar, pose = calibrated(row, table, self.root)
            if not entry['prev']:
                recent.clear()
            recent = recent[-2:]+[entry]
            record = window['student_window'](recent, len(recent)-1)
            check(record['history_length'] == len(recent)-1, 'Incomplete history '+row['token'])
            row['lidar_timestamp'] = entry['lidar_timestamp']
            self._k[i], self._s2e[i] = record['K'][1], record['s2e'][1]
            self._size[i], self._motion[i] = record['src_hw'][1], record['prev2cur']
            self._gaps[i] = record['gaps']
            self._images.append(record['paths'][1])
            if self.training:
                self._lidar.append(lidar)
                self._lidar_pose[i] = pose
                self._raw_k[i] = [entry['cams'][c]['cam_intrinsic'] for c in CAMERAS]

    def _files(self, seen):
        """One stat per required file. Keep only training LiDAR scans at legal anchors."""
        def visit(file, kind):
            result = file.stat()
            check(stat.S_ISREG(result.st_mode) and result.st_size > 0, 'Missing payload '+str(file))
            if kind == 'lidar':
                check(result.st_size % 20 == 0, 'Truncated XYZIR file '+str(file))
            if result.st_ino:
                key = result.st_dev, result.st_ino
                check(key not in seen, 'Repeated input file or hard link '+str(file))
                seen.add(key)
            self.file_bytes[kind] += result.st_size
            self.file_count[kind] += 1
        for i, row in enumerate(self.infos):
            for image in self._images[i]:
                visit(Path(image), 'rgb')
            visit(Path(row['occ_path'])/'labels.npz', 'labels')
            if self.training and row['forecast'] is not None:
                visit(Path(self._lidar[i]), 'lidar')

    def _index(self, i):
        i = operator.index(i)
        if not 0 <= i < len(self.indices):
            raise IndexError('Window outside '+self.split)
        return self.indices[i]

    def __len__(self):
        return len(self.indices)

    def geometry(self, i):
        """Uncollated causal metadata. Neither labels nor any future observation."""
        t = self._index(i)
        warm = bool(self._gaps[t, 1])
        pair = [t-1 if warm else t, t]
        k, s2e, hw = self._k[pair], self._s2e[pair], self._size[pair]
        if not warm:
            k[0], s2e[0], hw[0] = np.eye(3), np.eye(4), 0
        return dict(K=k, s2e=s2e, src_hw=hw, image_valid=np.array([warm, True]),
                    paths=(self._images[t-1] if warm else ('',)*6, self._images[t]),
                    prev2cur=self._motion[t].copy(), gaps=self._gaps[t].copy())

    def _target(self, frame):
        return read_target(Path(self.infos[frame]['occ_path'])/'labels.npz')

    def targets(self, i):
        """Return just one GT and visibility pair. Call explicitly on the scoring side."""
        return self._target(self._index(i))

    def __getitem__(self, i):
        t = self._index(i)
        meta = self.geometry(i)
        item = {key: torch.from_numpy(meta[key]) for key in ('K', 's2e', 'image_valid', 'prev2cur', 'gaps')}
        item.update(token=self.infos[t]['token'], rgb=torch.from_numpy(window['load_rgb'](meta)))
        if self.training:
            gt = np.empty((5, *SHAPE), dtype=np.uint8)
            masks = np.empty_like(gt, dtype=bool)
            for step in range(5):
                gt[step], masks[step] = self._target(t+step)
            item.update(gt=torch.from_numpy(gt), mask=torch.from_numpy(masks), lidar_path=self._lidar[t])
        return item

    def batch(self, ids):
        return collate([self[i] for i in ids])

    def frame(self, token, path, k, s2e):
        """The projector contract consumed by prepare_targets. Training only."""
        check(self.training and token in self._lookup, 'No depth supervision outside train anchors')
        t = self._lookup[token]
        check(str(path) == self._lidar[t] and np.array_equal(k, self._k[t])
              and np.array_equal(s2e, self._s2e[t]), 'Unexpected LiDAR path or camera geometry')
        xyz = np.fromfile(path, dtype=np.float32)
        check(len(xyz) > 0 and len(xyz) % 5 == 0 and Path(path).stat().st_size == xyz.nbytes,
              'Truncated LiDAR record')
        depth = adapter['project_depth'](xyz.reshape(-1, 5)[:, :3], self._lidar_pose[t],
                                         s2e, self._raw_k[t], self._size[t])
        return torch.from_numpy(depth)

    @property
    def class_counts(self):
        check(self.training, 'Validation labels cannot set training weights')
        if self._counts is None:
            counts = np.zeros(18, dtype=np.int64)
            for i in range(len(self.infos)):
                gt, mask = self._target(i)
                counts += np.bincount(gt[mask], minlength=18)
            self._counts = counts
        return self._counts.copy()

    @property
    def weights(self):
        if self._weights is None:
            self._weights = weights(self.class_counts)
        return self._weights.clone()


def build_datasets(root, version='v1.0-trainval', *, check_files=True):
    """Read raw SDK tables once, then return disjoint train and validation datasets.

    Uses full train/val membership. Mini is an explicit local fixture, using
    its intersection with these same splits. File checks stat required paths
    without reading label contents. Only training may read point clouds.
    """
    root = Path(root).resolve()
    table = raw.read_index(root, version)
    train, val = (StudentWindows(root, version, split, table) for split in ('train', 'val'))
    del table
    check(not set(train.ordered_scenes) & set(val.ordered_scenes), 'Shared scene')
    if check_files:
        seen = set()
        train._files(seen)
        val._files(seen)
    return train, val
