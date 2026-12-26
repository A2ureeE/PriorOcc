"""Translate collated PriorOccStudentDataset windows to spatial and motion inputs.

Only prepare_targets opens LiDAR scans. Construct its LidarProjector once for
the training split. Evaluation needs neither the projector nor train labels.
The compact previous frame contains only rows with a real past observation.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch


CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
INPUT_KEYS = {'token', 'rgb', 'K', 's2e', 'gaps', 'prev2cur', 'image_valid'}
LABEL_KEYS = {'lidar_path', 'gt', 'mask', 'seg_target', 'subcell_target','foreground_target'}


def _tensor(batch, name, shape, dtype):
    x = batch.get(name)
    if not torch.is_tensor(x) or x.dtype != dtype or tuple(x.shape) != shape:
        raise ValueError(f'Expected {name} with shape {shape} and dtype {dtype}')
    return x


def _tokens(batch):
    tokens = batch.get('token')
    if not isinstance(tokens, (tuple, list)) or not tokens or not all(
            isinstance(s, str) and s for s in tokens):
        raise ValueError('Expected a collated sequence of frame tokens')
    return tuple(tokens)


def normalize_views(views, device):
    """Preserve the dataset's RGB order and flatten only batch and camera."""
    if views.dtype != torch.uint8 or views.shape[1:] != (6, 256, 704, 3):
        raise ValueError('Need [batch,6,256,704,3] byte RGB')
    x = views.flatten(0, 1).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    mean = x.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = x.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return (x - mean) / std


def frustum(s2e, intrinsic, device):
    """Six rays per spatial site and sample, in the observation's own ego frame."""
    transform = s2e.flatten(0, 1).to(device=device, dtype=torch.float32)
    k = intrinsic.flatten(0, 1).to(device=device, dtype=torch.float32)
    if transform.shape != (len(k), 4, 4) or k.shape != (6 * len(s2e), 3, 3):
        raise ValueError('Expected six per-camera intrinsics and transforms')
    # A surrounding mixed-precision image encoder must not round ray geometry.
    context = torch.cuda.amp.autocast(enabled=False) if k.is_cuda else nullcontext()
    with context:
        depth = torch.arange(88, device=device, dtype=torch.float32)*.5 + 1.25
        u = torch.arange(44, device=device, dtype=torch.float32)*16 + 7.5
        v = torch.arange(16, device=device, dtype=torch.float32)*16 + 7.5
        d, y, x = torch.meshgrid(depth, v, u, indexing='ij')
        pixels = torch.stack((x*d, y*d, d), -1).reshape(1, -1, 3)
        rotation = transform[:, :3, :3] @ torch.linalg.inv(k)
        points = pixels @ rotation.transpose(1, 2) + transform[:, None, :3, 3]
        return points.reshape(len(k), 88, 16, 44, 3)


class SpatialFrame(NamedTuple):
    rgb: torch.Tensor
    points: torch.Tensor
    prior: Optional[torch.Tensor]


class StudentInputs(NamedTuple):
    tokens: tuple
    current: SpatialFrame
    previous: Optional[SpatialFrame]
    history_rows: tuple
    prev2cur: np.ndarray
    gaps: np.ndarray

    def observations(self, current, previous, extrapolate, mode='acceleration'):
        """Yield ((previous, current), motion, first) per path_kernel.predict.

        Arguments are contiguous XYZC probabilities with a leading batch
        axis, computed by the spatial network. Pass ego_motion.extrapolate.
        Missing history never enters the encoder. The kernel ignores the
        aliased previous value for a first frame.
        """
        if len(current) != len(self.tokens) or ((previous is None) != (not self.history_rows)):
            raise ValueError('Current or previous prediction batch mismatch')
        if previous is not None and previous.shape != (len(self.history_rows), *current.shape[1:]):
            raise ValueError('History must be compacted to valid rows')
        positions = {row: i for i, row in enumerate(self.history_rows)}
        for i, now in enumerate(current):
            first = i not in positions
            old = now if first else previous[positions[i]]
            motion = self.prev2cur[i, 1]
            if self.gaps[i, 0] > 0:
                motion = extrapolate(self.prev2cur[i], self.gaps[i], mode)
            yield (old, now), motion, first

    def training_maps(self, predict, index_maps, device):
        """Pass ego_motion.predict and transport_kernel.index_maps as callables."""
        if (self.gaps <= 0).any():
            raise ValueError('Supervised anchors require two past pose increments')
        return torch.stack([index_maps(p, 200, 200, device, predict(p, g, 'acceleration'))
                            for p, g in zip(self.prev2cur, self.gaps)])


def prepare_inputs(batch, device, *, training=False, direct=False):
    """Whitelist causal fields. Explicit direct fusion is required for seg_input."""
    tokens = _tokens(batch)
    size = len(tokens)
    allowed = INPUT_KEYS | (LABEL_KEYS if training else set()) | ({'seg_input'} if direct else set())
    if set(batch) - allowed or not INPUT_KEYS.issubset(batch):
        raise ValueError('Missing causal input or unexpected fields for this mode')
    rgb = _tensor(batch, 'rgb', (size, 2, 6, 256, 704, 3), torch.uint8)
    k = _tensor(batch, 'K', (size, 2, 6, 3, 3), torch.float32)
    s2e = _tensor(batch, 's2e', (size, 2, 6, 4, 4), torch.float32)
    valid = _tensor(batch, 'image_valid', (size, 2), torch.bool).cpu().numpy()
    poses = _tensor(batch, 'prev2cur', (size, 2, 4, 4), torch.float32).cpu().numpy()
    gaps = _tensor(batch, 'gaps', (size, 2), torch.float64).cpu().numpy()
    warm = gaps > 0
    if (not np.isfinite(poses).all() or not np.isfinite(gaps).all() or
            not valid[:, 1].all() or not np.array_equal(warm[:, 1], valid[:, 0]) or
            (warm[:, 0] & ~warm[:, 1]).any() or (training and not warm.all()) or
            (gaps[~warm] != 0).any() or not ((gaps[warm] > .1) & (gaps[warm] < 1.)).all() or
            not np.allclose(poses[~warm], np.eye(4))):
        raise ValueError('Invalid, noncausal or misaligned history')
    if not torch.isfinite(k).all() or not torch.isfinite(s2e).all():
        raise ValueError('Nonfinite calibration')
    rows = tuple(np.flatnonzero(valid[:, 0]).tolist())
    if direct:
        seg = batch.get('seg_input')
        if not torch.is_tensor(seg) or seg.ndim != 6 or seg.size(3) not in (17, 51):
            raise ValueError('Expected aligned direct prior')
        _tensor(batch, 'seg_input', (size, 2, 6, seg.size(3), 16, 44), torch.float32)

    def frame(t):
        def select(x):
            return x[:, t] if t == 1 or len(rows) == size else x[list(rows), t]
        prior = select(seg).flatten(0, 1).to(device) if direct else None
        return SpatialFrame(normalize_views(select(rgb), device),
                            frustum(select(s2e), select(k), device), prior)

    return StudentInputs(tokens, frame(1), frame(0) if rows else None, rows, poses, gaps)


def _matrix(rotation, translation):
    q = np.asarray(rotation, dtype=np.float64)
    if q.shape != (4,) or not np.isclose(q @ q, 1., atol=1.e-4):
        raise ValueError('Invalid LiDAR rotation')
    w, x, y, z = q.tolist()
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    pose[:3, 3] = translation
    if not np.isfinite(pose).all():
        raise ValueError('Invalid LiDAR translation')
    return pose


def _transform(matrix, columns):
    """Match the reference FP32 fused dot product across different BLAS builds.

    The four products use a wide intermediate, rounding only after each
    multiply-add. Different BLAS reductions can move points across cell
    boundaries even when every intrinsic and pose matches.
    """
    acc = np.zeros((4, columns.shape[1]), dtype=np.float32)
    for i in range(4):
        acc = (matrix[:, i, None].astype(np.float64) * columns[None, i] + acc).astype(np.float32)
    return acc


def project_depth(points, lidar_s2e, camera_s2e, intrinsics, sizes):
    """Per-cell nearest camera Z. Intrinsics must be at original sensor resolution."""
    if (points.ndim != 2 or points.shape[1] != 3 or lidar_s2e.shape != (4, 4)
            or camera_s2e.shape != (6, 4, 4) or intrinsics.shape != (6, 3, 3)
            or sizes.shape != (6, 2) or np.any(sizes <= 0)):
        raise ValueError('Invalid point cloud, intrinsics, dimensions or extrinsics')
    xyz1 = np.concatenate((points, np.ones((len(points), 1), np.float32)), axis=1)
    ego = _transform(lidar_s2e, xyz1.T)
    depth = np.full((6, 16, 44), np.inf, dtype=np.float32)
    for dst, pose, k, (h, w) in zip(depth, camera_s2e, intrinsics, sizes):
        xyz = _transform(np.linalg.inv(pose), ego).T[:, :3]
        xyz = xyz[(xyz[:, 2] >= 1.) & (xyz[:, 2] < 45.)]
        z = xyz[:, 2]
        # Match PIL's pixel centres in sensor coordinates. Using the already
        # scaled K here would apply the half-pixel shift twice.
        u = (k[0, 0]*xyz[:, 0]/z + k[0, 2] + .5) * (704/int(w))
        v = (k[1, 1]*xyz[:, 1]/z + k[1, 2] + .5) * (256/int(h))
        col = np.floor(u/16).astype(np.int32)
        row = np.floor(v/16).astype(np.int32)
        inside = (col >= 0) & (col < 44) & (row >= 0) & (row < 16)
        np.minimum.at(dst, (row[inside], col[inside]), z[inside])
    depth[~np.isfinite(depth)] = 0.
    return depth


class LidarProjector:
    """Training-only metadata index. No point clouds are retained in memory.

    Use from_infos with the registered dataset for full training. The raw
    metadata constructor also supports the mini fixtures without lidar2ego.
    """

    @staticmethod
    def _entry(path, rotation, translation, intrinsics, sizes):
        k = np.asarray(intrinsics, dtype=np.float32)
        sizes = np.asarray(sizes)
        if k.shape != (6, 3, 3) or sizes.shape != (6, 2) or np.any(sizes <= 0):
            raise ValueError('Invalid camera geometry in training metadata')
        scaled = k.copy()
        factors = np.array([704, 256], np.float64)/sizes[:, ::-1]
        for dst, (sx, sy) in zip(scaled, factors):
            dst[0] *= float(sx)
            dst[1] *= float(sy)
            dst[:2, 2] += (np.array([sx, sy], np.float32)-1.)*.5
        return Path(path).resolve(), _matrix(rotation, translation), k, sizes, scaled

    @classmethod
    def from_infos(cls, infos, sensors, root):
        """Reuse training dataset.data_infos and .sensors without reloading nuScenes."""
        obj = cls.__new__(cls)
        obj.entries = {}
        for info in infos:
            token = info['token']
            if token in obj.entries:
                raise ValueError('Repeated training token')
            records = sensors[token]
            lidar = records['LIDAR_TOP']['filename']
            if not str(info['lidar_path']).replace(chr(92), '/').endswith(lidar):
                raise ValueError('LiDAR metadata belongs to a different sample')
            k = [info['cams'][c]['cam_intrinsic'] for c in CAMERAS]
            sizes = [(records[c]['height'], records[c]['width']) for c in CAMERAS]
            obj.entries[token] = cls._entry(Path(root)/lidar, info['lidar2ego_rotation'],
                                            info['lidar2ego_translation'], k, sizes)
        return obj

    def __init__(self, root, version, tokens):
        root = Path(root)
        meta = root / version
        wanted = set(tokens)
        calibration = {r['token']: r for r in json.loads((meta/'calibrated_sensor.json').read_text())}
        samples = {tok: {} for tok in wanted}
        for row in json.loads((meta/'sample_data.json').read_text()):
            token = row['sample_token']
            if token not in samples or not row['is_key_frame']:
                continue
            channel = Path(row['filename']).parent.name
            if channel not in ('LIDAR_TOP', *CAMERAS):
                continue
            if channel in samples[token]:
                raise ValueError('Duplicate keyframe sensor for '+token)
            samples[token][channel] = row
        self.entries = {}
        for token, channels in samples.items():
            if len(channels) != 7:
                raise ValueError('Missing train calibration for '+token)
            lidar = channels['LIDAR_TOP']
            pose = calibration[lidar['calibrated_sensor_token']]
            cameras = [channels[name] for name in CAMERAS]
            k = np.array([calibration[c['calibrated_sensor_token']]['camera_intrinsic']
                          for c in cameras], dtype=np.float32)
            sizes = np.array([(c['height'], c['width']) for c in cameras])
            self.entries[token] = self._entry(root/lidar['filename'],pose['rotation'],
                                              pose['translation'],k,sizes)

    def frame(self, token, path, k, s2e):
        if token not in self.entries:
            raise ValueError('LiDAR supervision requested outside the indexed split')
        expected, pose, intrinsics, sizes, scaled = self.entries[token]
        if Path(path).resolve() != expected or not np.array_equal(k, scaled):
            raise ValueError('Sensor file or camera order differs from the training token')
        if not expected.stat().st_size or expected.stat().st_size % 20:
            raise ValueError('Expected complete nuScenes XYZIR point records')
        xyz = np.fromfile(expected, dtype=np.float32).reshape(-1, 5)[:, :3]
        return torch.from_numpy(project_depth(xyz, pose, s2e, intrinsics, sizes))


class StudentTargets(NamedTuple):
    gt: torch.Tensor
    mask: torch.Tensor
    lidar_depth: torch.Tensor
    seg_target: Optional[torch.Tensor]
    subcell_target: Optional[torch.Tensor]
    foreground_target: Optional[torch.Tensor] = None


def prepare_targets(batch, projector, device):
    """Keep future occupancy tensors isolated from all image and motion inputs."""
    tokens = _tokens(batch)
    n = len(tokens)
    gt = _tensor(batch, 'gt', (n, 5, 200, 200, 16), torch.uint8)
    mask = _tensor(batch, 'mask', gt.shape, torch.bool)
    paths = batch.get('lidar_path')
    if not isinstance(paths, (tuple, list)) or len(paths) != n:
        raise ValueError('Expected one LiDAR scan for each training observation')
    k = _tensor(batch, 'K', (n, 2, 6, 3, 3), torch.float32)[:, 1].cpu().numpy()
    s2e = _tensor(batch, 's2e', (n, 2, 6, 4, 4), torch.float32)[:, 1].cpu().numpy()
    depth = torch.cat([projector.frame(token, paths[i], k[i], s2e[i])
                       for i, token in enumerate(tokens)])

    def optional(name, h, w, dtype, channels=17):
        if name in batch:
            return _tensor(batch, name, (n, 6, channels, h, w), dtype).flatten(0, 1).to(device)
        return None

    return StudentTargets(gt.to(device), mask.to(device), depth.to(device),
                          optional('seg_target', 16, 44, torch.float32),
                          optional('subcell_target', 32, 88, torch.uint8),
                          optional('foreground_target',16,44,torch.int16,2))
