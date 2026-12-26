"""Causal metadata adapter for the RGB-only PriorOcc student.

Pass the complete chronological infos, before filtering forecast anchors.
BEVDet stores the LIDAR_TOP ego pose but uses the *sample* timestamp and
normally omits camera image sizes. Build index_sensors once from the matching
nuScenes sample_data.json, or enrich each info with lidar_timestamp (us)
and each camera with height and width. No MMDetection or Torch dependency.
"""
from operator import index as as_index
from pathlib import Path

import numpy as np


CAM_ORDER = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
IMG_H, IMG_W = 256, 704


def index_sensors(rows):
    """Index keyframe metadata by sample and channel. Does not read sensor files."""
    result = {}
    for row in rows:
        if not row['is_key_frame']:
            continue
        filename = row['filename'].replace(chr(92), '/')
        channel = Path(filename).parent.name
        if channel not in (*CAM_ORDER, 'LIDAR_TOP'):
            continue
        sample = row['sample_token']
        sensors = result.setdefault(sample, {})
        if channel in sensors:
            raise ValueError(f'Duplicate keyframe {sample}/{channel} in sample_data.json')
        sensors[channel] = dict(filename=filename, token=row['token'], timestamp=row['timestamp'],
                                height=row.get('height'), width=row.get('width'))
    return result


def _required(row, key, where):
    if key not in row or row[key] is None:
        raise ValueError(f'Missing {key} in {where}')
    return row[key]


def _measurement(sensors, token, channel, path):
    if sensors is None:
        return None
    record = sensors.get(token, {}).get(channel)
    if record is None:
        raise ValueError(f'Missing {token}/{channel} keyframe in sample_data.json')
    if path is not None and not str(path).replace(chr(92), '/').endswith(record['filename']):
        raise ValueError(f'Wrong sensor path for {token}/{channel}')
    return record


def _pose(row, prefix, where):
    """nuScenes quaternion is (w,x,y,z). Preserve the cache's FP32 rotations."""
    q = np.asarray(_required(row, prefix + '_rotation', where), dtype=np.float64)
    t = np.asarray(_required(row, prefix + '_translation', where), dtype=np.float64)
    if (q.shape != (4,) or not np.isclose(q @ q, 1., atol=1.e-4)
            or t.shape != (3,) or not np.isfinite(t).all()):
        raise ValueError(f'Invalid {prefix} pose for {where}')
    w, x, y, z = q.tolist()
    r = np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]], dtype=np.float32)
    return r, t


def _matrix(pose):
    m = np.eye(4, dtype=np.float32)
    m[:3, :3], m[:3, 3] = pose
    return m


def _lidar(info, sensors):
    token = _required(info, 'token', 'BEVDet info')
    record = _measurement(sensors, token, 'LIDAR_TOP', info.get('lidar_path'))
    if record is None:
        time = _required(info, 'lidar_timestamp', f'{token}; supply index_sensors(sample_data.json)')
    else:
        time = record['timestamp']
        if info.get('lidar_timestamp', time) != time:
            raise ValueError(f'Mismatched lidar_timestamp for {token}')
    if not isinstance(time, (int, np.integer)) or time < 0:
        raise ValueError(f'Expected LIDAR_TOP timestamp in integer microseconds for {token}')
    return _pose(info, 'ego2global', token), int(time)


def _resize_K(cam, height, width, where):
    k = np.array(_required(cam, 'cam_intrinsic', where), dtype=np.float32, copy=True)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0., 0., 1.])):
        raise ValueError(f'Invalid camera intrinsics for {where}')
    k[0] *= IMG_W / width
    k[1] *= IMG_H / height
    # PIL maps pixel centers to (pixel + .5) * scale - .5.
    scale = np.array([IMG_W / width, IMG_H / height], dtype=np.float32)
    k[:2, 2] += (scale - 1.) * .5
    return k


def _views(info, reference, sensors, data_root):
    token = info['token']
    cameras = _required(info, 'cams', token)
    rot, translation = reference
    inv = rot.astype(np.float64).T
    views, intrinsics, paths, sizes = [], [], [], []
    for channel in CAM_ORDER:
        where = f'{token}/{channel}'
        cam = _required(cameras, channel, token)
        path = _required(cam, 'data_path', where)
        record = _measurement(sensors, token, channel, path)
        if record is not None:
            if (cam.get('sample_data_token', record['token']) != record['token']
                    or cam.get('timestamp', record['timestamp']) != record['timestamp']):
                raise ValueError(f'Wrong camera keyframe for {where}')
            if data_root is not None:
                path = Path(data_root) / record['filename']
        dims = record if record is not None else cam
        size = (dims.get('height'), dims.get('width'))
        if not all(isinstance(x, (int, np.integer)) and x > 0 for x in size):
            raise ValueError(f'Missing valid height/width for {where}; supply index_sensors(sample_data.json)')
        camera_rot, camera_t = _pose(cam, 'ego2global', where)
        to_lidar_time = np.eye(4)
        to_lidar_time[:3, :3] = inv @ camera_rot.astype(np.float64)
        # Subtract the large map coordinates in FP64 before conversion.
        to_lidar_time[:3, 3] = inv @ (camera_t - translation)
        camera_to_ego = _matrix(_pose(cam, 'sensor2ego', where))
        views.append((to_lidar_time @ camera_to_ego).astype(np.float32))
        intrinsics.append(_resize_K(cam, *size, where))
        paths.append(str(path))
        sizes.append(size)
    return np.stack(views), np.stack(intrinsics), tuple(paths), np.array(sizes, dtype=np.int32)


def student_window(infos, index, sensors=None, *, data_root=None):
    """Return a fixed-shape window ending at infos[index], without looking ahead.

    s2e [2,6,4,4], K [2,6,3,3], paths and src_hw are previous then current.
    Each frame's six cameras map into its *own* LiDAR-time ego axes.
    prev2cur [2,4,4] and gaps [2] (seconds) are oldest first, right aligned.
    history_length counts valid pose increments (0, 1 or 2). Missing poses
    use identity/zero. Ignore previous-frame predictions when image_valid[0]
    is false. data_root optionally relocates sample_data.json image paths.
    """
    index = as_index(index)
    if not 0 <= index < len(infos):
        raise IndexError('Student anchor is outside the supplied infos')
    anchor = infos[index]
    scene = _required(anchor, 'scene_token', 'BEVDet info')
    frames = [anchor]
    for back in (1, 2):
        if index < back:
            break
        old = infos[index - back]
        if _required(old, 'scene_token', 'BEVDet info') != scene:
            break
        if 'prev' in frames[-1] and frames[-1]['prev'] != old['token']:
            raise ValueError('Broken sample link; use unfiltered chronological infos')
        frames.append(old)
    if len({r['token'] for r in frames}) != len(frames):
        raise ValueError('Repeated frame token in history')
    poses, stamps = zip(*(_lidar(frame, sensors) for frame in frames))
    length = len(frames) - 1
    prev2cur = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    gaps = np.zeros(2, dtype=np.float64)
    for j in range(length):
        if not 200000 <= stamps[j] - stamps[j+1] <= 800000:
            raise ValueError('Invalid 2 Hz LiDAR keyframe gap; check order and unfiltered history')
        # Subtract map coordinates before rounding, as for the camera views.
        # Inverting an FP32 pose containing a kilometre-scale translation
        # produced different sub-millimetre offsets in the two data runtimes.
        inverse = poses[j][0].astype(np.float64).T
        prev2cur[1-j,:3,:3] = inverse @ poses[j+1][0].astype(np.float64)
        prev2cur[1-j,:3,3] = inverse @ (poses[j+1][1]-poses[j][1])
        gaps[1-j] = stamps[j] / 1.e6 - stamps[j+1] / 1.e6
    s2e = np.tile(np.eye(4, dtype=np.float32), (2, 6, 1, 1))
    K = np.tile(np.eye(3, dtype=np.float32), (2, 6, 1, 1))
    paths = [('',) * 6, ('',) * 6]
    sizes = np.zeros((2, 6, 2), dtype=np.int32)
    for j, frame in enumerate(frames[:2]):
        s2e[1-j], K[1-j], paths[1-j], sizes[1-j] = _views(frame, poses[j], sensors, data_root)
    return dict(token=anchor['token'], scene_token=scene, history_length=length,
                image_valid=np.array([length > 0, True]), s2e=s2e, K=K, paths=tuple(paths),
                src_hw=sizes, prev2cur=prev2cur, gaps=gaps)


def load_rgb(window):
    """Decode uint8 [2,6,256,704,3] RGB exactly as in the feature cache."""
    from PIL import Image

    result = np.zeros((2, 6, IMG_H, IMG_W, 3), dtype=np.uint8)
    for j, valid in enumerate(window['image_valid']):
        if not valid:
            continue
        for c, path in enumerate(window['paths'][j]):
            with Image.open(path) as image:
                if image.size[::-1] != tuple(window['src_hw'][j, c]):
                    raise ValueError(f'Image size differs from sensor calibration for {path}')
                result[j, c] = np.asarray(image.convert('RGB').resize((IMG_W, IMG_H), Image.BILINEAR))
    return result


def load_segmentation(path, *, with_layout=False):
    """Pool a nuScenes-ID PNG exactly as mini_aligned.pt, without dense one-hot.

    Returns the original 17-class FP16 histogram before legacy mapping filters.
    The caller selects that mapping based on the provenance of the PNG.
    """
    from PIL import Image
    with Image.open(path) as im:
        if im.mode not in ('L', 'P'):
            raise ValueError('Expected one integer label per pixel')
        labels = np.asarray(im.resize((IMG_W, IMG_H), Image.NEAREST))
    cells = labels.reshape(16, 16, 44, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    if ((cells >= 17) & (cells != 255)).any():
        raise ValueError('Expected nuScenes IDs 0..16 or ignore=255')
    ids = np.minimum(cells, 17) + np.arange(len(cells), dtype=np.int32)[:, None] * 18
    counts = np.bincount(ids.ravel(), minlength=len(cells)*18).reshape(-1, 18)[:, :17]
    counts = counts.astype(np.float32)
    support = counts.sum(1, keepdims=True)
    hist = np.divide(counts, support, out=np.zeros_like(counts), where=support > 2)
    q = hist.reshape(16, 44, 17).transpose(2, 0, 1).astype(np.float16)
    if not with_layout:
        return q

    # Mean subpixel displacement relative to the centre of valid mapped
    # evidence in this feature cell. Ignore sky and false legacy cone/trailer.
    valid_counts = counts.copy()
    valid_counts[:, 8:10] = 0.
    denom = valid_counts.sum(1, keepdims=True).clip(min=1.)
    coords = (np.arange(16, dtype=np.float32) - 7.5) / 16.
    offsets = []
    for x in (np.tile(coords, 16), np.repeat(coords, 16)):
        total = np.bincount(ids.ravel(), weights=np.tile(x, len(cells)),
                            minlength=len(cells)*18).reshape(-1, 18)[:, :17]
        total[:, 8:10] = 0.
        centre = total.sum(1, keepdims=True) / denom
        delta = np.where(valid_counts > 0, total / valid_counts.clip(min=1.) - centre, 0.)
        offsets.append(delta.reshape(16, 44, 17))
    return q, np.stack(offsets, axis=2).astype(np.float16)
