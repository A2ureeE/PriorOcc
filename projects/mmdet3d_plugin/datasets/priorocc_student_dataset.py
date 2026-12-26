"""Two-frame RGB student with causal odometry and train-only 3D/4D targets."""
import json
from pathlib import Path

import numpy as np
import torch
from mmdet3d.datasets.builder import DATASETS

from .nuscenes_4d_forecast_dataset import NuScenes4DOccForecastDataset
from .priorocc_student_window import index_sensors, load_rgb, load_segmentation, student_window


HORIZONS = (.5, 1., 1.5, 2.)
GRID_SHAPE = (200, 200, 16)


def _occupancy(folder, token, root):
    """Map the Occ3D folder to the local mount and verify its sample ID."""
    path = Path(folder)
    if path.name != token:
        raise ValueError(f'Wrong occupancy target for {token}: {path}')
    if path.parent.parent.name == 'gts':
        path = root / 'gts' / path.parent.name / token
    elif not path.is_absolute() and not (path / 'labels.npz').is_file():
        path = root / path
    with np.load(path / 'labels.npz', allow_pickle=False) as data:
        gt, mask = data['semantics'], data['mask_camera'].astype(bool, copy=False)
    if (gt.shape != GRID_SHAPE or mask.shape != GRID_SHAPE or gt.dtype.kind not in 'iu'
            or ((gt >= 18) & mask).any() or ((gt < 0) & mask).any()):
        raise ValueError(f'Invalid camera-visible occupancy labels for {token}')
    return gt, mask


def _targets(infos, index, root):
    info = infos[index]
    fc = info.get('forecast')
    if (not fc or tuple(fc.get('horizons_sec', ())) != HORIZONS
            or len(fc.get('future_occ_paths', ())) != 4 or index < 2 or index + 4 >= len(infos)):
        raise ValueError(f'Expected a complete 3+4 training window at {info["token"]}')
    clip = infos[index-2:index+5]
    tokens = [row['token'] for row in clip]
    if (len(set(tokens)) != 7 or any(row['scene_token'] != info['scene_token'] for row in clip)
            or list(fc['history_tokens']) != tokens[:3] or list(fc['future_tokens']) != tokens[3:]):
        raise ValueError(f'Forecast token/scene mismatch at {info["token"]}')
    gt = np.empty((5, *GRID_SHAPE), dtype=np.uint8)
    mask = np.empty_like(gt, dtype=bool)
    for k, folder in enumerate([info['occ_path'], *fc['future_occ_paths']]):
        gt[k], mask[k] = _occupancy(folder, tokens[k+2], root)
    return torch.from_numpy(gt), torch.from_numpy(mask)


def _check_prior(prior_usage, use_prior_layout):
    if prior_usage not in ('none', 'supervise', 'prior', 'both','subcell'):
        raise ValueError('Expected none, supervise, prior, both or subcell')
    if use_prior_layout and prior_usage not in ('prior', 'both'):
        raise ValueError('use_prior_layout requires prior_usage=prior or both')


def load_prior(paths, root, *, use_prior_layout=False):
    """Return per-view class probabilities, optionally followed by q*dx and q*dy."""
    values = [load_segmentation(root / 'seg_2d_labels' / Path(p).relative_to(root).with_suffix('.png'),
                                with_layout=use_prior_layout) for p in paths]
    if use_prior_layout:
        values, offsets = zip(*values)
    q = np.stack(values).astype(np.float32)
    q[:, 8:10] = 0.
    q = torch.from_numpy(q / q.sum(1, keepdims=True).clip(min=1.e-8))
    if not use_prior_layout:
        return q
    layout = torch.from_numpy(np.stack(offsets)).permute(0, 3, 4, 1, 2).float()
    return torch.cat([q, (layout * q[:, None]).flatten(1, 2)], 1)


def load_subcells(paths, root):
    """Training-only counts for each 8 by 8 region of the six RGB frames."""
    from PIL import Image
    views = []
    for path in paths:
        label = root/'seg_2d_labels'/Path(path).relative_to(root).with_suffix('.png')
        with Image.open(label) as im:
            if im.mode not in ('L','P'):
                raise ValueError('Expected camera label IDs')
            y = np.asarray(im.resize((704,256),Image.NEAREST))
        if ((y>=17)&(y!=255)).any():
            raise ValueError('Invalid segmentation label')
        # Independent count implementation. Preserve ignored pixels and
        # class IDs; filtering of legacy IDs happens in the training loss.
        y = y.reshape(32,8,88,8)
        views.append(np.stack([(y==c).sum((1,3),dtype=np.uint8) for c in range(17)]))
    if len(views)!=6:
        raise ValueError('Expected six camera poses')
    return torch.from_numpy(np.stack(views))


def student_sample(infos, index, sensors, data_root, *, training=False, prior_usage='none',
                   use_prior_layout=False):
    """One collatable sample at an index in the *unfiltered* chronology.

    Images are uint8 [previous/current, camera, H, W, RGB]. Pose gaps are in
    seconds, oldest first. Treat image_valid[0] == False as missing history.
    GT and camera masks are [current, +.5, +1, +1.5, +2] x X x Y x Z.
    Optional legacy SegFormer histograms are filtered before use. Only
    direct fusion needs the previous frame. Supervision is always the
    current 17-class histogram, including when fusion uses all 51 channels.
    The subcell mode provides current uint8 counts at twice the resolution.
    """
    _check_prior(prior_usage, use_prior_layout)
    root = Path(data_root)
    window = student_window(infos, index, sensors, data_root=root)
    fields = ('K', 's2e', 'prev2cur', 'gaps', 'image_valid')
    sample = {key: torch.from_numpy(window[key]) for key in fields}
    sample.update(rgb=torch.from_numpy(load_rgb(window)), token=window['token'])
    live = prior_usage in ('prior', 'both')
    target = training and prior_usage in ('supervise', 'both')
    if live or target:
        current = load_prior(window['paths'][1], root, use_prior_layout=use_prior_layout)
        if target:
            sample['seg_target'] = current[:, :17]
        if live:
            previous = (load_prior(window['paths'][0], root, use_prior_layout=use_prior_layout)
                        if window['image_valid'][0] else torch.zeros_like(current))
            sample['seg_input'] = torch.stack([previous, current])
    if training:
        if prior_usage=='subcell':
            sample['subcell_target'] = load_subcells(window['paths'][1],root)
        sample['gt'], sample['mask'] = _targets(infos, index, root)
        if sensors is None:  # infos enriched with lidar_timestamp and camera sizes
            sample['lidar_path'] = str(infos[index]['lidar_path'])
        else:
            file = sensors[window['token']]['LIDAR_TOP']['filename']
            sample['lidar_path'] = str(root / file)
    return sample


@DATASETS.register_module()
class PriorOccStudentDataset(NuScenes4DOccForecastDataset):
    """Read BEVDet *_forecast_2s.pkl using the student's RGB-only preprocessing.

    Pass a prebuilt index_sensors(sample_data_rows) as sensors to share the
    metadata between train and validation. With sensors=None the dataset
    reads data_root/<metadata.version>/sample_data.json once at construction.

    Use mmcv_collate=True with MMDetection's loader and MMDataParallel.
    Its recursive collator treats bare strings as sequences; DataContainer
    preserves the token and file path as CPU strings through scatter. Keep
    the default for a plain torch.utils.data.DataLoader.
    """
    def __init__(self, ann_file, data_root, test_mode=False, pipeline=None,
                 sensors=None, prior_usage='none', use_prior_layout=False, mmcv_collate=False,
                 foreground_cache=None, **kwargs):
        _check_prior(prior_usage, use_prior_layout)
        self.foreground = None
        if foreground_cache is not None:
            if test_mode or prior_usage!='none':
                raise ValueError('Foreground cache is exclusive to RGB training')
            from tools.eval.foreground_cache import ForegroundTable
            from .priorocc_student_window import CAM_ORDER
            self.foreground = ForegroundTable(foreground_cache,order=CAM_ORDER)
        self.prior_usage = prior_usage
        self.use_prior_layout = use_prior_layout
        self.mmcv_collate = mmcv_collate
        if pipeline:
            raise ValueError('Student RGB calibration requires an empty external pipeline')
        kwargs.setdefault('modality', dict(use_camera=True, use_lidar=False, use_radar=False,
                                           use_map=False, use_external=False))
        kwargs['filter_empty_gt'] = False
        kwargs['use_forecast_history'] = True
        kwargs['filter_invalid_forecast'] = not test_mode
        # Never consult forecast fields to select or construct an inference sample.
        kwargs['expected_horizons'] = None if test_mode else HORIZONS
        super().__init__(ann_file=str(ann_file), data_root=str(data_root), pipeline=[],
                         test_mode=test_mode, **kwargs)
        # The base class captures this insertion-ordered map before filtering
        # training rows. Its keys have the timestamp order of the annotation file.
        self.window_infos = list(self._frames.values())
        positions = {row['token']: i for i, row in enumerate(self.window_infos)}
        self.anchor_indices = tuple(positions[row['token']] for row in self.data_infos)
        if self.foreground is not None and any(
                row['token'] not in self.foreground.index for row in self.data_infos):
            raise ValueError('Missing teacher target for one or more training windows')
        if (len(set(self.anchor_indices)) != len(self.data_infos)
                or (test_mode and len(self.window_infos) != len(self.data_infos))):
            raise ValueError('Duplicate frame token in student data')
        if sensors is None:
            path = Path(data_root) / self.metadata['version'] / 'sample_data.json'
            with path.open(encoding='utf-8') as f:
                sensors = index_sensors(json.load(f))
        self.sensors = sensors

    def __getitem__(self, index):
        item = student_sample(self.window_infos, self.anchor_indices[index],
                              self.sensors, self.data_root, training=not self.test_mode,
                              prior_usage=self.prior_usage, use_prior_layout=self.use_prior_layout)
        if self.foreground is not None:
            item['foreground_target'] = self.foreground[item['token']]
        if self.mmcv_collate:
            from mmcv.parallel import DataContainer
            for name in ('token', 'lidar_path'):
                if name in item:
                    item[name] = DataContainer(item[name], cpu_only=True)
        return item

    def evaluate(self, occ_results, runner=None, show_dir=None, **kwargs):
        # The base evaluator's joint metric uses every frame for 3D and
        # independently selects valid 3+4 anchors only for future horizons.
        kwargs.setdefault('metric', 'joint_fixed17')
        return super().evaluate(occ_results, runner=runner, show_dir=show_dir, **kwargs)
