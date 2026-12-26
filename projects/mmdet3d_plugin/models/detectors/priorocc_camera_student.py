"""Register the shared training and prediction code in MMDetection3D."""
from pathlib import Path

import numpy as np
import torch
from mmdet3d.models import DETECTORS

from ..model_utils.priorocc_camera_core import CameraStudentCore
from ..model_utils.priorocc_student_inputs import LidarProjector


@DETECTORS.register_module()
class PriorOccCameraStudent(CameraStudentCore):
    def set_training_data(self, dataset):
        from ...datasets.priorocc_student_dataset import _occupancy
        if dataset.test_mode:
            raise ValueError('Expected training data')
        self.projector = LidarProjector.from_infos(dataset.data_infos, dataset.sensors, dataset.data_root)
        counts = np.zeros(18, dtype=np.float64)
        for row in dataset.window_infos:
            gt, mask = _occupancy(row['occ_path'], row['token'], Path(dataset.data_root))
            counts += np.bincount(gt[mask], minlength=18)
        occupied = torch.from_numpy(counts[:-1])
        freq = (occupied.mean()/occupied.clamp_min(1)).pow(1/3).clamp(.6, 3.)
        freq *= occupied.sum() / (occupied * freq).sum().clamp_min(1e-8)
        self.weights[:-1].copy_(freq)
