"""Compare training-only M1 signals with the unmodified v150 reflect student."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools.eval import assignment_v214 as transfer, protocol_v150 as views
from tools.eval import camera_v196 as cam, reference_v207 as source

ARMS = dict.fromkeys(transfer.MODES, views.ARMS['reflect'])
PROTOCOL = 'student_marginals_and_teacher_log_cross_ratios'
b, ar = views.train.b, views.train.ar
SOURCES = (transfer, views, *views.SOURCES, b.surface, b.pv7, b.pv6, cam, source)
ROOT = Path('work_dirs/v214_teacher')
REPORT = Path('experiment_reports/v214_teacher.json')
CHECKPOINT = '99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b'
SHAPE = (206, 200, 200, 16, 18)


def attach(data, pack):
    """Train only. The student's actual retained XYZ may use any matched camera grid."""
    if (data.split != 'train' or data.foreground is not None or hasattr(data, 'teacher214')
            or getattr(data, 'teacher_sha256', None) is not None):
        raise ValueError('Expected plain RGB training windows')
    tr, test = b.scene_split(pack['scenes'], 5)
    ids = list(data.ids)
    tokens = [data.rows[i]['token'] for i in ids]
    if (len(set(ids)) != len(ids) or len(ids) != 206 or not set(ids) <= set(tr) or set(ids) & set(test)
            or tokens != [Path(pack['gt_paths'][i]).parent.name for i in ids]
            or len(set(tokens)) != len(tokens) or set(tokens) != set(data.depth)):
        raise ValueError('Only the original six training scenes and current anchors are eligible')
    meta = json.loads((ROOT/'manifest.json').read_text())
    teacher = cam.read_meta()['train']
    expected = dict(mode='public', split='train', ids=ids, tokens=tokens, checkpoint=CHECKPOINT,
                    shape=list(SHAPE), dtype='float16', order='XYZC', value='logits_minus_voxel_max',
                    windows=ar.digest(ar.MANIFEST), reference=ar.digest(Path(source.__file__)),
                    raster=teacher['hashes']['image_cubic'],
                    code=ar.digest(Path(__file__).with_name('export_teacher_v214.py')))
    if (meta != json.loads(REPORT.read_text()) or teacher['anchors'] != tokens
            or any(meta.get(k) != v for k, v in expected.items())
            or ar.digest(ROOT/'public.npy') != meta.get('sha256')):
        raise ValueError('Unverified M1 archive or camera correspondence')
    table = np.load(ROOT/'public.npy', mmap_mode='c', allow_pickle=False)
    data.teacher214 = transfer.Archive(torch.from_numpy(table), tokens)
    data.teacher_sha256 = meta['sha256']


def check(model):
    if (not model.use_history or model.spatial.variant != views.train.BASE_MODEL
            or model.temporal_objective != 'independent' or model.spatial.requires_prior
            or getattr(model.spatial, 'live_transform', None) is not None):
        raise ValueError('Expected the original camera, history and lifting paths')


class Student(views.Student):
    def configure(self, arm, seed):
        check(self)
        if (arm not in ARMS or self.projector is None or self.projector.split != 'train'
                or not isinstance(getattr(self.projector, 'teacher214', None), transfer.Archive)):
            raise ValueError('Unverified assignment experiment')
        super().configure('reflect', seed)
        self.assignment_arm = arm
        self.assignment_stats = None

    def _frame(self, frame, train):
        if not train:
            return super()._frame(frame, False)
        check(self)
        if not self.training or self.active_mask is None:
            raise ValueError('Expected an individual reflect step')
        capture = transfer.Capture()
        self.spatial.live_transform = capture
        try:
            y, dp, aux, rest = super()._frame(frame, True)
        finally:
            del self.spatial.live_transform
        if capture.sites is None:
            raise ValueError('Missing current image support')
        aux['sites214'] = capture.sites
        return y, dp, aux, rest

    def _losses(self, inputs, t, y, dp, aux, previous):
        sites = aux.pop('sites214')
        losses = super()._losses(inputs, t, y, dp, aux, previous)
        teacher, slot = self.projector.teacher214.lookup(inputs.tokens, sites)
        value, self.assignment_stats = transfer.loss(sites, aux['joint'], y, teacher, slot,
                                                      self.assignment_arm)
        return dict(losses, loss_distill=value)

    def train_step(self, data, optimizer=None, **kwargs):
        if getattr(self, 'assignment_arm', None) not in ARMS or self.assignment_stats is not None:
            raise ValueError('Incomplete previous step or missing training mode')
        try:
            result = super().train_step(data, optimizer, **kwargs)
            values = torch.stack(list(self.assignment_stats.values())).detach().cpu().tolist()
            result['log_vars'].update(zip(self.assignment_stats, values))
            result['log_vars']['v214_arm_'+self.assignment_arm] = 1.
            return result
        finally:
            self.assignment_stats = None


def validate(model, meta, experiment, protocol):
    """Validate serialized audit markers with no file access, including no teacher."""
    check(model)
    details = meta.get('details') or {}
    rows, arm, sha = meta.get('training') or (), meta.get('mode'), meta.get('teacher')
    if (model.projector is not None or arm not in ARMS or meta.get('epochs') != len(rows)
            or len(rows) != ARMS[arm] or meta.get('model') != views.train.BASE_MODEL
            or not meta.get('use_history') or meta.get('temporal_objective') != 'independent'
            or details.get('experiment') != experiment or details.get('protocol') != protocol
            or details.get('teacher_sha256') != sha or not isinstance(sha, str)
            or len(sha) != 64 or set(sha)-set('0123456789abcdef')):
        raise ValueError('Unverified assignment checkpoint')
    for i, row in enumerate(rows, 1):
        if (row.get('epoch') != i or row.get('v214_arm_'+arm) != 1.
                or sum(k.startswith('v214_arm_') for k in row) != 1
                or not all(math.isfinite(row.get(k, 0.)) and row.get(k, 0.) > 0.
                           for k in ('loss_distill', 'loss_pair', 'loss_visible', 'loss_depth',
                                     'loss_temporal', 'v214_sites', 'v214_gate', 'v214_moved'))
                or not 0. <= row.get('v214_row_error', -1.) < 1.e-5
                or not 0. <= row.get('v214_repair', -1.) < 1.
                or not 0. <= row.get('v214_max_shift', -1.) <= 1.00001
                or (arm in ('paired', 'flat') and row['v214_max_shift'] > 1.e-5)):
            raise ValueError('Broken assignment marker or supervision')


def restore(model, meta):
    validate(model, meta, 'v214', PROTOCOL)
