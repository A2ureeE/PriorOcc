"""Nonuniform, calibration-conditioned camera rasters with a fixed 16 x 44 prior."""
from pathlib import Path
from tools.eval import student_v200 as student

Student,frames = student.Student,student.frames
ar,b = frames.ar,student.b
ARMS = dict.fromkeys(('principal_bgr','horizon_bgr','below_bgr','bands_bgr','below_rgb','bands_rgb'),6)
PROTOCOL = 'angular_prior_six_views'
SOURCES = (student,frames,frames.rays,frames.rays.base,student.views,*student.views.SOURCES,
           b.pv6,b.pv7,b.surface)
COMPARISONS = tuple(Path('experiment_reports/v196')/v for v in
                    ('swapped','bottom_rgb','bottom_bgr','center_bgr','cubic_bgr'))


def verify_inputs():
    _,sha = frames.files(verify=True)
    return dict(frames=sha)


def identity(arm,sources):
    if arm not in ARMS or set(sources)!={'frames'}:
        raise ValueError('Unknown angular prior trial')
    grid,channels = arm.split('_')
    return dict(grid=grid,channels=channels,interpolation='linear',angular_sha=sources['frames'])


def windows(pack,split,arm,sources):
    item = identity(arm,sources)
    inputs = frames.Windows(pack,split,item['grid'],item['channels']=='bgr',verify=False)
    if inputs.input_sha!=item['angular_sha']:
        raise ValueError('Registration changed')
    return inputs


def restore(model,meta):
    arm = meta.get('mode')
    details = meta.get('details') or {}
    rows = meta.get('training') or ()
    sources = dict(frames=ar.digest(frames.CACHE/'inputs.json'))
    if (arm not in ARMS or details.get('experiment')!='v200' or details.get('protocol')!=PROTOCOL
            or meta.get('model')!=student.views.train.BASE_MODEL or model.projector is not None
            or not meta.get('use_history') or meta.get('teacher') is not None
            or meta.get('temporal_objective')!='independent' or details.get('inputs')!=sources
            or meta.get('epochs')!=len(rows) or len(rows)!=ARMS[arm]
            or any(details.get(k)!=v for k,v in identity(arm,sources).items())
            or any(row.get('epoch')!=i or row.get('raster_'+arm)!=1. for i,row in enumerate(rows,1))):
        raise ValueError('Unmatched angular experiment')
    model.configure(arm,meta['seed'])
