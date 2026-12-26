"""Re-use two historical spatial initializations under identical RGB refinement."""
import json
from pathlib import Path

from tools.eval import train_camera_mini as train


ARMS = dict(mirror=3,mentor=3)
INITIAL = dict(mirror=('v123/mirror','v123/mirror','Real_v96_both'),
               mentor=('v109_geometry','v109_both','Real_v109_both'))
SOURCES = (train.fp,)


class Student(train.ar.core.CameraStudentCore):
    def configure(self,arm,seed):
        if arm not in ARMS:
            raise ValueError('Unknown spatial origin')


def restore(arm,seed,base):
    loc,ref,model = INITIAL[arm]
    name = f'{model}_{seed}'
    ckpt = Path('work_dirs')/loc/(name+'.pth')
    route = Path('experiment_reports')/ref/(name+'.json')
    args = train.b.checkpoint_metadata(ckpt)
    meta = json.loads(route.read_text())
    if (args.get('fold')!=5 or args['epochs']!=6 or model not in args['variants'] or
            args.get('orientation')!=('mirror' if arm=='mirror' else None)
            or meta['sha256']!=train.digest(ckpt) or meta['model']!=model or meta['seed']!=seed
            or meta['seed']!=base['seed'] or meta['train_scenes']!=base['train_scenes']
            or meta['train_anchors']!=206 or meta['ego']!='acceleration' or meta['fold']!=5
            or meta['calibration']!=base['calibration']):
        raise ValueError('Mismatched warm spatial or temporal weights')
    train.fp.PathHead.restore('fixed_flux',meta['routes']['fixed_flux'])
    return ckpt,route,meta
