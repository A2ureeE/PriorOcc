"""Registered full training and inference inputs for the stronger v196 comparator."""
from pathlib import Path
from tools.eval import camera_v196 as camera, train_v196 as run

RASTER = 'cubic_bgr'
CONTROL = Path('experiment_reports/v196')/RASTER
COMPARISONS = (CONTROL,CONTROL.with_name('bottom_bgr'))
SOURCES = (camera,run)
ar = camera.ar


def verify_inputs():
    meta = camera.read_meta()
    for name in ('train','test'):
        for key in (('image_cubic','range_cubic') if name=='train' else ('image_cubic',)):
            if ar.digest(camera.CACHE/(name+'_'+key+'.npy'))!=meta[name]['hashes'][key]:
                raise ValueError('Mismatched reference image or range returns')
    return dict(raster=ar.digest(camera.CACHE/'inputs.json'),
                control=ar.digest(CONTROL/'counts.csv.gz'))


def identity(sources):
    return dict(grid='cubic',channels='BGR',interpolation='cubic',crop_top=140,
                alternate_inputs=sources['raster'],control_counts=sources['control'])


def check_metadata(meta):
    details = meta.get('details') or {}
    if (details.get('alternate_inputs')!=ar.digest(camera.CACHE/'inputs.json')
            or details.get('control_counts')!=ar.digest(CONTROL/'counts.csv.gz')
            or any(details.get(k)!=v for k,v in identity(details['inputs']).items())):
        raise ValueError('Unmatched reference or preprocess')


def windows(pack,split,arm,sources):
    data = camera.Windows(pack,split,RASTER,verify=False)
    run.check_inputs(data,pack,split,RASTER,sources['raster'])
    if not data.reverse or data.grid!='cubic':
        raise ValueError('Wrong optical preprocessing')
    data.policy = arm
    return data
