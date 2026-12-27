"""Export a small, label-free readout for the current architecture diagram.

No camera pixels, private paths, masks or annotation payloads are exported.
The representative example is always the first valid four-step window.
"""
from argparse import ArgumentParser
import base64
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_trained_camera as live, rgb_archive as ar
from tools.eval.tables_v173 import CAMERAS


def top(volume):
    if volume.shape!=(200,200,16) or volume.dtype!=np.uint8 or volume.max()>17:
        raise ValueError('Expected uint8 XYZ labels')
    # Standard orientation: front (+X) upwards and left (+Y) towards the left.
    hit = (volume!=17)[:,:,::-1].argmax(-1)
    return np.take_along_axis(volume,(15-hit)[:,:,None],axis=2)[:,:,0][::-1,::-1].copy()


def pack(array):
    buf = bytearray()
    for value,group in itertools.groupby(array.flat):
        count = sum(1 for _ in group)
        while count>255:
            buf.extend((255,int(value)))
            count -= 255
        buf.extend((count,int(value)))
    flat = np.frombuffer(buf,dtype=np.uint8)
    np.testing.assert_array_equal(np.repeat(flat[1::2],flat[::2]),array.ravel())
    return base64.b64encode(buf).decode('ascii')


@torch.inference_mode()
def capture(out,cubic=False):
    torch.set_num_threads(1)
    file = Path('work_dirs/v196_finetune/cubic_bgr/student_0.pt' if cubic else
                'work_dirs/v150_finetune/reflect/student_0.pt')
    meta = json.loads(file.with_suffix('.json').read_text())
    pack0 = ar.b.input_cache(ar.BASE,mmap=True)
    if cubic:
        from tools.eval import train_causal_camera as driver, camera_v196 as cam
        model = driver.restore(file,meta)
        split = cam.Windows(pack0,'test','cubic_bgr')
    else:
        model = live.load_core(file,meta)
        split = ar.Windows(pack0,'test')
    if not model.use_history or meta['mode']!=('cubic_bgr' if cubic else 'reflect') or model.projector is not None:
        raise ValueError('Expected the deployed two-frame RGB model')
    position = min(split.anchors)
    data = split.batch([split.ids[position]])
    if set(data)!=ar.adapter.INPUT_KEYS or not data['image_valid'].all():
        raise ValueError('Only causal six-view pairs allowed')
    maps = []
    marginal = model.spatial.lifter.forward_marginal
    def save(*args,**kwargs):
        values = marginal(*args,**kwargs)
        maps.append(values[1].detach().argmax(1).byte().cpu().numpy())
        return values
    model.spatial.lifter.forward_marginal = save
    row, = model(return_loss=False,**data)
    if row['sample_token']!=data['token'][0] or np.shape(maps)!=(2,6,16,44):
        raise ValueError('Missing history or wrong frame')
    labels = np.concatenate([row['occ_current'][None],row['occ_future']])
    result = dict(checkpoint=meta['sha256'],seed=meta['seed'],position=position,
                  torch=str(torch.__version__),device='cpu',scene=split.scenes[position],
                  token=row['sample_token'],cameras=CAMERAS,
                  prior=[pack(m) for m in maps[-1]],top=[pack(top(v)) for v in labels],
                  labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
    if len(result['top'])!=5 or result['top'][0]==result['top'][-1]:
        raise ValueError('Incomplete or constant demonstration')
    data = json.dumps(result,allow_nan=False,separators=(',',':'))
    with out.open('x') as f:
        target = 'prioroccCubic' if cubic else 'prioroccSnapshot'
        f.write('window.'+target+' = '+data+';\n')
    print(result['scene'],position,result['labels_sha256'],len(data))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cubic',action='store_true')
    args = p.parse_args()
    capture(args.out,args.cubic)
