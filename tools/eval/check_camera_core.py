"""Replay real MMCV batches on modern torch, without importing the legacy CUDA stack.

This checks the exact shared detector core, not the training runner or loader time.
"""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_priorocc_window as window

core = importlib.import_module('_v7_real.priorocc_camera_core')


class RecordedDepth:
    def __init__(self, batch):
        self.depth = dict(zip(batch['token'], batch.pop('lidar_depth').split(6)))
        self.paths = dict(zip(batch['token'], batch['lidar_path']))
        if len(self.depth) != 8:
            raise ValueError('Need eight different training windows')

    def frame(self, token, path, k, s2e):
        if self.paths[token] != path:
            raise ValueError('Misaligned scan and image')
        return self.depth[token]


def load(path):
    data = torch.load(path, weights_only=True, map_location='cpu')
    projector = RecordedDepth(data['train'])
    if set(data['train']['token']) & set(data['test']['token']):
        raise ValueError('Training and test overlap')
    return data, projector


def check_gradients(order, norms, *, initial_factor):
    """A zero-initialized class factor blocks its partner only on update 1."""
    if len(order)!=len(norms) or len(set(order))!=len(order):
        raise ValueError('Gradient checks must name every pathway once')
    for name,value in zip(order,norms):
        dormant = initial_factor and name=='joint_depth_factor'
        if not math.isfinite(value) or (value!=0. if dormant else value<=0.):
            raise ValueError(f'Unexpected gradient for {name} at initialization={initial_factor}: {norms}')


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if args.out.exists():
        raise FileExistsError(args.out)
    data, projector = load(args.batches)
    variant = getattr(args,'variant','Real_v101_assign')
    if variant not in window.bench.SCALE_TEACHER:
        # The recorded batch was produced for v10.1. Remove all offline
        # teacher labels before constructing inputs for the RGB controls.
        data['train'].pop('subcell_target',None)
    if variant in window.bench.FOREGROUND_STUDENTS:
        from tools.eval.foreground_cache import ForegroundTable
        table = ForegroundTable(args.foreground)
        if set(data['test']['token']).intersection(table.index):
            raise ValueError('Foreground cache includes held-out examples')
        data['train']['foreground_target'] = torch.stack([table[k] for k in data['train']['token']])
    model = core.CameraStudentCore(variant, args.backbone).cuda().train()
    model.weights.copy_(data['weights'])
    model.projector = projector
    opt = torch.optim.AdamW(model.parameters(), lr=1.e-5, weight_decay=1.e-4, fused=True)
    order = ['encoder','camera','assignment','future_class','future_geometry']
    if not hasattr(model.spatial,'subcell'):
        order[1:3] = ['prelift_class','joint_class_factor','joint_depth_factor']
        factor = model.spatial.lifter.v_head
        if any(bool(p.detach().count_nonzero()) for p in factor.parameters()):
            raise ValueError('Expected a zero-initialized class factor')
    if hasattr(model.spatial,'calibration'):
        order.append('height_table')
    if hasattr(model.spatial.net,'column'):
        order.append('column_class')

    def step(start):
        opt.zero_grad(set_to_none=True)
        inputs = {k:v[start:start+args.batch] for k,v in data['train'].items()}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        result = model.train_step(inputs)
        if result['num_samples'] != args.batch:
            raise ValueError('Wrong effective batch')
        result['loss'].backward()
        if any(p.grad is None for p in model.parameters()):
            raise ValueError('Disconnected parameters')
        if hasattr(model.spatial,'subcell'):
            spatial = [model.spatial.subcell.labels.weight.grad,
                       model.spatial.subcell.depth.weight.grad]
        else:
            spatial = [model.spatial.lifter.s_vis.weight.grad,
                       model.spatial.lifter.v_head.weight.grad,
                       model.spatial.lifter.u_head.weight.grad]
        grads = [model.encoder.stem[0].weight.grad,*spatial,model.head.routes.grad[1:],
                 model.head.occupancy.routes.grad[1:]]
        if hasattr(model.spatial,'calibration'):
            grads.append(model.spatial.calibration.table.grad)
        if hasattr(model.spatial.net,'column'):
            grads.append(model.spatial.net.column.height.grad)
        norms = [float(g.norm()) for g in grads]
        check_gradients(order,norms,initial_factor=start==0)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        item = dict(inputs=inputs['token'], samples=args.batch, views=12*args.batch,
                    losses=result['log_vars'], gradient_norm=float(norm), gradients=norms,
                    step_s=time.perf_counter()-begin,
                    allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(item, flush=True)
        return item

    first = step(0)
    opt.zero_grad(set_to_none=True)
    with tempfile.TemporaryFile() as f:
        torch.save(dict(weights=model.state_dict(), optimizer=opt.state_dict(),
                        cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), f)
        size = f.tell()
        direct = step(4)
        opt.zero_grad(set_to_none=True)
        ref = [p.detach().cpu() for p in model.parameters()]
        f.seek(0)
        saved = torch.load(f, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu'])
        torch.cuda.set_rng_state(saved['gpu'])
        replay = step(4)
    diff = sum((p.detach().cpu()-q).square().sum().item() for p,q in zip(model.parameters(),ref))
    relative = (diff/sum(q.square().sum().item() for q in ref))**.5
    steps = sorted({int(s['step']) for s in opt.state.values()})
    if (abs(direct['losses']['loss']-replay['losses']['loss'])>1.e-3
            or relative>1.e-5 or steps != [2]):
        raise ValueError(f'Resume mismatch {relative} {steps}')
    model.eval()
    model.projector = None
    predictions = model(return_loss=False, **data['test'])
    assert len(predictions) == 2
    for a,token in zip(predictions, data['test']['token']):
        if (a['sample_token'] != token or a['occ_current'].shape != (200,200,16)
                or a['occ_future'].shape != (4,200,200,16)
                or any(a[k].dtype!='uint8' or a[k].max()>17 for k in ['occ_current','occ_future'])):
            raise ValueError('Invalid cold or warm prediction')
    result = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  input_sha256=hashlib.sha256(args.batches.read_bytes()).hexdigest(),
                  model=model.spatial.variant, checkpoint_bytes=size, train=[first,direct,replay],
                  relative_l2=relative, optimizer_steps=steps, inference=data['test']['token'],
                  gradient_order=order,
                  scope='Single-process replay of recorded MMCV batches. No I/O timing, runner or accuracy.')
    with args.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print('Resume relative L2', relative, 'cold and warm OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',default='Real_v101_assign',
                        choices=('Real_v101_assign','Real_v96_both')+
                                window.bench.HEIGHT_STUDENTS+window.bench.PROXY_STUDENTS+
                                window.bench.GROUND_STUDENTS+window.bench.FOREGROUND_STUDENTS+
                                window.bench.VISUAL_STUDENTS+window.bench.BEAM_STUDENTS)
    parser.add_argument('--foreground',type=Path,default=Path('work_dirs/v121_foreground.npy'))
    parser.add_argument('--batch', type=int, choices=[1,2,4], default=4)
    parser.add_argument('--backbone', type=Path, default=Path('work_dirs/student_backbone.npz'))
    parser.add_argument('--batches', type=Path, default=Path('work_dirs/student_batches.pt'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
