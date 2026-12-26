"""Rebuild frozen RGB features independently of any segmentation files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_priorocc_v7_images as rgb


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    records = rgb.source.build_index()
    pack = torch.load(args.geometry, map_location='cpu', weights_only=True)
    if 'segs' in pack or 'feats' in pack or pack['gt_paths'] != [r['gt_path'] for r in records]:
        raise ValueError('Expected a matching geometry-only cache')
    encoder = rgb.source.FrozenFlashOccBackbone(args.backbone).cuda().eval()
    with ThreadPoolExecutor(4) as pool:
        pending = {}
        for i in range(len(records)):
            for j in range(i,min(i+5,len(records))):
                if j not in pending:
                    pending[j] = pool.submit(rgb.pixels, records[j])
            images = rgb.normalized(pending.pop(i).result(), 'cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feat = encoder(images).half().cpu()
            if i == 0:
                pack['feats'] = torch.empty((len(records),*feat.shape),dtype=feat.dtype)
            pack['feats'][i].copy_(feat)
    pack.update(depth_w=encoder.depth_w.cpu(),depth_b=encoder.depth_b.cpu())
    if not torch.isfinite(pack['feats']).all():
        raise ValueError('Invalid image features')
    with args.out.open('xb') as f:
        torch.save(pack,f)
    info = dict(scenes=sorted(set(pack['scenes'])),frames=len(records),keys=sorted(pack),
                seconds=time.perf_counter()-start,bytes=args.out.stat().st_size,
                geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
                features_sha256=hashlib.sha256(memoryview(pack['feats'].numpy())).hexdigest(),
                backbone_sha256=hashlib.sha256(args.backbone.read_bytes()).hexdigest())
    if args.compare:
        # Read the legacy reference only after the independent file was closed.
        ref = torch.load(args.compare,map_location='cpu',weights_only=True)
        for k,v in pack.items():
            if isinstance(v,torch.Tensor):
                if not torch.equal(v,ref[k]):
                    raise ValueError('New and reference cache differ at '+k)
            elif v != ref[k]:
                raise ValueError('Different metadata at '+k)
        info['exact_reference_keys'] = sorted(pack)
    args.report.parent.mkdir(exist_ok=True,parents=True)
    with args.report.open('x') as f:
        json.dump(info,f,indent=2)
        f.write('\n')
    print(info)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry',required=True,type=Path)
    parser.add_argument('--backbone',type=Path,default=rgb.source.CKPT_PATH)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    run(parser.parse_args())
