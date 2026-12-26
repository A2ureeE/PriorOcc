"""CPU-only strict round trip of the image network to tensor-only NPZ."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_mini as src


def export(backbone,out):
    def tensors(m):
        return dict(m.state_dict(),depth_w=m.depth_w,depth_b=m.depth_b)
    state = tensors(src.FrozenFlashOccBackbone(backbone))
    with out.open('xb') as f:
        np.savez(f,**{k:t.detach().numpy() for k,t in state.items()})
    verify = tensors(src.FrozenFlashOccBackbone(out))
    for k,t in state.items():
        torch.testing.assert_close(verify[k],t,rtol=0,atol=0)
    print('Exact tensor round trip',len(state),out.stat().st_size)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',type=Path,default=src.CKPT_PATH)
    p.add_argument('--out',type=Path,default=Path('work_dirs/student_backbone.npz'))
    args = p.parse_args()
    export(args.backbone,args.out)
