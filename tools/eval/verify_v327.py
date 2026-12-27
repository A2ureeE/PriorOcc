"""Compare raw-image and label ingestion with the established, independently generated fixture."""
import json
from argparse import ArgumentParser
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import sequence,model
from tools.eval import tables_v211 as original, compare_v223 as fixture


def verify(ds,split,anchors):
    geom = original.open_geometry(split)
    for key,values in [('tokens',ds.tokens),('scenes',ds.scenes),('K',ds.k),('lidar',ds.extrinsics),
                       ('prev2cur',ds.motion),('gaps',ds.gaps)]:
        np.testing.assert_array_equal(values,geom[key])
    cached = original.images(split)
    indices = sorted({i for j in anchors for i in (j-2,j-1,j)})
    for i in indices:
        np.testing.assert_array_equal(cached[i].numpy(),ds.rgb(i))
    return dict(identity=ds.identity,frames=len(ds.tokens),anchors=len(ds.anchors),
                checked_frames=indices,camera_images=len(indices)*6)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    a,b = sequence.splits(args.root,'v1.0-mini')
    out = {}
    for ds,key in ((a,'train'),(b,'test')):
        starts = [i for i in ds.anchors if ds.gaps[i-2,1]==0.]
        starts += [ds.anchors[len(ds.anchors)//2],ds.anchors[-1]]
        out[key] = verify(ds,key,starts)
    data,pack = fixture.observations()
    for ds,key in ((a,'train'),(b,'test')):
        old = data[key]
        assert set(ds.anchors)==old.anchors
        labels,masks = pack[key]
        support = 0
        for i,j in enumerate(old.ids):
            gt,visible = ds.read(i)
            np.testing.assert_array_equal(visible,masks[j].numpy())
            np.testing.assert_array_equal(gt[visible],labels[j].numpy()[visible])
            support += int(visible.sum())
        out[key]['visible'] = support
    clips = sequence.Clips(a,327)
    batches = [next(sequence.order(len(clips),4,1,327))]
    batch = next(iter(DataLoader(clips,batch_sampler=batches,num_workers=0)))
    assert batch.inputs.rgb.shape==(4,3,6,256,704,3) and batch.labels.shape==(4,4096)
    out['first_batch'] = batch.index.tolist()
    out['inputs'] = {str(p.relative_to(Path.cwd())):model.digest(p)
                     for p in (Path(__file__).resolve(),Path(sequence.__file__),
                               Path(original.__file__),Path(fixture.__file__))}
    args.out.mkdir(parents=True)
    (args.out/'record.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
