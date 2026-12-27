"""Score the matched v150 students with no retraining and only a changed ego rollout."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import csv
import gzip
import json
import numpy as np
import sys
import zlib
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import twist_v172 as twist, train_matched_student as base
from tools.eval import report_priorocc_joint as report
from tools.eval.export_rgb_windows import digest

train = base.train
MODES = ('acceleration','stop','decay')
REF = Path('experiment_reports/v150/reflect')


class Observation:
    """Delegate all indexing to the production window, change only future poses."""
    def __init__(self,inputs,mode):
        if mode not in MODES:
            raise ValueError('Invalid ego mode')
        self.real,self.mode,self.tokens = inputs,mode,inputs.tokens

    def observations(self,current,previous,original):
        if self.mode=='acceleration':
            return self.real.observations(current,previous,original)

        def forecast(deltas,gaps,mode):
            if mode!='acceleration':
                raise ValueError('Unexpected baseline')
            poses = twist.bounded_arc(deltas,gaps,decay=self.mode=='decay')
            return twist.motion.Rollout(deltas[-1],poses)
        return self.real.observations(current,previous,forecast)


class EgoStudent(train.ar.core.CameraStudentCore):
    def _predict(self,inputs,now,old):
        read = super()._predict
        return {mode:read(Observation(inputs,mode),now,old) for mode in MODES}


@torch.inference_mode()
def predictions(path,meta,data):
    if data.split!='test' or data.foreground is not None or meta['sha256']!=digest(path):
        raise ValueError('Unexpected weight or input')
    student = EgoStudent(meta['model'],train.ar.BACKBONE,samples=train.SAMPLES)
    student.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    student.cuda().eval()
    records = {mode:[] for mode in MODES}
    for first in range(0,len(data.ids),train.BATCH):
        ids = data.ids[first:first+train.BATCH]
        batch = data.batch(ids)
        if set(batch)!=train.ar.adapter.INPUT_KEYS:
            raise ValueError('Extra evaluation fields')
        out = student(return_loss=False,**batch)
        for mode in MODES:
            for j,row in enumerate(out[mode]):
                pred = np.concatenate((row['occ_current'][None],row['occ_future']))
                if (pred.dtype!=np.uint8 or pred.shape!=(5,200,200,16)
                        or not np.array_equal(pred[0],out['acceleration'][j]['occ_current'])):
                    raise ValueError('Changed original predictions or output layout')
                records[mode].append((first+j,row['sample_token'],zlib.compress(pred.tobytes(),1)))
    return records


def decode(records):
    for index,token,encoded in records:
        yield index,token,np.frombuffer(zlib.decompress(encoded),dtype=np.uint8).reshape(5,200,200,16)


def counts(folder):
    with gzip.open(folder/'counts.csv.gz','rt') as stream:
        it = csv.reader(stream)
        header = next(it)
        if len(header)!=330:
            raise ValueError('Unexpected header')
        rows = list(it)
        result = {tuple(r[:6]):tuple(map(int,r[6:])) for r in rows}
        if len(rows)!=1428 or len(result)!=len(rows):
            raise ValueError('Incomplete scoring panel')
        return result


def compare(folder,mode):
    ref,data = counts(REF),counts(folder)
    if ref.keys()!=data.keys():
        raise ValueError('Scoring support changed')
    drift = {}
    for k,r in ref.items():
        x,y = [np.asarray(a).reshape(18,18) for a in (r,data[k])]
        if not np.array_equal(x.sum(1),y.sum(1)):
            raise ValueError('Ground truth mismatch')
        step = int(k[5])
        drift[step] = max(drift.get(step,0),int(abs(x-y).max()))
    if mode!='acceleration':
        original = counts(folder.parent/'acceleration')
        if any(a!=original[k] for k,a in data.items() if int(k[5])==0):
            raise ValueError('A future rule must never change current predictions')
    return drift


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    pack,origin,training,val = base.load_data()
    base.verify_reference('v166',origin,training)
    del training
    test = train.ar.Windows(pack,'test')
    train.ar.geometry(pack,test)
    labels,masks = train.score_targets(pack,val)
    scenes,anchors = train.fp.tr.fc.chronology(pack,val)
    motion = base.Motion(base.Strata(pack,val,labels,masks),val,scenes,anchors)
    drift = {}
    with ExitStack() as stack:
        writers = {mode:stack.enter_context(base.Writer(out/mode,pack,val)) for mode in MODES}
        for seed in (0,1):
            path = Path('work_dirs/v150_finetune/reflect')/f'student_{seed}.pt'
            origin = json.loads((REF/f'{train.BASE_MODEL}_{seed}.json').read_text())
            records = predictions(path,origin,test)
            for mode in MODES:
                meta = origin.copy()
                meta.update(ego=mode,intervention='readout_only',parent=str(REF),
                            scoring_source=digest(Path(__file__)),rule_source=digest(Path(twist.__file__)))
                it = decode(records[mode])
                writers[mode].score(meta,labels,masks,base.observed(motion,mode,seed,it))
            del records
    for mode in MODES:
        drift[mode] = compare(out/mode,mode)
    print('Historical acceleration baseline max count drift',drift['acceleration'],flush=True)
    motion.save(out/'motion.csv')
    report.run([out/m for m in MODES],out/'summary',leave_one_out=True)
    with (out/'raw_check.json').open('x') as f:
        json.dump(drift,f,indent=2)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v172_rgb'))
    run(p.parse_args().out)
