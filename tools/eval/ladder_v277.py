"""Verify equal coverage and separate calibration, spatial and future effects."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import flash_v275 as ref
dev,root = ref.dev,ref.root
MODELS = ('m1public','m1clock','m1geometry','m1range','m2public','m2clock')
SETTINGS = ('static','calibrated','no_image_history','fitted')
PRIOR = ('blind-original-center','blind-original-center1','same-original-center','same-original-self')


def runs():
    for key in MODELS:
        yield key,root/'v277'/key,SETTINGS,key[:2]
    for key in PRIOR:
        yield key,root/'v270'/key,('no_image_history','no_update','fitted'),'m1'


def build(out):
    if out.exists():
        raise FileExistsError(out)
    file = root/'v275_size.json'
    counts = json.loads(file.read_text())
    baseline,index,_ = dev.a.load(root/'v207')
    shared = baseline['public'].sum(-1)
    if len(index['tokens'])!=162 or int(index['anchor'].sum())!=138 or shared.sum()!=47617421:
        raise ValueError('Wrong development split')
    summary,details,verified = [],[],{}
    for key,path,settings,network in runs():
        data,frames,meta = dev.a.load(path)
        if (set(frames)!=set(index) or any(not np.array_equal(v,frames[k]) for k,v in index.items())
                or ref.checkpoint(meta)!=counts[network]['checkpoint'] or meta['smoke']):
            raise ValueError('Different cameras, clock, checkpoint or frame population')
        verified[key] = dict(folder=str(path),inputs=dev.digest(path/'results.json'),
                             counts=meta['counts'],release=network,parameters=counts[network]['total'])
        for mode in settings:
            cm = ref.verify(data,meta,mode,shared)
            for split,take in dev.splits(index):
                row,rows = ref.stats(key+'/'+mode,split,cm[:,take].sum(1,dtype=np.int64))
                summary.append(row)
                details.extend(rows)
                if split=='all':
                    print(row['model'],*[round(float(row[k]),4) for k in ('now','future','two','vru_now','geo_now')])
    if len(details)!=17*len(summary):
        raise ValueError('Incomplete class report')
    out.mkdir(parents=True)
    dev.a.write(out/'scores.csv',summary)
    dev.a.write(out/'classes.csv',details)
    files = [file,Path(__file__)]+[Path(a.__file__) for a in [ref,dev,dev.a,ref.classes]]
    info = dict(verified=verified,scored=int(shared.sum()),frames=len(index['tokens']),
                sources={str(p):dev.digest(p) for p in files},tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=root/'v277_ladder')
    build(parser.parse_args().out)
