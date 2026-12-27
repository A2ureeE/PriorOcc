"""Check the current CPU labels against all archived held-out CUDA counts."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import observe_v279 as obs

require,digest,t = obs.require,obs.digest,obs.t
OUT = Path('experiment_reports/v279_observe/replay.json')


def main():
    require(not OUT.exists(),'Already replayed')
    data,pack = obs.x.f.labels.open_train()
    labels,masks = t.train.score_targets(pack,data.ids)
    records = obs.read('train')
    folds = obs.x.outer.grouping(data)
    summary = []
    for fold in range(4):
        path = obs.artifact(fold).parent/'counts.npz'
        with np.load(path,allow_pickle=False) as r:
            positions = r['positions']
            np.testing.assert_array_equal(np.flatnonzero(folds==fold),positions)
            ref = r['cm'][list(r['modes']).index('only_prior0-single'),:,0]
            test = []
            for j,token in zip(positions,r['tokens']):
                require(records[j]['token']==token,'Image mismatch')
                z = obs.load('train',j,records)['labels'][obs.CUES.index('aligned')]
                i = data.ids[j]
                test.append(t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),z))
            cm = np.asarray(test)
            np.testing.assert_array_equal(cm.sum(-1),ref.sum(-1))
            minimum = int(np.abs(cm-ref.astype(np.int64)).sum()//2)
            require(minimum/cm.sum()<.0002,'Incompatible cold classification')
            summary.append(dict(fold=fold,frames=len(positions),scored=int(cm.sum()),
                                min_changed=minimum,reference=digest(path)))
    print(summary)
    files = [Path(__file__),obs.OUT/'train.json',Path(obs.__file__)]
    OUT.write_text(json.dumps(dict(folds=summary,source={str(f):digest(f) for f in files}),indent=2)+'\n')


if __name__=='__main__':
    main()
