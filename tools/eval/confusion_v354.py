"""Report signed changes to a semantic prediction by the true class of each point."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v348 as paired


def main(args):
    for split in ('train','test'):
        rows = []
        for i,tag in enumerate(args.trials):
            data,_,partition,_ = paired.read(tag,split,i)
            if i:
                for k in partition:
                    np.testing.assert_array_equal(partition[k],original[k])
            original = partition
            diff = data[args.new].astype('i8')-data[args.base].astype('i8')
            np.testing.assert_array_equal(diff.sum(-1),0)
            rows.append(diff.sum(0))
        table = np.mean(rows,0)
        for period,block in [('current',table[0]),('future',table[1:].sum(0))]:
            predicted = block[:,args.label]
            correct = predicted[args.label]
            print(split,period,'tp',correct,'fp',predicted.sum()-correct,'by truth',predicted.tolist())


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--trials',nargs=2,default=['v354','v354b'])
    p.add_argument('--new',default='prior_fit')
    p.add_argument('--base',default='off_fit')
    p.add_argument('--label',type=int,choices=range(17),default=2)
    main(p.parse_args())
