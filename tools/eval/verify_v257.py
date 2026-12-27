"""Check that cold-start controls use the exact previous epoch-six fits."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v257 as study

if __name__=='__main__':
    train,_ = study.f.labels.open_train()
    groups = study.outer.grouping(train)
    for fold in range(4):
        ids,hold = study.outer.split(train,groups,fold)
        net = study.outer.load(fold,train,ids,hold,'cpu')
        same = study.warm.load('self',fold,ids,hold,6,'cpu')
        study.compare(net.state_dict(),same.state_dict())
        for epoch in (1,3,6):
            for mode in study.warm.MODES:
                study.warm.load(mode,fold,ids,hold,epoch,'cpu')
        print('matched',fold)
