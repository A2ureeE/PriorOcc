"""Account for misleading supervision at the sparse origins of transported observations."""
from typing import NamedTuple
from pathlib import Path
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import source_credit as credit, adaptation as adapt
from tools.eval import train_v330 as driver


class Clip(NamedTuple):
    index: int
    inputs: object
    points: torch.Tensor
    labels: torch.Tensor
    weight: torch.Tensor
    totals: torch.Tensor
    observed: torch.Tensor


class Dataset(adapt.Dataset):
    def __getitem__(self,key):
        item = super().__getitem__(key)
        labels,mask = self.data.read(item.index)
        current = np.where(mask&(labels<18),labels,255).astype('u1')
        return Clip(*item,torch.from_numpy(current.reshape(-1)))


class Study(driver.Trial):
    modes = ('weighted','protect','proper','compatible','now')
    files = (__file__,credit.__file__)

    def clips(self,train,seed,arm):
        return Dataset(train,seed,'paired')

    def loss(self,net,clip,arm,check):
        data,sites,truth,differences = [],[],[],[]
        for b,(current,previous,q,verify) in enumerate(adapt.entry(net,clip,check)):
            cls,occ = adapt.readout(net,current,previous,q)
            if verify is not None:
                differences.append(verify(cls,occ))
            data.append((cls,occ,q.y,q.time))
            sites.append(current)
            truth.append(clip.observed[b].to(current.device,non_blocking=True)[q.positions[0]])
        cls,occ,y,time = [torch.cat(v) for v in zip(*data)]
        weights = torch.ones(18,device=cls.device)
        weights[17] = 0.
        if arm in ('weighted','protect'):
            weights = adapt.weights(clip.totals.to(cls.device))
        mask,label = credit.terms(cls,occ,y,clip.weight.flatten().to(cls.device),weights)
        present = time==0
        total = mask+label
        here,future = (torch.autograd.grad((total*live).mean(),sites,retain_graph=True)
                       for live in (present,~present))
        rows = []
        penalty = mask.new_zeros(())
        for p,a,b,gt in zip(sites,here,future,truth):
            _,m = credit.local(p,a,gt)
            _,u = credit.local(p,b,gt)
            bad,all_stats = credit.local(p,a+b,gt)
            rows.append(torch.stack([m,u,all_stats]))
            if arm in ('protect','compatible'):
                penalty = penalty+credit.remove(p,a+b,bad)
        record = dict(errors=differences,donors=torch.stack(rows).sum(0).tolist())
        if arm=='now':
            return mask[present].mean(),label[present].mean(),record
        return mask.mean()+penalty,label.mean(),record


if __name__=='__main__':
    driver.main(Study())
