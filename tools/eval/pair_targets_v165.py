"""Create *loss-only* region pairs from a validated training partition.

An item is identified by its anchor token. All sites are future target
coordinates. The maps for reading predictions are computed separately from
the two *past* ego increments by the normal camera student.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import audit_path_motion as audit


class Group(NamedTuple):
    track: str
    cls: int
    entered: np.ndarray
    vacated: np.ndarray


class Plan(NamedTuple):
    # sites columns are (batch index, step, target voxel, class).
    sites: torch.Tensor
    lengths: torch.Tensor
    edges: torch.Tensor
    weights: torch.Tensor
    # number of queried sites per future prediction, in order
    chunks: tuple


def training_rows(data,pack,allowed):
    """Reject any window extending beyond a fitting scene, including its past."""
    keep = set(allowed)
    if (data.split!='train' or not data.ids or len(set(data.ids))!=len(data.ids)
            or set(data.ids)!=set(data.rows)
            or any(j not in keep for i in data.ids for j in range(i-2,i+5))):
        raise ValueError('Only complete, distinct training windows can supply pairs')
    labels, masks = {}, {}
    for i in data.ids:
        row = data.rows[i]
        if (row['token']!=Path(pack['gt_paths'][i]).parent.name
                or any(pack['scenes'][j]!=pack['scenes'][i] for j in range(i-2,i+5))
                or any(not pack['has_prev'][j] for j in range(i-1,i+5))):
            raise ValueError('Training sequence mismatch')
        if (row['gt'].shape!=(5,200,200,16) or row['mask'].shape!=row['gt'].shape
                or row['gt'].dtype!=torch.uint8 or row['mask'].dtype!=torch.bool):
            raise ValueError('Expected five camera-visible GT frames')
        for k in range(5):
            j=i+k
            gt,mask = row['gt'][k],row['mask'][k]
            if j in labels and (not torch.equal(labels[j],gt) or not torch.equal(masks[j],mask)):
                raise ValueError('The same target differs between training windows')
            labels[j],masks[j] = gt,mask
    return labels,masks


def groups(strata,anchor,target,counters=None):
    """Retain both regions of the same instance, as defined by Strata.

    Vacated voxels are unique per track. If the projection merges sites
    from different tracks of moving objects, remove them from both.
    """
    if anchor>=target:
        raise ValueError('A pair needs a future target')
    parts, claimed = defaultdict(dict),Counter()
    for token,c,attribute,kind,ids in strata.subsets(anchor,target):
        if attribute!='moving' or kind not in ('entered','vacated'):
            continue
        if kind=='vacated':
            claimed.update(ids.tolist())
        parts[token,c][kind] = ids
    ambiguous = np.asarray([j for j,n in claimed.items() if n>1],dtype=np.int64)
    out = []
    for (token,c),item in sorted(parts.items()):
        stat = counters[c] if counters is not None else Counter()
        for kind,ids in item.items():
            stat[kind+'_regions'] += 1
            stat[kind+'_sites'] += len(ids)
        if len(item)!=2:
            continue
        pos,neg = item['entered'],item['vacated']
        if len(ambiguous):
            selected = ~np.isin(neg,ambiguous)
            stat['collision_sites'] += int((~selected).sum())
            neg = neg[selected]
        if not len(neg):
            continue
        if strata.box[target][token]['status']!='moving':
            raise ValueError('Nonmoving track in motion targets')
        out.append(Group(token,c,pos,neg))
        stat['pairs'] += 1
        stat['positive'] += len(pos)
        stat['negative'] += len(neg)
    return out


def stationary(strata,anchor,target,counters):
    """Count static false pairs that would pass a geometry-only rule.

    Never feed this alternative selection back to the student.
    """
    old,new = strata.tracks(anchor),strata.tracks(target)
    for token,b in strata.box[target].items():
        prior = strata.box[anchor].get(token)
        if (not prior or b['status'] not in ('standing','parked','stopped')
            or b['status']!=prior['status'] or token not in old or token not in new):
            continue
        if np.linalg.norm(np.subtract(b['translation'],prior['translation']))>.2:
            continue
        stat = counters[b['class_id']]
        stat['static_both'] += 1
        reached = audit.entered(new[token][1],prior)
        x = old[token][1]
        released = audit.vacated(x[~audit.inside(x,b)],strata.pose[target],
                                strata.labels[target].numpy(),strata.masks[target].numpy())
        stat['static_entered'] += int(reached.any())
        stat['static_vacated'] += int(len(released)>0)
        stat['static_false'] += int(reached.any() and len(released)>0)


def sources(strata,pack,ids):
    """Fingerprint the selected timestamps, source labels and filtered boxes."""
    h = sha256()
    for j in sorted(ids):
        h.update(str((j,pack['scenes'][j],Path(pack['gt_paths'][j]).parent.name)).encode())
        h.update(strata.pose[j].tobytes())
        for token,b in sorted(strata.box[j].items()):
            h.update(str((token,b['class_id'],b['status'],b['translation'],b['size'],b['rotation'])).encode())
        h.update(memoryview(strata.labels[j].contiguous().numpy()))
        h.update(memoryview(strata.masks[j].contiguous().numpy()))
    return h.hexdigest()


def collect(data,pack,*,record=False):
    fit,_ = audit.tr.bench.scene_split(pack['scenes'],5)
    labels,masks = training_rows(data,pack,fit)
    frames = sorted(labels)
    strata = audit.Strata(pack,frames,labels,masks)
    signature = sources(strata,pack,frames)
    catalog,rows = {},[]
    for i in data.ids:
        name = data.rows[i]['token']
        catalog[name] = {}
        for k in range(1,5):
            stats = {4:Counter(),7:Counter()}
            items = groups(strata,i,i+k,stats)
            catalog[name][k] = items
            if record:
                stationary(strata,i,i+k,stats)
                for c,s in stats.items():
                    rows.append(dict(scene=pack['scenes'][i],anchor=i,target=i+k,step=k,cls=c,
                        alternatives=s['pairs'] if s['pairs']>1 else 0,
                        **{field:s[field] for field in FIELDS}))
    if len(catalog)!=len(data.ids):
        raise ValueError('Duplicate training token')
    return Bank(catalog,signature),rows


FIELDS = ('entered_regions','vacated_regions','entered_sites','vacated_sites','collision_sites',
          'pairs','positive','negative','static_both','static_entered','static_vacated','static_false')


class Bank:
    """Independent of the seed, minibatch permutation and optimizer state."""
    def __init__(self,catalog,origin=''):
        self.windows,self.total,self.origin = {},Counter(),origin
        signature = sha256(origin.encode())
        for token,frames in sorted(catalog.items()):
            strata = defaultdict(list)
            signature.update(token.encode())
            for k,items in sorted(frames.items()):
                seen = set()
                for g in sorted(items,key=lambda r:r.track):
                    if (k not in range(1,5) or g.cls not in (4,7) or not g.track or g.track in seen
                        or any(q.ndim!=1 or q.dtype.kind not in 'iu' or len(q)==0
                               or q.min()<0 or q.max()>=640000 or len(np.unique(q))!=len(q)
                               for q in (g.entered,g.vacated)) or np.intersect1d(g.entered,g.vacated).size):
                        raise ValueError('Invalid paired regions')
                    seen.add(g.track)
                    strata[k,g.cls].append(g)
                    self.total[k,g.cls] += 1
                    signature.update(str((k,g.cls,g.track,len(g.entered),len(g.vacated))).encode())
                    signature.update(np.asarray(g.entered,dtype='<i8').tobytes())
                    signature.update(np.asarray(g.vacated,dtype='<i8').tobytes())
            self.windows[token] = dict(strata)
        self.sha256 = signature.hexdigest()

    def plan(self,tokens,mode):
        if (mode not in ('paired','unpaired') or not tokens or len(set(tokens))!=len(tokens)
                or any(t not in self.windows for t in tokens)):
            raise ValueError('Only known training tokens and paired or unpaired modes')
        ends,locations,links,weights,chunks = [],[],[],[],[]
        for k in range(1,5):
            count = 0
            for b,token in enumerate(tokens):
                for c in (4,7):
                    group = self.windows[token].get((k,c),())
                    if not group:
                        continue
                    n = len(group)
                    start = len(ends)//2
                    size = self.total[k,c]
                    # Use every alternative with equal weight. Repeat the
                    # paired edge as often so both arms use the same shapes.
                    w = len(self.windows)/(85*len(tokens)*size*max(n-1,1))
                    for i,g in enumerate(group):
                        for cells in (g.entered,g.vacated):
                            p = np.empty((len(cells),4),np.int64)
                            p[:] = (b,k,0,c)
                            p[:,2] = cells
                            locations.append(p)
                            ends.append(len(cells))
                            count += len(cells)
                        for j in range(n):
                            if i!=j or n==1:
                                links.append((start+i,start+(i if mode=='paired' else j)))
                                weights.append(w)
            chunks.append(count)
        sites = np.concatenate(locations) if locations else np.empty((0,4),np.int64)
        return Plan(torch.from_numpy(sites),torch.tensor(ends,dtype=torch.long),
                    torch.tensor(links,dtype=torch.long).reshape(-1,2),
                    torch.tensor(weights,dtype=torch.float32),tuple(chunks))
