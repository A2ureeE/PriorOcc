"""Soft support and continuous motion candidates from observed 3D regions.

Only inputs to candidates() are three camera estimates in chronological
order and the two measured planar changes of ego coordinates and time.
No future odometry, world positions, identities or maps are used.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label, distance_transform_edt, map_coordinates
from scipy.spatial.distance import cdist
from tools.eval import shape_v174 as shapes

MOVABLE = (2,3,4,5,6,7,9,10)
STEP = .4


@dataclass
class Regions:
    index: np.ndarray
    extent: np.ndarray
    kind: np.ndarray
    part: shapes.Shape
    post: np.ndarray
    center: np.ndarray
    var: np.ndarray
    identity: np.ndarray
    semantic: dict
    visible: np.ndarray

    @property
    def n(self):
        return len(self.kind)


def group_map(packet):
    top = packet['labels'].numpy()
    p = packet['peak'].float().numpy()
    if top.shape!=(200,200,16) or p.shape!=(200,200,17):
        raise ValueError('Expected camera occupancy on 200x200 columns')
    eligible = np.stack([np.any(top==c,2) for c in MOVABLE],axis=2)
    best = np.where(eligible,p[...,MOVABLE],0.)
    active = best.max(2)>0.
    winner = np.asarray(MOVABLE)[best.argmax(2)]
    parts = np.full((200,200),-1,np.int32)
    classes = []
    for c in MOVABLE:
        use = active&(winner==c)
        groups,count = label(use,np.ones((3,3)))
        parts[use] = groups[use]-1+len(classes)
        classes.extend([c]*count)
    # Permit one additional attribution without using a new object decision:
    # nearest detected region if the dominant nonempty category agrees.
    expanded = parts.copy()
    if classes:
        visible = p.argmax(2)
        loc = distance_transform_edt(~active,return_indices=True,return_distances=False)
        neighbor = parts[tuple(loc)]
        compatible = (np.asarray(classes)[neighbor]==visible)&~active
        expanded[compatible] = neighbor[compatible]
    return parts,expanded,np.asarray(classes,np.int64)


def regions(packet,priors):
    top,extent,kind = group_map(packet)
    x,y = np.nonzero(top>=0)
    group = top[x,y]
    xy = (np.stack([x,y],1)-99.5)*STEP
    p = packet['peak'].numpy()[x,y].astype(float)
    volume = packet['body'].numpy()[x,y].astype(float)
    mass = volume.sum(1)
    weight = np.bincount(group,weights=mass,minlength=len(kind))
    if len(kind) and (weight<=0.).any():
        raise ValueError('Zero-mass region')
    rgb = packet['image'].numpy()[x//2,y//2].astype(float)
    part = shapes.Shape(0,np.arange(len(x)),group,xy,mass/weight[group],weight,None)
    part.image = shapes.unit(part.pool(rgb))
    center = part.pool(xy)
    local = xy-center[group]
    var = part.pool((local[:,:,None]*local[:,None,:]).reshape(-1,4)).reshape(-1,2,2)
    identity = shapes.unit(part.pool(np.sqrt(p)))
    height = shapes.unit(part.pool(np.sqrt(volume)))
    q = {key:shapes.unit(part.pool(np.sqrt(prior[x//2,y//2].astype(float)))) for key,prior in priors.items()}
    return Regions(top,extent,kind,part,height,center,var,identity,q,packet['peak'].numpy()[...,MOVABLE].max(2).astype('f'))


def place(group,pose):
    transform = np.asarray(pose)
    mat = transform[:2,:2]
    center = group.center@mat.T+transform[:2,2]
    var = mat@group.var@mat.T
    return center,var


def at(group,pose,xyz):
    prev = (xyz-pose[:2,2])@pose[:2,:2]
    return map_coordinates(group.visible,(prev/STEP+99.5).T,order=1,prefilter=False,
                           mode='constant',cval=0.).astype(float)


def orientation(var,v):
    u = shapes.unit(v)
    return (np.einsum('ni,nij,nj->n',u,var,u)/(np.trace(var,axis1=1,axis2=2)+STEP**2))


def similarity(a,b):
    return np.einsum('ij,ij->i',a,b)


def dispersion(a):
    return np.sqrt(np.trace(a,axis1=1,axis2=2)+STEP**2)


def paired(a,b,pose,age):
    x,cov = a.center,a.var
    y,prev = place(b,pose)
    distance = cdist(x,y)
    # A common search envelope for all categories, for up to two observed gaps.
    i,j = np.nonzero((distance<=31.2*age)&(a.kind[:,None]==b.kind[None]))
    d = x[i]-y[j]
    v = d/age
    scale = dispersion(cov[i])+dispersion(prev[j])
    size,old = a.part.size[i],b.part.size[j]
    rel = np.linalg.norm(d,axis=1)
    pos = at(a,np.eye(3),x[i])
    gone = at(a,np.eye(3),y[j])
    was = at(b,pose,y[j])
    new = at(b,pose,x[i])
    dt = np.full(len(i),age)
    deformed = np.sqrt(np.linalg.norm(cov[i]-prev[j],axis=(1,2)))/scale
    # Distances on both sides make the presence of a closer alternative explicit.
    closer = rel-distance.min(1)[i] if b.n else rel
    competitor = rel-distance.min(0)[j] if a.n else rel
    geometry = np.stack([dt,rel/age,rel/scale,np.log1p(size),np.log1p(old),scale,
                         np.abs(size-old)/(size+old),deformed,orientation(cov[i],d),
                         orientation(prev[j],d),pos,was,pos-new,was-gone,closer,competitor,
                         similarity(a.post[i],b.post[j]),similarity(a.identity[i],b.identity[j])],1)
    rgb = similarity(a.part.image[i],b.part.image[j])[:,None]
    values = {'geometry':geometry,'rgb':rgb}
    for key in a.semantic:
        q = a.semantic[key][i]
        r = b.semantic[key][j]
        values[key] = np.stack([similarity(q,r),q[np.arange(len(i)),a.kind[i]],
                                r[np.arange(len(i)),b.kind[j]],q.max(1),r.max(1)],1)
    return i,v,values


def consistency(src,vel,others,alt):
    """For each candidate ask whether the other historical time supports it."""
    corr = np.zeros((len(src),4))
    for i in np.unique(src):
        rows = np.flatnonzero(src==i)
        choice = alt[others==i]
        if not len(choice):
            continue
        now = vel[rows]
        cost = cdist(now,choice)
        best = choice[cost.argmin(1)]
        mag = np.linalg.norm(now,axis=1)
        den = mag+np.linalg.norm(best,axis=1)
        err = cost.min(1)
        corr[rows] = np.stack([np.ones(len(rows)),err,err/(den+STEP),
                               similarity(shapes.unit(now),shapes.unit(best))],1)
    return corr


def candidates(groups,poses,gaps):
    if len(groups)!=3 or np.shape(gaps)!=(2,) or np.shape(poses)!=(2,3,3) or not (
            np.isfinite(poses).all() and np.isfinite(gaps).all() and np.all(np.asarray(gaps)>.1)
            and np.all(np.asarray(gaps)<1.)):
        raise ValueError('Expected two adjacent causal observations')
    first,prior,now = groups
    i,velocity,a = paired(now,prior,poses[1],gaps[1])
    j,other,b = paired(now,first,poses[1]@poses[0],sum(gaps))
    if set(a)!=set(b):
        raise ValueError('Different observations across time')
    a['context'] = consistency(i,velocity,j,other)
    b['context'] = consistency(j,other,i,velocity)
    features = {k:np.concatenate([v,b[k]],0) for k,v in a.items()}
    return np.r_[i,j],np.concatenate([velocity,other]),features
