"""Separate motion estimation from the decision to transport ambiguous edges."""
import numpy as np

MOBILE = [2,3,4,5,6,7,9,10]
ARMS = ('base','geometry','raw','prior','wrong','joint','mispaired')
DELTA = np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])


def candidates(site,active,shape=(200,200)):
    w,h = shape
    if len(active)!=w*h or active.ndim!=1 or (site<0).any() or (site>=w*h).any():
        raise ValueError('Expected valid spatial columns')
    pair = np.stack((site//h,site%h),1)[:,None]+DELTA
    i,j = np.nonzero(((pair>=0)&(pair<np.array([w,h]))).all(2))
    x,y = pair[i,j].T
    targets = x*h+y
    missing = ~(active[targets]|np.isin(targets,site))
    return targets[missing],i[missing]


def affinity(v,source,target):
    """Hellinger affinity. No evidence has zero overlap."""
    a,b = v[source],v[target]
    den = np.sqrt(a.sum(1)*b.sum(1))
    num = np.sqrt(a*b).sum(1)
    return np.divide(num,den,out=np.zeros_like(num),where=den>0.).clip(0.,1.)


def append(track,to,donor,score):
    if not len(to):
        return track
    if not np.isfinite(score).all() or (score<0).any() or (score>1.).any():
        raise ValueError('Bad assignment')
    order = np.lexsort((donor,-score,to))
    win = order[np.r_[True,np.diff(to[order])!=0]]
    win = win[score[win]>0]
    ids = np.r_[track.site,to[win]]
    keep = np.argsort(ids)
    old = np.r_[np.arange(len(track.site)),donor[win]]
    return type(track)(ids[keep],track.observed[old[keep]],track.velocity[old[keep]],
                       np.r_[track.weight,score[win]][keep])


def build(track,packet,trace):
    """Both the matched object and the queried column use the same past observation."""
    if packet.shape!=(200,200,25) or trace.shape!=(80000,20):
        raise ValueError('Unregistered evidence')
    obs = packet.reshape(-1,25)
    to,at = candidates(track.site,obs[:,0]!=0)
    src = track.site[at]
    base = track.weight[at]
    out = {'base':track,'geometry':append(track,to,at,base)}
    raw = affinity(obs[:,1:9].astype('f'),src,to)
    out['raw'] = append(track,to,at,base*raw)
    def parent(s):
        return (s//400*100+(s%200)//2)
    # A trace is sqrt(mass/(1+total)) in each coarse voxel. Use its square
    # for the column profile. A cyclic half-field shift keeps the histogram.
    ids = np.r_[parent(src),parent(to)]
    for k,both,delta in [('prior','joint',0),('wrong','mispaired',5000)]:
        v = trace.reshape(-1,8,20)[(ids+delta)%10000][:,:,MOBILE].astype('f')
        x = np.arange(len(to))
        overlap = affinity((v*v).sum(1),x,x+len(to))
        out[k] = append(track,to,at,base*overlap)
        out[both] = append(track,to,at,base*overlap*raw)
    return out
