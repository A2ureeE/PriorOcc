"""Camera boundary evidence for cross-ray depth assignment at training only.

For adjacent rays a,b and first surfaces i,j, compare (a,i)+(b,j)
against (a,j)+(b,i). Shared distance and ray biases cancel. Both the
candidate pairs and the direction of the target come from visible GT.
Teacher names never enter the loss. A control cycles views within each frame.
"""
import torch
import torch.nn.functional as F

MODES = ('uniform','aligned','other')


@torch.no_grad()
def pairs(depth,label,soft):
    n,c,h2,w2 = soft.shape
    h,w = h2//2,w2//2
    if (c!=19 or h*2!=h2 or w*2!=w2 or depth.shape!=(4,n*h*w)
            or label.shape!=depth.shape or (n>6 and n%6)):
        raise ValueError('Expected TL, BL, TR, BR hits and a 19-category teacher')
    q = soft.float()
    q = q/q.sum(1,keepdim=True).clamp_min(1.e-8)
    wrong = q.reshape(-1,min(n,6),c,h2,w2).roll(1,1).reshape_as(q)
    index = torch.arange(n*h*w,device=depth.device).view(n,h,w)
    x,y = (index[:,:,:-1].reshape(-1),index[:,:-1].reshape(-1))
    a = torch.cat((x,x,y,y))
    b = torch.cat((x+1,x+1,y+w,y+w))
    u = torch.cat((torch.full_like(x,2),torch.full_like(x,3),
                   torch.ones_like(y),torch.full_like(y,3)))
    v = torch.cat((torch.zeros_like(x),torch.ones_like(x),
                   torch.zeros_like(y),torch.full_like(y,2)))
    i,j = depth[u,a],depth[v,b]
    l,r = label[u,a],label[v,b]
    keep = (l>=0)&(r>=0)&(l<17)&(r<17)&(l!=r)&((i-j).abs()>=4)
    a,b,u,v,i,j,l,r = (z[keep] for z in (a,b,u,v,i,j,l,r))
    def tv(p):
        # Subcell order is x-major, while image storage is y-major.
        z = p.reshape(n,c,h,2,w,2).permute(0,2,4,5,3,1).reshape(-1,4,c)
        return .5*(z[a,u]-z[b,v]).abs().sum(1)
    return a,b,i,j,l,r,tv(q),tv(wrong)


def weights(targets,mode):
    if mode not in MODES:
        raise ValueError('Invalid boundary weighting mode')
    if mode=='uniform':
        return torch.ones_like(targets[-2])
    raw = 1.+targets[-2 if mode=='aligned' else -1]
    return raw*raw.numel()/raw.sum().clamp_min(1.e-12)


def margin(log_depth,targets):
    a,b,i,j = targets[:4]
    z = log_depth.permute(0,2,3,1).reshape(-1,log_depth.size(1))
    return (z[a,i]-z[a,j])+(z[b,j]-z[b,i])


def loss(dp,targets,mode,base_logits=None):
    z = dp.float().clamp_min(1.e-20).log()
    if base_logits is not None:
        # Keep actual forward probabilities but send this auxiliary derivative
        # to visual depth only. The main objectives still train the full model.
        base = base_logits.float()
        z = z.detach()+(base-base.detach())
    costs = F.softplus(-margin(z,targets))*weights(targets,mode)
    return costs.sum()/max(1,costs.numel())
