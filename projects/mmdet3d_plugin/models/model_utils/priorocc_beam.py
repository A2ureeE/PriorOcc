"""Distribute live joint evidence across the left and right halves of a camera cell.

Only cross-column landings are split. Every retained class-depth mass is
conserved, including at scene borders. No new predictor or subpixel labels.
"""
import torch

MODES = ('joint','depth','equal','reverse')


def slopes(x):
    """Right-minus-left in one image, replicate padding at each camera edge."""
    return torch.cat((x[...,1:],x[...,-1:]),-1)-torch.cat((x[...,:1],x[...,:-1]),-1)


def side_probability(mode,p,semantic,live,pixel):
    if (mode not in MODES or p.ndim!=4 or semantic.ndim!=4 or live.shape!=pixel.shape
            or p.shape[0]!=semantic.shape[0] or p.shape[-2:]!=semantic.shape[-2:]):
        raise ValueError('Expected aligned per-camera scores')
    if mode=='equal':
        return p.new_full((len(live),1),.5,dtype=torch.float32)
    depth = slopes(p.float().clamp_min(1.e-9).log()).flatten()[live,None]
    if mode!='depth':
        score = slopes(semantic.float().log_softmax(1))
        slope = score.permute(0,2,3,1).reshape(-1,semantic.size(1))[pixel]
        depth = depth+(-slope if mode=='reverse' else slope)
    # The half centres are 0.5 cells apart, neighbours 2 cells apart.
    return (.25*depth).sigmoid().clamp(1.e-5,1.-1.e-5)


@torch.no_grad()
def destinations(xyz,live,bev,pixel,grid):
    """Horizontal half-cell centres in the original ego grid, exact scene offsets."""
    x0,x1,dx = grid['x']
    y0,y1,dy = grid['y']
    nx,ny = round((x1-x0)/dx),round((y1-y0)/dy)
    n,d,h,w,_ = xyz.shape
    if w<2 or len(live)!=len(bev) or len(pixel)!=len(bev):
        raise ValueError('Expected live rays with at least two image columns')
    point = xyz.reshape(-1,3)[live,:2]
    direction = (xyz[:,:,0,1,:2]-xyz[:,:,0,0,:2]).reshape(-1,2)
    offset = direction[live//(h*w)]*.25
    batch = (bev//(ny*nx))*(ny*nx)
    def loc(pos):
        x = ((pos[:,0]-x0)/dx).floor().long()
        y = ((pos[:,1]-y0)/dy).floor().long()
        inside = (x>=0)&(x<nx)&(y>=0)&(y<ny)
        return torch.where(inside,batch+y*nx+x,bev)
    left,right = loc(point-offset),loc(point+offset)
    # Both map to the same square for much of the near field.
    both = torch.nonzero(left!=right,as_tuple=True)[0]
    return left,right,both


def disaggregate(q,left,right,both,prob):
    """One copy for all rays plus only the necessary second copies.

    Return destination, source index, mass fraction, and normalized class q.
    Applying the mass fraction to the depth, context and visibility evidence
    avoids creating occupancy evidence merely by increasing the sample count.
    """
    original = q.index_select(0,both)
    positive = original*prob
    negative = original*(1.-prob)
    pr = positive.sum(-1)
    pl = negative.sum(-1)
    # q is normalized before calling. Re-normalization removes rounding error.
    norm = (pr+pl).clamp_min(1.e-12)
    w = q.new_ones(len(q)).index_copy(0,both,pl/norm)
    ql = q.index_copy(0,both,negative/pl[:,None].clamp_min(1.e-12))
    qr = positive/pr[:,None].clamp_min(1.e-12)
    src = torch.cat((torch.arange(len(q),device=q.device),both))
    return (torch.cat((left,right[both])),src,torch.cat((w,pr/norm)),torch.cat((ql,qr)))


def allocate(mode,xyz,live,bev,pixel,grid,p,semantic,q):
    left,right,both = destinations(xyz,live,bev,pixel,grid)
    prob = side_probability(mode,p,semantic,live[both],pixel[both])
    return disaggregate(q,left,right,both,prob)
