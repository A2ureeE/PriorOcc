import numpy as np
from PIL import Image
import pytest
import torch
from tools.eval import raster_v200 as r


def fixture():
    poses = np.tile(np.eye(4,dtype=np.float32),(6,1,1))
    poses[:,:3,:3] = np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    poses[:,2,3] = 1.55
    raw = np.tile(np.array([[1200.,0.,812.7],[0.,1200.,447.15],[0.,0.,1.]],np.float32),(6,1,1))
    raw[3,1,1] = 837.2
    k = raw.copy()
    scale = np.array([704/1600,256/900],np.float32)
    k[:,:2] *= scale[None,:,None]
    k[:,:2,2] += (scale[None,:]-1)*.5
    return raw,k,poses


@pytest.mark.parametrize('spec',r.SPECS)
def test_centres_and_quadrants_land_on_original_sensor(spec):
    raw,k,poses = fixture()
    edges = r.cuts(k,poses,spec)
    assert np.all(edges[:,-1]==900.) and (np.diff(edges)>0).all()
    if spec!='bottom':
        assert np.all(edges[:,0]==0.)
    points,dx,dy = r.rays(*map(torch.from_numpy,(k,poses,edges)),'cpu')
    for i,j in [(0,0),(-1,-1),(1,-1),(-1,1),(1,1)]:
        xyz = (points[:,::7]+i*dx[:,::7]+j*dy[:,::7]).numpy()
        camera = np.einsum('ndhwi,nij->ndhwj',xyz-poses[:,None,None,None,:3,3],poses[:,:3,:3])
        xy = np.einsum('ndhwi,nji->ndhwj',camera,raw)
        uv = xy[...,:2]/xy[...,2:]+.5
        u = (np.arange(44)+.5+.25*i)*1600/44
        v = edges[:,:-1]+(.5+.25*j)*np.diff(edges)
        assert np.max(np.abs(uv[...,0]-u))<.0006
        assert np.max(np.abs(uv[...,1]-v[:,None,:,None]))<.0005


def test_same_pixel_grid_for_rows_and_nearest_depth():
    raw,k,poses = fixture()
    edges = r.cuts(k,poses,'below')
    ix,iy,valid = r.bins(np.zeros(17),edges[0],edges[0])
    assert np.array_equal(iy,np.arange(17)) and not valid[-1] and valid[:-1].all()
    z = np.array([4.,3.,8.,9.,45.,.2],np.float32)
    y = edges[0,[1,1,2,15,5,13]]+2.-.5
    xyz = np.stack([z,np.zeros_like(z),1.55-z*(y-raw[0,1,2])/raw[0,1,1]],1)
    depth = r.returns(xyz,np.eye(4,dtype=np.float32),poses,raw,edges)
    np.testing.assert_array_equal(depth[0].max(1)[[1,2,15]],[3.,8.,9.])
    assert (depth[0]>0).sum()==3
    with pytest.raises(ValueError):
        r.cuts(k,np.tile(np.eye(4),(6,1,1)),'horizon')


def test_full_resampling_is_the_regular_camera_including_top_and_bottom():
    raw,k,poses = fixture()
    image = Image.fromarray(np.random.default_rng(9).integers(0,256,(900,1600,3),dtype=np.uint8))
    full = r.cuts(k,poses,'full')
    assert np.array_equal(r.render(image,full[0]),r.base.render(image,'stretch'))
    cubic = r.render(image,full[0],cubic=True)
    assert np.array_equal(cubic,np.asarray(image.resize((704,256),Image.BICUBIC)))
    gradient = np.floor(np.arange(900)*.25).astype(np.uint8)
    image = Image.fromarray(np.broadcast_to(gradient[:,None,None],(900,1600,3)).copy())
    edges = r.cuts(k,poses,'bands')
    means = r.render(image,edges[0])[:,0,0].reshape(16,16).mean(1)*4
    mid = (edges[0,:-1]+edges[0,1:])*.5
    assert abs(means-mid).max()<3.5


def test_quadrant_targets_compare_with_explicit_sensor_rays():
    raw,k,poses = fixture()
    edges = r.cuts(k,poses,'bands')
    geom = r.rays(*map(torch.from_numpy,(k[:2],poses[:2],edges[:2])),'cpu')
    gt = torch.full((2,200,200,16),17,dtype=torch.uint8)
    gt[0,138:143] = 6
    gt[0,123,::2] = 7
    gt[1,120:143,80:120,1:6] = 4
    gt[:,101:185,:,2] = 11
    mask = torch.ones_like(gt,dtype=torch.bool)
    mask[0,138:143,80:90] = False
    grid = dict(x=(-40.,40.,.4),y=(-40.,40.,.4),z=(-1.,5.4,.4))
    q,pair,(depth,cls) = r.targets(geom,gt,mask,grid)
    assert q.shape==(2,17,16,44) and (q.sum(1)<=1.00001).all()
    assert pair.numel()>0
    distance = 1.25+np.arange(88)*.5
    for j in range(4):
        x = (np.arange(44)+.25+.5*(j//2))*1600/44-.5
        y = edges[:2,:-1]+(.25+.5*(j%2))*np.diff(edges[:2])-.5
        X = distance[None,:,None,None]
        Y = -(x[None,None,None,:]-raw[:2,None,None,None,0,2])*X/raw[:2,None,None,None,0,0]
        Z = 1.55-(y[:,None,:,None]-raw[:2,None,None,None,1,2])*X/raw[:2,None,None,None,1,1]
        points = torch.tensor(np.stack(np.broadcast_arrays(X,Y,Z),-1),dtype=torch.float32)
        a,b = r.surface.first_hit(points,gt,mask,grid)
        assert torch.equal(b,cls[j]) and torch.equal(a,depth[j])
