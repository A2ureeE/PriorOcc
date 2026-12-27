import numpy as np
from PIL import Image
import pytest
import torch

from tools.eval import camera_v196 as c


@pytest.mark.parametrize('grid',['stretch','center','bottom','cubic'])
def test_pinhole_pixels_track_the_same_physical_rays(grid):
    original = np.array([[1202.,0.,813.2],[0.,1201.,462.3],[0.,0.,1.]],np.float64)
    source = original.copy()
    ratio = np.array([704/1600.,256/900.])
    source[:2] *= ratio[:,None]
    source[:2,2] += (ratio-1)*.5
    m = c.intrinsic(source,grid)
    xy = np.stack(np.meshgrid(np.linspace(-.55,.55,17),np.linspace(-.29,.29,19)),2).reshape(-1,2)
    pts = np.concatenate((xy,np.ones((len(xy),1))),1)
    h,offset,_ = c.GRIDS[grid]
    expected = ((pts@original.T)[:,:2]+.5)*np.array([704/1600,h/900])-.5-[0.,offset]
    np.testing.assert_allclose((pts@m.T)[:,:2],expected,atol=1e-9)
    np.testing.assert_allclose(pts,np.column_stack((expected,np.ones(len(xy))))@np.linalg.inv(m).T,atol=1e-9)


def test_depth_is_rebinned_before_selecting_nearest_point():
    eye = np.eye(4,dtype=np.float32)
    poses = np.repeat(eye[None],6,axis=0)
    k = np.repeat(np.array([[[1000.,0,800.],[0,1000.,450.],[0,0,1.]]],np.float32),6,0)
    y = np.array([10.,458.,489.,489.,480.,878.,450.])
    z = np.array([4.,5.,9.,8.,.6,45.,50.])
    cloud = np.stack([z*0,(y-450)*z*.001,z],1).astype(np.float32)
    full = c.returns(cloud,eye,poses,k,'stretch')
    ref = c.ar.adapter.project_depth(cloud,eye,poses,k,np.tile([900,1600],(6,1)))
    np.testing.assert_array_equal(full,ref)
    assert sorted(full[0][full[0]>0])==[4.,5.]
    bottom = c.returns(cloud,eye,poses,k,'bottom')
    assert sorted(bottom[0][bottom[0]>0])==[5.,8.]
    np.testing.assert_array_equal(bottom,c.returns(cloud,eye,poses,k,'cubic'))


def test_image_alignment_center_vs_bottom_and_input_policy():
    array = np.random.default_rng(88).integers(0,256,(900,1600,3),dtype=np.uint8)
    rgb = Image.fromarray(array)
    assert np.array_equal(c.render(rgb,'stretch'),np.asarray(rgb.resize((704,256),Image.BILINEAR)))
    assert np.array_equal(c.render(rgb,'bottom')[:186],c.render(rgb,'center')[70:])
    assert np.array_equal(c.render(rgb,'cubic'),np.asarray(rgb.resize((704,396)))[140:])
    with pytest.raises(ValueError):
        c.render(rgb.crop((0,0,100,100)),'center')
    ds = c.Windows.__new__(c.Windows)
    ds.rows = {2:dict(token='t',rgb=torch.tensor([[1,2,5],[3,4,8]]))}
    ds.foreground = None
    ds.reverse = True
    assert ds.batch([2])['rgb'].tolist()==[[[5,2,1],[8,4,3]]]
    assert ds.rows[2]['rgb'][0,0]==1


def test_targets_are_not_reselected_after_moving_camera_raster():
    from tools.eval.probe_v196 import project
    pixel = torch.arange(6*16*44).repeat(4)
    quadrant = torch.arange(4).repeat_interleave(6*16*44)
    for grid,(h,offset,_) in c.GRIDS.items():
        shifted,valid = project(pixel,quadrant,grid)
        reference = ((pixel//44%16).double()*16+4.+8*(quadrant%2))*h/256-offset
        expected = (reference>=0)&(reference<256)
        assert torch.equal(expected,valid)
        assert torch.equal(shifted[valid]//704,pixel[valid]//704)
        assert torch.equal(shifted[valid]%44,pixel[valid]%44)
        assert torch.equal(shifted[valid]//44%16,torch.floor(reference[valid]/16).long())
        if grid=='stretch':
            assert valid.all() and torch.equal(shifted,pixel)
        if grid=='bottom':
            assert not valid[pixel//44%16<5].any()
            assert valid[pixel//44%16>=6].all()


def test_refuse_generic_loader_and_mixed_channels():
    from types import SimpleNamespace
    from tools.eval import protocol_v196 as v
    core = SimpleNamespace(spatial=SimpleNamespace(variant=v.views.train.BASE_MODEL),
                           use_history=True,projector=object())
    with pytest.raises(ValueError):
        v.Student.configure(core,'bottom_rgb',0)
    assert v.identity('swapped','abc')['channels']=='BGR'
    assert v.identity('bottom_rgb','abc')['channels']=='RGB'
    assert v.identity('cubic_bgr','abc')['grid_spec']==[396,140,'cubic']
