import torch
from types import SimpleNamespace
from tools.eval import transport_v292 as t


def test_signed_changes_both_atoms_but_conserves_ray_and_channel():
    torch.manual_seed(9)
    w = torch.tensor([.3,.1,.6,.5,0.,.2,.3],dtype=torch.double)
    rows = torch.tensor([0,0,0,1,2,3,3])
    q = torch.randn((len(w),17),dtype=w.dtype).softmax(1)
    a,b,c = t.separate(w,q,rows,5)
    torch.testing.assert_close(a,b+c)
    for z in (a,b):
        torch.testing.assert_close(z.sum(1),w)
    torch.testing.assert_close(c.sum(1),torch.zeros_like(w))
    s = c.new_zeros(5,17)
    torch.testing.assert_close(s.index_add(0,rows,c),s)
    assert c.abs().sum()>.01 and c[3:].abs().sum()>0
    torch.testing.assert_close(c[3:5],torch.zeros_like(c[3:5]))
    features = torch.randn(len(w),64,dtype=w.dtype)
    proj = torch.randn(17,64,dtype=w.dtype)
    rgb = w[:,None]*features
    torch.testing.assert_close((rgb+c@proj).sum(0),rgb.sum(0))
    torch.testing.assert_close(c@(proj+torch.randn(1,64,dtype=w.dtype)),c@proj)


def test_scatter_then_project_matches_dense_atom_write_and_gradient():
    torch.manual_seed(23)
    columns = torch.tensor([2,1,4,5,3,5,1,1])
    sign = torch.randn(8,17,requires_grad=True)
    w = torch.randn(17,64,requires_grad=True)
    base = torch.randn(1,64,2,3)
    scale = torch.tensor([1.17])
    new = t.write(base,t.pool(columns,sign,scale,6)[None],w)
    ref = torch.zeros(6,64).index_add_(0,columns,(sign@w)*scale)
    actual = base+ref.T.view_as(base)
    torch.testing.assert_close(new,actual,atol=4.e-6,rtol=2.e-5)
    draw = torch.randn_like(base)
    a = torch.autograd.grad((actual*draw).sum(),(w,sign))
    b = torch.autograd.grad((new*draw).sum(),(w,sign))
    for i,j in zip(a,b):
        torch.testing.assert_close(i,j,atol=1.e-5,rtol=2.e-5)
    torch.testing.assert_close(t.write(base,t.pool(columns,sign,scale,6)[None],w*0),base,rtol=0,atol=0)


def test_bev_address_selection_keeps_camera_and_underflow_separate():
    rows = torch.tensor([3,704,704,4223,0,13])
    bins = torch.tensor([1,0,85,87,0,12])
    cols = torch.tensor([234,24,1254,39999,314,77])
    depths = ((rows//704)*88+bins)*704+rows%704
    sites = t.t.space.Sites(depths,rows,cols,1,4224)
    active = torch.ones(4224,88,dtype=torch.bool)
    valid = active.clone()
    active[704,0] = False
    valid[0,0] = False
    s = t.restrict(sites,active,valid)
    keep = torch.tensor([0,2,3,5])
    for got,whole in zip(s[:3],(rows,bins,cols)):
        torch.testing.assert_close(got,whole[keep])
    assert s.valid.sum()==4 and s.valid[s.rows,s.bins].all()
    location = torch.zeros_like(valid,dtype=torch.long)
    location[rows,bins] = (cols%200)*3200+(cols//200)*16+3
    location[704,85] += 16
    close = t.restrict(sites,active,valid,location)
    torch.testing.assert_close(close.column,cols[torch.tensor([0,3,5])])
    assert not close.valid[704,85]


def test_permutation_within_camera_preserves_depth_and_breaks_image():
    torch.manual_seed(292)
    camera = t.field.Camera(torch.randn(4224,256),torch.randn(4224,3),torch.randn(4224),
                          torch.randn(4224,88).softmax(-1),torch.ones(4224,88,dtype=torch.bool),None)
    i = torch.tensor([0,0,14,14,14,4047,4047])
    d = torch.tensor([5,10,7,14,31,2,33])
    valid = torch.zeros_like(camera.valid)
    valid[i,d] = True
    active = t.Support(i,d,torch.arange(len(d)),valid)
    chart = t.Chart(None,camera,active,torch.ones(1))
    net = t.m.Prior('height')
    a = t.maps(net,chart,['joint','mean','signed','reverse'],True)
    b = t.maps(net,chart,['joint','signed'],True,wrong=True)
    torch.testing.assert_close(a['joint'],a['mean']+a['signed'])
    torch.testing.assert_close(a['joint'].sum(1),b['joint'].sum(1))
    torch.testing.assert_close(a['joint'].sum(0),a['reverse'].sum(0))
    assert not torch.allclose(a['signed'],b['signed'])
    loss = (a['signed']*torch.randn_like(a['signed'])).sum()
    loss.backward()
    assert net.net[-1].weight.grad.abs().sum()>0


def test_sparse_supervision_reads_xyz_and_preserves_gradients():
    torch.manual_seed(18)
    nn = torch.nn
    net = SimpleNamespace(training=False,stages=[nn.AvgPool2d(2)]*3,
                          combine=nn.Conv2d(6,3,1),upsample=nn.Upsample(scale_factor=2),
                          final=nn.Conv2d(3,5,1),head=nn.Linear(5,288))
    grid = torch.randn(2,3,200,200,requires_grad=True)
    pos = torch.tensor([[127,639999,0,31111],[2331,11222,599991,456984]])
    selected = t.sparse_spatial(net,grid,pos)
    a = net.stages[0](grid)
    deep = net.stages[2](net.stages[1](a))
    full = net.upsample(net.combine(torch.cat([a,t.F.interpolate(deep,scale_factor=4,mode='bilinear',
                                                                align_corners=True)],1)))
    hidden = net.final(full).relu().permute(0,3,2,1)
    b = torch.arange(2).reshape(2,1)
    y = net.head(hidden[b,pos//3200,(pos//16)%200]).reshape(2,4,16,18)[b,torch.arange(4)[None],pos%16]
    torch.testing.assert_close(selected,y)
    first,second = [torch.autograd.grad(a_.sum(),grid,retain_graph=True)[0] for a_ in (selected,y)]
    torch.testing.assert_close(first,second)


def test_training_prices_equal_the_true_soft_miou_differential_at_reference():
    from tools.eval import fit_v292 as fit
    torch.manual_seed(293)
    logits = torch.randn(5,37,18,dtype=torch.double,requires_grad=True)
    truth = torch.randint(18,(5,37))
    truth[truth==5] = 17
    ref = fit.statistics(logits,truth)
    price = fit.prices(ref)
    actual = torch.autograd.grad(fit.loss(logits,truth,price),logits)[0]
    one = torch.nn.functional.one_hot(truth,18).double().reshape(-1,18)
    matrix = one.T@logits.softmax(-1).view(-1,18)
    live = matrix.sum(1)[:17]>0.
    iou = matrix.diag()/(matrix.sum(1)+matrix.sum(0)-matrix.diag())
    direct = -iou[:17][live].mean()
    expected = torch.autograd.grad(direct,logits)[0]
    torch.testing.assert_close(actual,expected,atol=1.e-13,rtol=1.e-9)
    assert not price[:,5].count_nonzero()


def test_sampling_keeps_masks_and_trajectory_seed():
    from tools.eval import fit_v292 as fit
    y = torch.arange(500)%18
    mask = y%2==0
    y[150:170] = 255
    ids,labels = fit.positions(y,mask,10,1,count=80)
    assert (labels<18).all() and mask[ids].all()
    assert torch.equal(labels,y[ids])
    assert torch.equal(ids,fit.positions(y,mask,10,1,count=80)[0])
    assert not torch.equal(ids,fit.positions(y,mask,10,0,count=80)[0])
    assert all(len(torch.unique(f))==80 for f in ids)
