import torch
from tools.eval import ceiling_v228 as c


def test_same_margins_no_class_totals_from_teacher():
    # Two pixels with two legal slots apiece, in opposite depth order.
    n = 4
    q = torch.zeros(n,17)
    q[:,4],q[:,11] = .5,.5
    pixel = torch.tensor([0,0,1,1])
    depth = torch.tensor([0,1,0,1])
    xyz = torch.tensor([[0.,0.,0.],[2.,0.,0.],[2.,0.,0.],[0.,0.,0.]])
    data = c.dist.Points(q,torch.ones(n),pixel,2,depth,xyz)
    # The registered address helper requires a complete frame.
    data = data._replace(count=c.dist.COUNT)
    _,slot,_ = c.dist.addresses(data,1)
    teacher = torch.zeros(200,200,16,18)
    teacher.view(-1,18)[slot[0],4] = 10.
    teacher.view(-1,18)[slot[1],11] = 10.
    outputs,stats,idx = c.intervene(data,teacher)
    assert stats['shift']<1.e-5 and stats['pure_difference']>0.
    assert torch.equal(idx,slot)
    for mode in ('association','scrambled'):
        torch.testing.assert_close(outputs[mode].view(2,2,17).sum(1),2*q[:2])
    assert outputs['association'][0,4]>.5 and outputs['association'][1,4]<.5
    torch.testing.assert_close(outputs['scrambled'],q)
    truth = torch.full((200,200,16),17,dtype=torch.uint8)
    truth.view(-1)[slot[0]] = 4
    truth.view(-1)[slot[1]] = 11
    live = c.evaluate_sites(truth,truth<17,idx,data,outputs)
    assert live['association_correct']>live['clean_correct']
    assert live['association_loss']<live['clean_loss']
