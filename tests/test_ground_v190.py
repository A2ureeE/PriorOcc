import numpy as np
import torch

from tools.eval import ground_v190 as g


def scene(status='moving'):
    e = g.audit.Strata.__new__(g.audit.Strata)
    def box(x):
        return dict(translation=[(x+.5)*.4-40.,.2,.2],rotation=[1.,0.,0.,0.],
                    size=[.35,.35,.9],class_id=4,status=status)
    e.pose = {0:np.eye(4),1:np.eye(4)}
    e.box,e.labels,e.masks,e.cache = {},{},{},{}
    for i,x in ((0,100),(1,110 if status=='moving' else 100)):
        e.box[i] = {'a':box(x)}
        y = torch.full(g.GRID,17,dtype=torch.uint8)
        y[:,:,1] = 11
        y[x,100,2:4] = 4
        e.labels[i],e.masks[i] = y,torch.ones(g.GRID,dtype=torch.bool)
    return e


def observe(e):
    fields = {i:g.surface_field(e.labels[i].numpy(),e.masks[i].numpy()) for i in (0,1)}
    rows,control = g.mechanism(e,0,1,fields)
    assert len(rows)==1 and len(rows[0][-1])==1
    matrix = rows[0][-1]
    return (*rows[0][:-1],dict(zip(g.FIELDS,matrix[0])),dict(zip(g.COUNT,g.counts(matrix))),control)


def test_departure_requires_actual_visible_empty_height_distinct_from_the_road():
    e = scene()
    e.masks[0][100,100,1] = False
    token,kind,both,x,r,a = observe(e)
    assert (token,kind,both)==('a','departed',1)
    assert a['v169_vacated']==2 and a['v169_columns']==1
    assert x['source']==x['projected']==x['witness']
    assert x['ground']==x['source']-1
    assert x['ordinary']>=0 and x['ordinary']!=x['ground']
    assert r['supported']==r['road']==r['upper_free']==r['newly_visible']==1
    assert r['ring_class']==1 and r['current_ground']==0


def test_occupied_replacement_keeps_ground_but_cancels_clean_departure():
    e = scene()
    e.labels[1][100,100,3] = 4
    _,kind,_,x,r,_ = observe(e)
    assert kind=='departed' and x['any_car'] and r['free_witness']
    assert r['visible_ground'] and not r['supported_ground'] and not x['clear']


def test_do_not_choose_a_visible_surface_from_under_an_occluded_higher_layer():
    e = scene()
    e.labels[1][100,100,0] = 13
    e.masks[1][100,100,1] = False
    _,_,_,x,r,_ = observe(e)
    assert x['label']==11 and x['ground']%16==1
    assert r['invisible_ground']==1 and r['lost_visible']==1
    assert not r['supported_ground'] and not r['sidewalk']


def test_parked_requires_the_same_car_and_its_body_is_not_an_air_control():
    _,kind,both,x,r,_ = observe(scene('parked'))
    assert kind=='parked' and not both
    assert r['same_car']==1 and r['supported_ground']==1
    assert not x['upper_free'] and not x['clear'] and x['witness']==-1


def test_missing_ground_at_lowest_bin_and_same_height_are_not_below():
    e = scene()
    e.labels[1][100,100,1] = 17
    e.labels[1][100,100,2] = 14
    _,_,_,x,r,_ = observe(e)
    assert x['label']==-1 and x['ground']==-1
    assert r['same_level_ground']==1 and r['missing_ground']==1
    assert not r['supported_ground'] and r['free_witness']


def test_neighboring_surface_vote_abstains_on_missing_and_tied_values():
    x = np.array([[-1,-1,-1],[11*16,12*16,-1],[13*16,13*16,11*16]])
    label,z = g.majority(x)
    assert label.tolist()==[-1,-1,13] and z.tolist()==[-1,-1,0]
