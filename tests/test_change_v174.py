import numpy as np

from tools.eval import change_v174 as change
from tools.eval import shape_v174 as shape


def block(x):
    xy = np.array([[x,100],[x,101]])
    label = np.full((2,16),17)
    label[:,4] = 4
    mass = np.zeros((2,16,2))
    mass[:,4,0] = 1.
    peak = np.zeros((200,200))
    peak[x,100:102] = 1.
    return shape.components(dict(xy=xy,label=label,scores=mass,camera=np.eye(2)),4),peak


def test_change_uses_both_locations_and_rejects_reverse_or_cropping():
    now,p = block(90)
    _,q = block(89)
    vel = np.array([[[.8,0.],[-.8,0.],[0.,0.]]])
    score = change.score(now,vel,p,q,np.eye(3),.5)
    # Staying at the new site contradicts the required departure by one.
    assert np.allclose(score,[[1.,0.,-1.]])
    assert not (change.score(now,vel,p,p,np.eye(3),.5)>0).any()
    assert not (change.score(now,vel,p+q,q,np.eye(3),.5)>0).any()
    assert not (change.score(now,vel,p,np.zeros_like(p),np.eye(3),.5)>0).any()
    crop = np.eye(3)
    crop[0,2] = 100.
    assert not (change.score(now,vel,p,q,crop,.5)>0).any()


def test_choice_cannot_move_on_one_lag_without_two_lag_confirmation():
    now,p = block(90)
    _,q = block(89)
    _,r = block(88)
    proposals = np.array([[[.8,0.],[0.,0.],[-.8,0.]]])
    history = [(q,np.eye(3),.5),(r,np.eye(3),1.)]
    chosen = change.select(now,proposals,p,history)
    assert np.allclose(chosen['choice'],[[.8,0.]])
    assert np.allclose(chosen['verify_whole'],0.)
    assert np.allclose(chosen['verify_pooled'],0.)
    alternative = change.select(now,proposals,p,[history[0],(p,np.eye(3),1.)])
    assert np.allclose(alternative['choice'],0.)
    assert np.allclose(alternative['short'],[[.8,0.]])
