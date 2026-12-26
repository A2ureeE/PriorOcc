"""Keep v9.0 classification and add geometry-restricted PNG supervision."""
_base_ = ['./priorocc-camera-student.py']
model = dict(variant='Real_v103_correct')
data = dict(train=dict(prior_usage='supervise'))
