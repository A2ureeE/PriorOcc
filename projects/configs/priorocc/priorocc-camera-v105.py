"""First-surface loss experiment, sharing the v9.6 inference graph."""
_base_ = ['./priorocc-camera-v96.py']
model = dict(variant='Real_v105_paired')
