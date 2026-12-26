"""Dual-normalization RGB reference without any external teacher files."""
_base_ = ['./priorocc-camera-student.py']
model = dict(variant='Real_v96_both')
data = dict(train=dict(prior_usage='none'))
