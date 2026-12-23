# Matched control. Count all observed depths without reweighting the two intervals.
_base_ = ['./priorocc-4d-next-balanced.py']

model = dict(img_view_transformer=dict(depth_target='returns'))
