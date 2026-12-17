# V5. Matched V4 inference, two additional training losses only.
_base_ = ['./priorocc-4d-r50-height.py']
model = dict(hole_weight=0.05, free_weight=0.025)
