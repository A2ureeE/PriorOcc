# Matched control only. Keep the segmentation task and camera-level statistics.
_base_ = ['./priorocc-4d-r50-prior.py']

model = dict(semantic_injector=dict(spatial_prior=False))
