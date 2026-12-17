# Isolate static 3D improvements with V2's forecasting head.
_base_ = ['./priorocc-4d-r50-prior.py']
model = dict(static_weight=0.1,
             img_view_transformer=dict(center_bins=True, height_strength=0.8))
