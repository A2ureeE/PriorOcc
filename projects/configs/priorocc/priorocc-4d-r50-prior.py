# Same inference path and parameter shapes as Lite. Training supervision only.
_base_ = ['./priorocc-4d-r50-lite.py']

model = dict(surface_labels=True, align_weight=0.1, transport_weight=0.1)
