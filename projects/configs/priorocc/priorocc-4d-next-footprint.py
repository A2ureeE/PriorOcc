# The same pre-lift joint distribution, rasterized to three adjacent BEV sites.
_base_ = ['./priorocc-4d-next-directional.py']

model = dict(img_view_transformer=dict(footprint='conditional'))
