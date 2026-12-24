# Preserve class assignment but hide it when choosing the 29 depth bins.
_base_ = ['./priorocc-4d-next-footprint.py']

model = dict(img_view_transformer=dict(footprint='mass'))
