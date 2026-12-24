# Same training as footprint. Prune only negligible contributions during evaluation.
_base_ = ['./priorocc-4d-next-footprint.py']

model = dict(img_view_transformer=dict(footprint='trim'))
