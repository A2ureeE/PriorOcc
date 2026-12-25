# Tail-invariant excess-nucleus adaptive depth compaction before 3-site BEV expansion.
_base_ = ['./priorocc-4d-next-footprint.py']

model = dict(img_view_transformer=dict(footprint='nucleus'))
