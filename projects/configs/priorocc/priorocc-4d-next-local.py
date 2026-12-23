# Same split as the learned order control. Remove its learned order head.
_base_ = ['./priorocc-4d-next-split.py']

model = dict(img_view_transformer=dict(order_from_prior=True))
