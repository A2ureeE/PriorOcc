# Paired reference: same coordinates as directional, existing near/far assignment.
_base_ = ['./priorocc-4d-next-balanced.py']
model = dict(img_view_transformer=dict(ownership='ordered'))
