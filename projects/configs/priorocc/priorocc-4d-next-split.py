# Change only the depth/class assignment, with the original SGDM.
_base_ = ['./priorocc-4d-next.py']

model = dict(img_view_transformer=dict(semantic_split=True))
