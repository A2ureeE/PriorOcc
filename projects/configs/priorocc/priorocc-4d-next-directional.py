# The only change from ordered is the depth/class joint distribution.
_base_ = ['./priorocc-4d-next-ordered.py']
model = dict(img_view_transformer=dict(ownership='directional'))
