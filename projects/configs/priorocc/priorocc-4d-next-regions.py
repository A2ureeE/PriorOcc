# Training targets only. Keep the two semantic depth intervals equally weighted.
_base_ = ['./priorocc-4d-next-balanced.py']

model = dict(img_view_transformer=dict(depth_target='regions'))
