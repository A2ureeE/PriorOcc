# Keep V2 state_dict shapes. Uses only historical camera inputs at inference.
_base_ = ['./priorocc-4d-r50-prior.py']

model = dict(track_gain=1., damped=True, img_view_transformer=dict(center_bins=True))
