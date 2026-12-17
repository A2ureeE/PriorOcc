# Optional full 4D candidate. Keep the static experiment independently runnable.
_base_ = ['./priorocc-4d-r50-height.py']
model = dict(track_gain=1., damped=True)
