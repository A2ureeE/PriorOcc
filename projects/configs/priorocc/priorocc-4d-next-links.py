# Only training labels change relative to returns. Keep SGDM and 4D intact.
_base_ = ['./priorocc-4d-next-returns.py']

data = dict(train=dict(pixel_links=True))
