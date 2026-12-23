# Distinguish a visible hit from the near and occluded sides of its surface.
_base_ = ['./priorocc-4d-next-root.py']

model = dict(passage='signed')
