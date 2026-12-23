# The key frame distinguishes surface hits from rays passing to a nearby class.
_base_ = ['./priorocc-4d-next-subcell-lean.py']

model = dict(passage='marginal')
