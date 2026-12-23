# Matched control for weak per-class surface observations, before BEV encoding.
_base_ = ['./priorocc-4d-next-subcell-lean.py']

model = dict(surface_readout='root')
