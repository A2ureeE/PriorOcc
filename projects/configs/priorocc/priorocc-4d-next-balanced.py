# Preserve within-class localization. Only scale the hit map, never the ray sides.
_base_ = ['./priorocc-4d-next-subcell-lean.py']

model = dict(passage='signed', surface_readout='balanced')
