# Estimate the relative spatial offset of semantics and depth before pooling.
# Preserve the original image-side prior, SGDM and both temporal inputs.
_base_ = ['./priorocc-4d-next-subcell.py']

model = dict(prior_registration='adaptive')
