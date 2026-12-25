# Bias-free zero-init 47-ch OVVR + dual-budget nucleus + Bregman ground residual.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(footprint='nucleus', vertical_basis=True),
    vertical_basis=True,
    ovvr_head=True,
)
