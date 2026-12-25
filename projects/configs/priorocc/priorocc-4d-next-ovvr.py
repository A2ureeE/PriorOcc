# Bias-free zero-init 64-ch RayGaugeHEOVVR2D + dual-budget nucleus + Bregman ground residual.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(footprint='nucleus', vertical_basis=True),
    vertical_basis=True,
    ovvr_head=True,
    ground_res_head=True,
)
