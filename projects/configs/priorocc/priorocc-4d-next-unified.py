# Unified PriorOcc4D-next: dual-budget nucleus + Bregman ground + RayGaugeHEOVVR2D + kinematic 4D.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(footprint='nucleus', vertical_basis=True),
    vertical_basis=True,
    ovvr_head=True,
    ground_res_head=True,
    kinematic_transport=True,
    full_res_advect=True,
)
