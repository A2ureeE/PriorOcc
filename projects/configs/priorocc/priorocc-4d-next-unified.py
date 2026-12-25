# Unified PriorOcc4D-next: nucleus lifting + Bregman ground + 3-band vertical basis + kinematic 4D.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(footprint='nucleus', vertical_basis=True),
    vertical_basis=True,
    kinematic_transport=True,
    full_res_advect=True,
)
