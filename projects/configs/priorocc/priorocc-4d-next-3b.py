# Experimental PriorOcc-3B warm-start residual decoder (c=24, ~55k params)
# paired with STRICT class-isolated DecoupledGroundResidual2D (0 non-ground voxels altered).
# Primary recommended 4090 baseline remains priorocc-4d-next-unified.py.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(footprint='nucleus', vertical_basis=True),
    vertical_basis=True,
    priorocc_3b=True,
    ground_res_head=True,
    kinematic_transport=True,
    full_res_advect=True,
)
