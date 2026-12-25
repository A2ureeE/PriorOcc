# Triplet-consistent KinematicTransport + full-resolution adaptive-footprint 4D advection.
_base_ = ['./priorocc-4d-next-footprint.py']

model = dict(kinematic_transport=True, full_res_advect=True)
