# Keep the early 2D prior, SGDM, height calibration and temporal path.
# Skip the second, post-classifier XYZ evidence pass during training and eval.
_base_ = ['./priorocc-4d-next-subcell.py']

model = dict(use_height_contrast=False)
