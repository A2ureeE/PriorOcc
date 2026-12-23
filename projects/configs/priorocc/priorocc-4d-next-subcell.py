# Same class/depth scoring as local. Move each existing bin within its image cell.
_base_ = ['./priorocc-4d-next-local.py']

model = dict(img_view_transformer=dict(subcell=True))
