# Keep signed geometry. Remove class identity from the side information only.
_base_ = ['./priorocc-4d-next-passage.py']

model = dict(passage='distance')
