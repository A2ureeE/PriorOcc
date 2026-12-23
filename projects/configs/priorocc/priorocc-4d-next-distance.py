# Matched training control. Keep passage strength and remove its endpoint class.
_base_ = ['./priorocc-4d-next-passage.py']

model = dict(passage='distance')
