# Experimental. Same widths, losses and temporal matcher as directional.
_base_ = ['./priorocc-4d-next-directional.py']

model = dict(ground_lift='relative')
