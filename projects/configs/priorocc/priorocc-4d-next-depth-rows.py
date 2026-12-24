# Experimental. Reuse the final classifier weights for four vertical subrows.
_base_ = ['./priorocc-4d-next-ground-lift.py']

model = dict(ground_lift='rows')
