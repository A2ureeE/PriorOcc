# Matched control for links. Each measured pixel gets one vote within its cell.
_base_ = ['./priorocc-4d-next-links.py']

model = dict(uniform_links=True)
