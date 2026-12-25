# Multi-view Empirical-Bayes coherence-gated Bregman subrow ground lifting, no new weights.
_base_ = ['./priorocc-4d-next-footprint.py']

model = dict(ground_lift='coherent')
