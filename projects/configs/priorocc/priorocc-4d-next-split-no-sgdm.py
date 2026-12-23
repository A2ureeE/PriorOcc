# Lean candidate. Compare with each single change before attributing a gain.
_base_ = ['./priorocc-4d-next-split.py']

model = dict(img_view_transformer=dict(depthnet_cfg=dict(
    use_semantic_gating=False, use_bidirectional_sgdm=False)))
