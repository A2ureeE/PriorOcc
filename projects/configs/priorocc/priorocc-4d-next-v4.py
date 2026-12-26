# PriorOcc-v4 (v3.3 Unified Architecture): Section 7.1 Single Unified Network & Single Decoder
# Q2a: SemanticDepthConditioner (single-pass confidence-gated FiLM + ray-elevation basis + PriorDrop)
# Q2b: DualLift nucleus + K=4 semantic-adaptive continuous-moment lifting (156 ch)
# Q3:  PriorOccUniNet (DualBN2dFast + 1/2x GeoProbe + SceneGate + O(K) Taylor single primary decoder)
# 4D:  KinematicTransport with residual-driven maneuver damping (gamma=1.2, deadzone=0.15)
# Default base (priorocc-4d-next.py) and unified (priorocc-4d-next-unified.py) remain 100% untouched.
_base_ = ['./priorocc-4d-next-footprint-bregman.py']

model = dict(
    img_view_transformer=dict(
        footprint='nucleus',
        layered_k4=True,
        depthnet_cfg=dict(use_sem_depth_cond=True, sem_depth_prior_drop=0.15),
    ),
    priorocc_v4=True,
    v4_warm_start=False,
    v4_gate_warmup_steps=500,
    ground_res_head=False,
    use_height_contrast=False,
    kinematic_transport=True,
    full_res_advect=True,
    maneuver_gamma=1.2,
    maneuver_deadzone=0.15,
)
