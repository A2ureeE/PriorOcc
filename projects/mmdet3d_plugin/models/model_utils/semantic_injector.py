import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_conv_layer, build_norm_layer
from mmdet.models import NECKS

@NECKS.register_module()
class SemanticInjector(nn.Module):
    """
    SemanticInjector for PriorOcc Scheme C.
    Injects 2D semantic priors into the feature map before View Transformer.
    
    Args:
        in_channels (int): Input feature channels.
        out_channels (int): Output feature channels (input to LSS).
        num_classes (int): Number of semantic classes for 2D segmentation.
        norm_cfg (dict): Config for normalization layer.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_classes,
                 norm_cfg=dict(type='BN'),
                 loss_2d_seg=None,
                 spatial_prior=True):
        super(SemanticInjector, self).__init__()
        self.spatial_prior = spatial_prior
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.loss_2d_seg = loss_2d_seg  # 保存 loss_2d_seg 配置

        # 打印 loss_weight 的值
        if self.loss_2d_seg is not None and 'loss_weight' in self.loss_2d_seg:
            print(f"SemanticInjector: loss_weight = {self.loss_2d_seg['loss_weight']}")
        else:
            print("SemanticInjector: loss_2d_seg is None or no loss_weight specified")

        # SegHead: Conv3x3 -> BN -> ReLU -> Conv1x1
        self.seg_head = nn.Sequential(
            build_conv_layer(
                dict(type='Conv2d'),
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                bias=False),
            build_norm_layer(norm_cfg, in_channels)[1],
            nn.ReLU(inplace=True),
            build_conv_layer(
                dict(type='Conv2d'),
                in_channels,
                num_classes,
                kernel_size=1,
                padding=0,
                bias=True)
        )

        # FusionLayer: Concat(Feat, Logits) -> Conv1x1 -> BN -> ReLU
        self.fusion_layer = nn.Sequential(
            build_conv_layer(
                dict(type='Conv2d'),
                in_channels + num_classes,
                out_channels,
                kernel_size=1,
                padding=0,
                bias=False),
            build_norm_layer(norm_cfg, out_channels)[1],
            nn.ReLU(inplace=True)
        )

    def forward(self, x, return_raw=False, return_rows=False):
        """
        Args:
            x: (B*N, C, H, W) Input features from backbone/neck.
        Returns:
            feat_fused: (B*N, out_channels, H, W) Fused features for LSS.
            seg_logits: (B*N, num_classes, H, W) 2D logits used in fusion.
            return_raw appends the original logits used by the auxiliary loss.
            return_rows also appends four centered road/sidewalk offsets.
        """
        # 1. Generate 2D Semantic Logits
        if return_rows:
            from .ground_rows import grouped_logits, subrow_contrast
            if not return_raw:
                raise ValueError('Row scores accompany the raw 2D prediction')
            hidden = x
            for index in range(len(self.seg_head)-1):
                hidden = self.seg_head[index](hidden)
            classifier = self.seg_head[-1]
            raw, margin = grouped_logits(hidden, classifier.weight, classifier.bias, rows=4)
            rows = subrow_contrast(margin)
            if not self.spatial_prior:
                rows = torch.zeros_like(rows)
        else:
            raw = self.seg_head(x)
        # Matched training control: keep per-view class statistics and the
        # original 2D task, remove the spatial assignment from every consumer.
        seg_logits = raw if self.spatial_prior else raw.mean(
            dim=(-2, -1), keepdim=True).expand_as(raw).contiguous()
        
        # 2. Feature Fusion
        # Concatenate original features with semantic logits along channel dimension
        feat_cat = torch.cat([x, seg_logits], dim=1)
        
        # Fuse and reduce channels
        feat_fused = self.fusion_layer(feat_cat)
        
        if return_rows:
            return feat_fused, seg_logits, raw, rows
        if return_raw:
            return feat_fused, seg_logits, raw
        return feat_fused, seg_logits


def semantic_ce(injector, seg_logits, gt_semantic_2d):
    """Compute 2D semantic segmentation loss.

    Args:
        seg_logits: (B*N, num_classes, H, W)
        gt_semantic_2d: (B, N, H, W) or (B*N, H, W) or None
    Returns:
        dict: loss_2d_seg
    """
    if gt_semantic_2d is None:
        return dict(loss_2d_seg=seg_logits.sum() * 0.0)

    loss_weight = 1.0
    ignore_index = 255

    if injector is not None:
        cfg = getattr(injector, 'loss_2d_seg', None)
        if isinstance(cfg, dict):
            loss_weight = float(cfg.get('loss_weight', 1.0))
            ignore_index = int(cfg.get('ignore_index', 255))

    if gt_semantic_2d.dim() == 4:
        gt_semantic_2d = gt_semantic_2d.reshape(
            -1, gt_semantic_2d.shape[-2], gt_semantic_2d.shape[-1])

    if seg_logits.shape[-2:] != gt_semantic_2d.shape[-2:]:
        seg_logits = F.interpolate(
            seg_logits, size=gt_semantic_2d.shape[-2:],
            mode='bilinear', align_corners=True)

    # Mean CE is NaN if a whole batch has missing pseudo labels.
    valid = (gt_semantic_2d != ignore_index).sum().clamp_min(1)
    loss_seg = F.cross_entropy(
        seg_logits.float(), gt_semantic_2d.long(), ignore_index=ignore_index,
        reduction='sum') / valid
    return dict(loss_2d_seg=loss_seg * loss_weight)
