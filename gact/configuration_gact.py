#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
# Modifications for G-ACT (Generalized ACT) by riversnow.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass, field
from enum import Enum

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig


class BackboneType(str, Enum):
    """Backbone type for visual feature extraction in GACT."""
    RESNET = "resnet"               # Original ACT backbone (torchvision ResNet)
    SEGMENTATION = "segmentation"   # SO-101 segmentation model (YOLO-based)
    DEPTH = "depth"                 # Depth Anything V2 depth estimation
    SEG_DEPTH = "seg_depth"         # YOLO segmentation + depth (robot stream only)
    FASTSAM_CLIP_DEPTH = "fastsam_clip_depth"  # FastSAM + MobileCLIP + Depth Anything V2 (recommended)


@PreTrainedConfig.register_subclass("gact")
@dataclass
class GACTConfig(PreTrainedConfig):
    """Configuration class for the Generalized Action Chunking Transformer (G-ACT) policy.

    G-ACT extends ACT by replacing (or augmenting) the ResNet-18 backbone with custom perception
    backbones designed to bridge the sim-to-real gap:

    - **SO-101 Segmentation Model** (`riversnow/so101-segmentation-model`): A fine-tuned YOLO11-S
      model that segments different parts of the SO-101 robot arm. Instead of passing raw pixel
      data to the transformer, GACT passes semantic segment masks — which look similar in both
      simulation and the real world, enabling zero-shot sim2real transfer.

    - **Depth Anything V2**: A monocular depth estimation model that produces scale-consistent
      depth maps. Depth information combined with segments gives the policy rich 3D structure
      without requiring stereo cameras.

    - **Combined (seg_depth)**: The default and recommended mode. Segment masks are used to
      extract per-segment depth statistics (mean, std, min, max depth within each segment),
      producing a compact, environment-agnostic observation that is highly consistent between
      simulation and real data.

    - **FastSAM + MobileCLIP + Depth** (``fastsam_clip_depth``): The recommended backbone for
      sim-to-real transfer. FastSAM-s (CoreML on macOS, ~16ms/frame on Neural Engine) segments
      everything in the frame; MobileCLIP-S1 (CoreML batched, ~9ms) classifies each mask crop
      against the configured object_classes. Per-object slot: depth stats + CLIP embedding.
      ~18 FPS end-to-end on M-series chips.

    The resulting observation space is independent of lighting, textures, and background clutter —
    making policies trained in simulation directly applicable to real hardware.

    Args:
        n_obs_steps: Number of environment steps worth of observations to pass to the policy.
        chunk_size: The size of the action prediction "chunks" in units of environment steps.
        n_action_steps: The number of action steps to run per policy invocation. Must be <= chunk_size.
        backbone_type: Which perception backbone(s) to use. One of:
            - "resnet": Original ACT behavior (torchvision ResNet, environment-specific).
            - "segmentation": YOLO-based segmentation masks only.
            - "depth": Depth Anything V2 depth maps only.
            - "seg_depth": YOLO segmentation + depth (robot stream only, no object classification).
            - "fastsam_clip_depth": FastSAM + MobileCLIP + Depth Anything V2 (recommended).
        vision_backbone: ResNet variant name — only used when backbone_type is "resnet".
        pretrained_backbone_weights: Pretrained ResNet weights — only used with backbone_type "resnet".
        replace_final_stride_with_dilation: ResNet option — only used with backbone_type "resnet".
        segmentation_model_id: HuggingFace model ID for the SO-101 segmentation model.
        segmentation_num_classes: Number of segment classes produced by the segmentation model.
        segmentation_confidence_threshold: Confidence threshold for segment mask acceptance.
        depth_model_id: HuggingFace model ID for the Depth Anything V2 model.
        depth_model_size: Depth Anything V2 size variant ("small", "base", "large").
        object_classes: List of object class names for the object detection stream.
            Each name becomes a fixed slot in the observation. Set to None to disable.
            Example: ["cube", "bowl", "target_zone"].
        target_class: Which entry in object_classes is the manipulation target. The transformer
            receives a special "is_target" embedding for this slot. Must be in object_classes.
        fastsam_weights_path: Path to FastSAM-s .pt weights (downloaded automatically if absent).
        fastsam_conf: FastSAM detection confidence threshold.
        fastsam_iou: FastSAM NMS IoU threshold.
        fastsam_imgsz: FastSAM input image size (pixels).
        mobileclip_model: open_clip model name for MobileCLIP.
        mobileclip_pretrained: open_clip pretrained weights name for MobileCLIP.
        clip_feature_dim: Dimensionality of MobileCLIP image embeddings (512 for MobileCLIP-S1).
        clip_max_masks: Maximum number of mask crops to classify per frame (largest by area).
        sam2_model_id: HuggingFace model ID for the SAM 2 segmentation model (legacy, unused).
        dino_feature_model_id: HuggingFace model ID for the DINOv2 feature extractor.
        dino_feature_dim: Dimensionality of DINOv2 patch features. Must match the model:
            384 for dinov2-small, 768 for dinov2-base, 1024 for dinov2-large.
        grounding_threshold: Confidence threshold for Grounding DINO detections.
        pre_norm: Whether to use "pre-norm" in transformer blocks.
        dim_model: Main hidden dimension of the transformer blocks.
        n_heads: Number of attention heads in transformer blocks.
        dim_feedforward: Feed-forward expansion dimension.
        feedforward_activation: Activation function for feed-forward layers ("relu"/"gelu"/"glu").
        n_encoder_layers: Number of transformer encoder layers.
        n_decoder_layers: Number of transformer decoder layers.
        use_vae: Whether to train with a variational objective (VAE).
        latent_dim: Latent dimension for the VAE.
        n_vae_encoder_layers: Number of transformer layers for the VAE encoder.
        temporal_ensemble_coeff: Coefficient for temporal ensembling (None = disabled).
        dropout: Dropout probability for transformer layers.
        kl_weight: Weight for the KL-divergence loss term when using VAE.
    """

    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # --- Backbone / Perception ---
    backbone_type: BackboneType = BackboneType.SEG_DEPTH

    # ResNet options (only used when backbone_type == "resnet", for ACT compatibility)
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: int = False

    # Segmentation backbone options
    segmentation_model_id: str = "riversnow/so101-segmentation-model"
    segmentation_num_classes: int = 6  # number of SO-101 segment classes
    segmentation_confidence_threshold: float = 0.25

    # Depth backbone options
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_model_size: str = "small"  # "small", "base", or "large"

    # Object stream — optional, leave None to disable.
    # fastsam_clip_depth: FastSAM (segment-everything) → MobileCLIP (classify crops) → depth stats
    object_classes: list[str] | None = None
    target_class: str | None = None

    # FastSAM options (fastsam_clip_depth backbone)
    fastsam_weights_path: str = "/tmp/fastsam_s.pt"   # downloaded automatically if absent
    fastsam_conf: float = 0.35
    fastsam_iou: float = 0.7
    fastsam_imgsz: int = 640
    clip_max_masks: int = 8   # top-N masks by area to classify per frame

    # MobileCLIP options (fastsam_clip_depth backbone)
    mobileclip_model: str = "MobileCLIP-S1"
    mobileclip_pretrained: str = "datacompdr"
    clip_feature_dim: int = 512  # MobileCLIP-S1 embedding dim

    # Legacy / kept for backwards compat with SEG_DEPTH configs that had object streams
    sam2_model_id: str = "facebook/sam2-hiera-tiny"
    dino_feature_model_id: str = "facebook/dinov2-small"
    dino_feature_dim: int = 384
    grounding_dino_model_id: str = "IDEA-Research/grounding-dino-tiny"
    grounding_threshold: float = 0.3

    # --- Transformer ---
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # Note: the original ACT implementation has a bug where only 1 decoder layer is used despite
    # setting n=7. We preserve the correct behavior here with n_decoder_layers=1 by default.
    n_decoder_layers: int = 1

    # --- VAE ---
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    # --- Inference ---
    temporal_ensemble_coeff: float | None = None

    # --- Debug / visualization ---
    # Set to a directory path to enable async saving of segmentation overlays and depth maps.
    # Only has effect when backbone_type is "seg_depth".
    debug_output_dir: str | None = None
    debug_save_raw: bool = True  # also save raw .npy arrays alongside the PNGs

    # --- Training ---
    dropout: float = 0.1
    kl_weight: float = 10.0
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5

    def __post_init__(self):
        super().__post_init__()
        if self.object_classes is not None:
            if self.target_class is None:
                raise ValueError(
                    "target_class must be specified when object_classes is provided."
                )
            if self.target_class not in self.object_classes:
                raise ValueError(
                    f"target_class '{self.target_class}' must be a member of object_classes {self.object_classes}."
                )
        if self.backbone_type == BackboneType.RESNET and not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be a ResNet variant when backbone_type is 'resnet'. "
                f"Got {self.vision_backbone}."
            )
        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"chunk_size is the upper bound for n_action_steps. "
                f"Got n_action_steps={self.n_action_steps}, chunk_size={self.chunk_size}."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got n_obs_steps={self.n_obs_steps}."
            )

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
        )

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
