#!/usr/bin/env python

# G-ACT Custom Perception Backbones
# Provides pluggable backbone modules for the Generalized ACT policy.
#
# Backbones:
#   - SegmentationBackbone: SO-101 YOLO11-S segmentation model
#   - DepthBackbone: Depth Anything V2 monocular depth estimation
#   - SegDepthBackbone: Combined segmentation + depth (sim2real bridge)
#   - ResNetBackbone: Original ACT ResNet18 (for drop-in compatibility)

import logging
import os
import queue
import threading
from pathlib import Path
from typing import Optional

import PIL.Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


class DebugWriter:
    """Asynchronous writer for segmentation masks and depth maps.

    Saves visualizations to disk from a background thread so the forward pass
    is never blocked by I/O. Each call to write() enqueues the data and returns
    immediately; the background thread handles encoding and writing.

    Output layout::

        <output_dir>/
            step_000000_seg.png      # coloured segmentation overlay
            step_000000_depth.png    # depth map (magma colormap)
            step_000000_seg.npy      # raw mask array  (num_classes, H, W) float32
            step_000000_depth.npy    # raw depth array (H, W) float32

    Usage::

        writer = DebugWriter("debug_out/")
        # inside your loop:
        writer.write(step, rgb_image, seg_masks, depth_map)
        # when done:
        writer.close()
    """

    # Color palette for up to 16 segment classes (RGB uint8)
    _PALETTE = np.array([
        [220,  20,  60], [  0, 128, 255], [  0, 200,  80], [255, 180,   0],
        [160,  32, 240], [255, 100,   0], [  0, 220, 220], [255,  20, 147],
        [100, 100, 255], [ 50, 205,  50], [255, 215,   0], [100, 149, 237],
        [255, 127,  80], [127, 255, 212], [255,  69,   0], [186,  85, 211],
    ], dtype=np.uint8)

    def __init__(self, output_dir: str | Path, save_raw: bool = True):
        """
        Args:
            output_dir: Directory to write debug files into. Created if absent.
            save_raw:   If True, also save raw .npy arrays alongside the PNGs.
                        Useful for offline re-analysis; costs ~2× disk space.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_raw = save_raw

        self._queue: queue.Queue = queue.Queue(maxsize=128)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def write(
        self,
        step: int,
        rgb: Tensor,
        seg_masks: Tensor,
        depth_map: Tensor,
        cam_idx: int = 0,
    ) -> None:
        """Enqueue one frame for async writing. Returns immediately.

        Args:
            step:      Global step / frame index (used in filenames).
            rgb:       (3, H, W) float tensor, values in [0, 1].
            seg_masks: (num_classes, H, W) float tensor, values in [0, 1].
            depth_map: (1, H, W) float tensor, values in [0, 1].
            cam_idx:   Camera index (appended to filename when > 0).
        """
        try:
            self._queue.put_nowait((
                step,
                cam_idx,
                rgb.detach().cpu().float(),
                seg_masks.detach().cpu().float(),
                depth_map.detach().cpu().float(),
            ))
        except queue.Full:
            # Drop the frame rather than block the forward pass.
            logger.warning("DebugWriter queue full — dropping frame %d", step)

    def close(self, timeout: float = 10.0) -> None:
        """Flush remaining frames and stop the background thread."""
        self._queue.put(None)  # sentinel
        self._thread.join(timeout=timeout)

    # ------------------------------------------------------------------
    # Background thread
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            step, cam_idx, rgb, seg_masks, depth_map = item
            try:
                self._save_frame(step, cam_idx, rgb, seg_masks, depth_map)
            except Exception:
                logger.exception("DebugWriter failed to save frame %d", step)

    def _save_frame(
        self,
        step: int,
        cam_idx: int,
        rgb: Tensor,
        seg_masks: Tensor,
        depth_map: Tensor,
    ) -> None:
        suffix = f"_cam{cam_idx}" if cam_idx > 0 else ""
        stem = f"step_{step:06d}{suffix}"

        rgb_np = (rgb.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)  # (H, W, 3)
        H, W = rgb_np.shape[:2]

        # --- Segmentation overlay ---
        seg_np = seg_masks.numpy()   # (num_classes, H, W)
        overlay = rgb_np.copy()
        num_classes = seg_np.shape[0]
        for cls_idx in range(num_classes):
            mask = seg_np[cls_idx]   # (H, W) in [0, 1]
            if mask.max() < 0.1:
                continue
            color = self._PALETTE[cls_idx % len(self._PALETTE)]
            # alpha-blend the class color onto the RGB image
            alpha = mask[..., np.newaxis] * 0.5   # (H, W, 1)
            overlay = (overlay * (1 - alpha) + color * alpha).clip(0, 255).astype(np.uint8)
        PIL.Image.fromarray(overlay).save(self.output_dir / f"{stem}_seg.png")

        # --- Depth colormap ---
        depth_np = depth_map.squeeze(0).numpy()  # (H, W)
        # Normalize to [0, 255] and apply magma-like colormap via PIL
        depth_uint8 = (depth_np * 255).clip(0, 255).astype(np.uint8)
        depth_colored = _apply_magma(depth_uint8)  # (H, W, 3)
        PIL.Image.fromarray(depth_colored).save(self.output_dir / f"{stem}_depth.png")

        # --- Raw arrays (optional) ---
        if self.save_raw:
            np.save(self.output_dir / f"{stem}_seg.npy", seg_np)
            np.save(self.output_dir / f"{stem}_depth.npy", depth_np)


def _apply_magma(gray: np.ndarray) -> np.ndarray:
    """Apply a magma-like colormap to a (H, W) uint8 grayscale image.

    Returns (H, W, 3) uint8 RGB. Uses matplotlib if available (accurate),
    otherwise falls back to a simple purple-orange approximation.
    """
    try:
        import matplotlib.cm as cm
        rgba = cm.magma(gray.astype(np.float32) / 255.0)  # (H, W, 4) float
        return (rgba[:, :, :3] * 255).astype(np.uint8)
    except ImportError:
        # Fallback: linear interpolation from dark-purple to bright-orange
        t = gray.astype(np.float32) / 255.0
        r = (t * 252 + (1 - t) * 10).clip(0, 255).astype(np.uint8)
        g = (t * 100 + (1 - t) * 5).clip(0, 255).astype(np.uint8)
        b = (t * 20 + (1 - t) * 80).clip(0, 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)


class ResNetBackbone(nn.Module):
    """Original ACT ResNet backbone — wraps torchvision ResNet for drop-in compatibility.

    Returns spatial feature maps (B, C, H, W) from the final ResNet layer.
    """

    def __init__(self, vision_backbone: str, pretrained_backbone_weights, replace_final_stride_with_dilation: bool):
        super().__init__()
        import torchvision
        from torchvision.models._utils import IntermediateLayerGetter
        from torchvision.ops.misc import FrozenBatchNorm2d

        backbone_model = getattr(torchvision.models, vision_backbone)(
            replace_stride_with_dilation=[False, False, replace_final_stride_with_dilation],
            weights=pretrained_backbone_weights,
            norm_layer=FrozenBatchNorm2d,
        )
        self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})
        self.out_channels = backbone_model.fc.in_features  # 512 for resnet18

    def forward(self, images: Tensor) -> Tensor:
        """
        Args:
            images: (B, 3, H, W)
        Returns:
            feature_map: (B, C, h, w) spatial feature map
        """
        return self.backbone(images)["feature_map"]


class SegmentationBackbone(nn.Module):
    """Segmentation-based backbone using the SO-101 fine-tuned YOLO11-S model.

    Converts raw RGB images into semantic segmentation masks. The masks are
    significantly more domain-invariant than raw pixels — textures, lighting,
    and backgrounds do not affect the output, making sim2real transfer easier.

    Model: riversnow/so101-segmentation-model (YOLO11-S fine-tuned for SO-101)

    Output: (B, num_classes, H, W) soft segmentation mask tensor, where each
    channel corresponds to one segment class (e.g., base, shoulder, elbow, wrist,
    gripper, background).
    """

    def __init__(
        self,
        model_id: str = "riversnow/so101-segmentation-model",
        num_classes: int = 6,
        confidence_threshold: float = 0.25,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.model_id = model_id
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self._device = device or "cpu"
        self.out_channels = num_classes

        # Stored in a list so PyTorch doesn't register YOLO as a submodule
        # (YOLO is an nn.Module whose .train() means "start a training job" — we must
        # keep it out of PyTorch's module walk or policy.eval() will crash).
        self._model_container: list = []  # len==0 until loaded, len==1 after

    def _load_model(self):
        """Lazily load the YOLO segmentation model from HuggingFace."""
        if self._model_container:
            return
        try:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO

            model_path = hf_hub_download(repo_id=self.model_id, filename="weights/best.pt")
            self._model_container.append(YOLO(model_path))
            logger.info(f"Loaded segmentation model from {self.model_id}")
        except ImportError as e:
            raise ImportError(
                "SegmentationBackbone requires `ultralytics` and `huggingface_hub`. "
                "Install with: pip install ultralytics huggingface_hub"
            ) from e

    @property
    def _model(self):
        return self._model_container[0] if self._model_container else None

    def forward(self, images: Tensor) -> Tensor:
        """
        Args:
            images: (B, 3, H, W) normalized RGB images (values in [0, 1] or [-1, 1])
        Returns:
            masks: (B, num_classes, H, W) soft segmentation masks
        """
        self._load_model()

        B, C, H, W = images.shape
        device = images.device
        masks_batch = torch.zeros(B, self.num_classes, H, W, device=device, dtype=images.dtype)

        # Denormalize from ImageNet mean/std back to [0, 255] uint8 for YOLO inference
        _mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        _std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        imgs_np_f = images.detach().cpu().permute(0, 2, 3, 1).numpy()  # (B, H, W, 3)
        imgs_np = ((imgs_np_f * _std + _mean) * 255).clip(0, 255).astype("uint8")
        # Pass as list of individual images — YOLO handles batches this way
        imgs_list = [imgs_np[i] for i in range(B)]

        results = self._model(imgs_list, conf=self.confidence_threshold, verbose=False)

        for b, result in enumerate(results):
            if result.masks is None:
                continue
            seg_masks = result.masks.data  # (num_detections, h, w)
            classes = result.boxes.cls.long()  # (num_detections,)

            for mask, cls_id in zip(seg_masks, classes):
                if cls_id < self.num_classes:
                    # Resize mask to match input image resolution
                    mask_resized = F.interpolate(
                        mask.float().unsqueeze(0).unsqueeze(0),
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0).squeeze(0)
                    # Take the max across detections of the same class
                    masks_batch[b, cls_id] = torch.maximum(masks_batch[b, cls_id], mask_resized.to(device))

        return masks_batch


def _is_macos() -> bool:
    import platform
    return platform.system() == "Darwin"


def _coreml_available() -> bool:
    try:
        import coremltools  # noqa: F401
        return True
    except ImportError:
        return False


# CoreML model ID on HuggingFace (F16 variant — runs on Apple Neural Engine)
_COREML_DEPTH_REPO = "apple/coreml-depth-anything-v2-small"
_COREML_DEPTH_FILE = "DepthAnythingV2SmallF16.mlpackage"


class DepthBackbone(nn.Module):
    """Depth estimation backbone using Depth Anything V2.

    On macOS, uses the CoreML model (apple/coreml-depth-anything-v2-small) which
    runs on the Apple Neural Engine and is ~6x faster than the PyTorch version
    (~36 fps vs ~6 fps on M-series chips). coremltools is **required** on macOS —
    the backbone will raise an error at load time if it is not installed.

    On other platforms, uses the HuggingFace transformers version
    (depth-anything/Depth-Anything-V2-Small-hf).

    Output: (B, 1, H, W) depth map, normalized to [0, 1] per sample.
    """

    # CoreML expects 518×518 input (square crop, closest to its training size)
    _COREML_INPUT_SIZE = (518, 518)

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        coreml_model_id: str = _COREML_DEPTH_REPO,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.model_id = model_id
        self.coreml_model_id = coreml_model_id
        self._device = device or "cpu"
        self.out_channels = 1

        # CoreML depth path is disabled: known weight.bin compilation bug on macOS 15+
        self._use_coreml = False
        self._processor = None  # transformers path
        self._hf_model = None   # transformers path
        self._coreml_model = None  # CoreML path

    # ------------------------------------------------------------------
    # Lazy loaders
    # ------------------------------------------------------------------

    def _load_coreml(self):
        if self._coreml_model is not None:
            return
        import coremltools as ct
        from huggingface_hub import snapshot_download

        logger.info("Downloading CoreML Depth Anything V2 from %s …", self.coreml_model_id)
        local_dir = snapshot_download(
            repo_id=self.coreml_model_id,
            allow_patterns=[f"{_COREML_DEPTH_FILE}/*"],
        )
        model_path = f"{local_dir}/{_COREML_DEPTH_FILE}"
        self._coreml_model = ct.models.MLModel(
            model_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        logger.info("Loaded CoreML depth model from %s", model_path)

    def _load_hf(self):
        if self._hf_model is not None:
            return
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._processor = AutoImageProcessor.from_pretrained(self.model_id)
            self._hf_model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
            self._hf_model.to(self._device)
            self._hf_model.eval()
            logger.info("Loaded HuggingFace depth model from %s", self.model_id)
        except ImportError as e:
            raise ImportError(
                "DepthBackbone requires `transformers`. Install with: pip install transformers"
            ) from e

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tensor:
        """
        Args:
            images: (B, 3, H, W) normalized RGB images, values in [0, 1]
        Returns:
            depth: (B, 1, H, W) depth maps, normalized to [0, 1] per sample
        """
        B, C, H, W = images.shape
        device = images.device

        # Denormalize from ImageNet mean/std back to [0, 255] uint8
        _mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        _std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        imgs_np_f = images.detach().cpu().permute(0, 2, 3, 1).numpy()
        imgs_np = ((imgs_np_f * _std + _mean) * 255).clip(0, 255).astype("uint8")

        if self._use_coreml:
            depth = self._forward_coreml(imgs_np, H, W, device)
        else:
            depth = self._forward_hf(imgs_np, H, W, device)

        # Normalize depth to [0, 1] per sample
        depth_min = depth.flatten(1).min(dim=1).values[:, None, None, None]
        depth_max = depth.flatten(1).max(dim=1).values[:, None, None, None]
        return (depth - depth_min) / (depth_max - depth_min + 1e-6)

    def _forward_coreml(self, imgs_np: np.ndarray, H: int, W: int, device) -> Tensor:
        self._load_coreml()
        import coremltools as ct

        ch, cw = self._COREML_INPUT_SIZE
        depth_list = []
        for img in imgs_np:
            # Resize to CoreML input size, run inference, resize back
            pil_img = PIL.Image.fromarray(img).resize((cw, ch), PIL.Image.BILINEAR)
            out = self._coreml_model.predict({"image": pil_img})
            # CoreML output key is "depth" — shape (1, 1, ch, cw) or (ch, cw)
            raw = list(out.values())[0]
            if isinstance(raw, np.ndarray):
                d = torch.from_numpy(raw.squeeze()).float()  # (ch, cw)
            else:
                d = torch.tensor(raw).float()
            depth_list.append(d)

        depth = torch.stack(depth_list, dim=0).unsqueeze(1)  # (B, 1, ch, cw)
        return F.interpolate(depth.to(device), size=(H, W), mode="bilinear", align_corners=False)

    def _forward_hf(self, imgs_np: np.ndarray, H: int, W: int, device) -> Tensor:
        self._load_hf()
        # Move model to the actual runtime device if it has changed (e.g. MPS)
        if next(self._hf_model.parameters()).device != device:
            self._hf_model.to(device)

        imgs_pil = [PIL.Image.fromarray(img) for img in imgs_np]
        inputs = self._processor(images=imgs_pil, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            depth = self._hf_model(**inputs).predicted_depth  # (B, h, w)

        depth = depth.unsqueeze(1)
        return F.interpolate(depth.to(device), size=(H, W), mode="bilinear", align_corners=False)


def _extract_depth_stats(depth_map: Tensor, mask: Tensor) -> Tensor:
    """Compute 5 depth statistics for a single segment mask.

    Args:
        depth_map: (B, 1, H, W) normalized depth map
        mask:      (B, 1, H, W) soft segment mask (values in [0, 1])
    Returns:
        stats: (B, 5) — [mean_depth, std_depth, min_depth, max_depth, area_ratio]
               All zeros if the segment is absent.
    """
    eps = 1e-6
    H, W = depth_map.shape[-2], depth_map.shape[-1]

    masked_depth = depth_map * mask                                          # (B, 1, H, W)
    area = mask.flatten(1).sum(dim=1, keepdim=True)                          # (B, 1)
    area_ratio = area / (H * W)

    mean_depth = masked_depth.flatten(1).sum(dim=1, keepdim=True) / (area + eps)
    sq_diff = ((depth_map - mean_depth.unsqueeze(-1).unsqueeze(-1)) ** 2) * mask
    std_depth = (sq_diff.flatten(1).sum(dim=1, keepdim=True) / (area + eps)).sqrt()

    large_val = 1e6
    min_depth = (masked_depth + (1 - mask) * large_val).flatten(1).min(dim=1).values.unsqueeze(1)
    max_depth = masked_depth.flatten(1).max(dim=1).values.unsqueeze(1)

    has_seg = (area > eps).float()
    stats = torch.cat([mean_depth, std_depth, min_depth, max_depth, area_ratio], dim=1)  # (B, 5)
    return stats * has_seg


class ObjectGroundedSAM2Backbone(nn.Module):
    """Object perception backbone using Grounded SAM 2.

    Pipeline per frame:
      1. Grounding DINO (text-open-vocabulary detector) → bounding boxes for each
         object class name (e.g. "cube", "bowl", "target zone")
      2. SAM 2 (prompted with those boxes) → precise pixel masks
      3. Per-object: depth statistics over the mask + DINOv2 semantic descriptor

    This replaces the old DINOv2+SAM heuristic (high-norm patch → blind point prompt)
    with proper text-guided segmentation. Each object class is grounded by name, so
    the model reliably finds "red cube" vs "bowl" even when multiple objects are present.

    Output per object slot: [mean_depth, std, min, max, area_ratio, *dino_feat]
                             = 5 + dino_feature_dim values
    Output total: (B, num_object_classes * (5 + dino_feature_dim))
    """

    STATS_PER_CLASS = 5  # mean_depth, std_depth, min_depth, max_depth, area_ratio

    def __init__(
        self,
        object_classes: list[str],
        target_class: str,
        grounding_dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
        sam2_model_id: str = "facebook/sam2-hiera-tiny",
        dino_feature_model_id: str = "facebook/dinov2-small",
        dino_feature_dim: int = 384,
        grounding_threshold: float = 0.3,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.object_classes = object_classes
        self.num_classes = len(object_classes)
        self.target_idx = object_classes.index(target_class)
        self.dino_feature_dim = dino_feature_dim
        self.grounding_threshold = grounding_threshold
        self._device = device or "cpu"

        self.grounding_dino_model_id = grounding_dino_model_id
        self.sam2_model_id = sam2_model_id
        self.dino_feature_model_id = dino_feature_model_id

        # Output: depth stats + DINOv2 descriptor per class slot
        self.out_channels = self.num_classes * (self.STATS_PER_CLASS + dino_feature_dim)

        # Lazy-loaded models
        self._gdino_processor = None
        self._gdino_model = None
        self._sam2_model = None
        self._sam2_processor = None
        self._dino_feat_processor = None
        self._dino_feat_model = None

    def _load_models(self):
        if self._gdino_model is not None:
            return
        try:
            from transformers import (
                AutoImageProcessor,
                AutoModel,
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                Sam2Model,
                Sam2Processor,
            )

            # Grounding DINO — text-prompted open-vocabulary detector
            self._gdino_processor = AutoProcessor.from_pretrained(self.grounding_dino_model_id)
            self._gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.grounding_dino_model_id
            )
            self._gdino_model.to(self._device).eval()

            # SAM 2 — precise segmentation from bounding box prompts
            self._sam2_processor = Sam2Processor.from_pretrained(self.sam2_model_id)
            self._sam2_model = Sam2Model.from_pretrained(self.sam2_model_id)
            self._sam2_model.to(self._device).eval()

            # DINOv2 — semantic feature descriptor per object (sim2real invariant)
            self._dino_feat_processor = AutoImageProcessor.from_pretrained(self.dino_feature_model_id)
            self._dino_feat_model = AutoModel.from_pretrained(self.dino_feature_model_id)
            self._dino_feat_model.to(self._device).eval()

            logger.info(
                "Loaded Grounded SAM 2 pipeline: GDino(%s) + SAM2(%s) + DINOv2(%s)",
                self.grounding_dino_model_id,
                self.sam2_model_id,
                self.dino_feature_model_id,
            )
        except ImportError as e:
            raise ImportError(
                "ObjectGroundedSAM2Backbone requires `transformers>=4.45` with SAM 2 support.\n"
                "Install with: pip install 'transformers>=4.45'"
            ) from e

    def _detect_boxes(self, img_pil: "PIL.Image.Image", class_name: str) -> list[list[float]]:
        """Run Grounding DINO to get bounding boxes for one class in one image.

        Returns list of [x1, y1, x2, y2] boxes in pixel coords, sorted by score desc.
        """
        inputs = self._gdino_processor(
            images=img_pil,
            text=class_name,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._gdino_model(**inputs)

        results = self._gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.grounding_threshold,
            text_threshold=self.grounding_threshold,
            target_sizes=[img_pil.size[::-1]],
        )[0]

        boxes = results["boxes"].cpu().tolist()   # [[x1,y1,x2,y2], ...]
        scores = results["scores"].cpu().tolist()
        # Return highest-scoring box first
        sorted_boxes = [b for _, b in sorted(zip(scores, boxes), reverse=True)]
        return sorted_boxes

    def _segment_with_sam2(
        self,
        img_pil: "PIL.Image.Image",
        boxes: list[list[float]],
        H: int,
        W: int,
        device,
    ) -> Tensor:
        """Run SAM 2 with bounding box prompt(s) → (1, H, W) mask tensor."""
        if not boxes:
            return torch.zeros(1, H, W, device=device)

        # Use the best (highest-scored) box only
        box = boxes[0]
        inputs = self._sam2_processor(
            images=img_pil,
            input_boxes=[[box]],
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._sam2_model(**inputs)

        # pred_masks: (1, num_masks, H_sam, W_sam) — take highest-IoU mask
        masks = outputs.pred_masks[0]        # (num_masks, H_sam, W_sam)
        scores = outputs.iou_scores[0]       # (num_masks,)
        best = scores.argmax()
        mask = masks[best].float().unsqueeze(0).unsqueeze(0)  # (1, 1, H_sam, W_sam)
        mask = F.interpolate(mask.to(device), size=(H, W), mode="bilinear", align_corners=False)
        return mask.squeeze(0)  # (1, H, W)

    def _get_dino_features(self, imgs_pil: list) -> Tensor:
        """Run DINOv2 → patch features (B, num_patches, dino_dim)."""
        inputs = self._dino_feat_processor(images=imgs_pil, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._dino_feat_model(**inputs)
        return out.last_hidden_state[:, 1:, :]  # drop CLS token

    def forward(self, images: Tensor, depth_map: Tensor) -> Tensor:
        """
        Args:
            images:    (B, 3, H, W) normalized RGB images
            depth_map: (B, 1, H, W) normalized depth map
        Returns:
            features: (B, num_classes * (5 + dino_feature_dim))
        """
        self._load_models()

        B, _, H, W = images.shape
        device = images.device

        imgs_np = (images.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype("uint8")
        imgs_pil = [PIL.Image.fromarray(img) for img in imgs_np]

        # DINOv2 features run once — shared across all object classes
        patch_features = self._get_dino_features(imgs_pil).to(device)  # (B, num_patches, dino_dim)

        slot_dim = self.STATS_PER_CLASS + self.dino_feature_dim
        features = torch.zeros(B, self.num_classes * slot_dim, device=device, dtype=images.dtype)

        for cls_idx, class_name in enumerate(self.object_classes):
            masks_batch = torch.zeros(B, 1, H, W, device=device)

            for b, img_pil in enumerate(imgs_pil):
                try:
                    boxes = self._detect_boxes(img_pil, class_name)
                    masks_batch[b] = self._segment_with_sam2(img_pil, boxes, H, W, device)
                except Exception:
                    # Absent or failed detection → zero mask (handled by _extract_depth_stats)
                    pass

            # Depth statistics within this object's mask
            depth_stats = _extract_depth_stats(depth_map, masks_batch)  # (B, 5)

            # DINOv2 descriptor: mask-weighted average of patch features
            num_patches = patch_features.shape[1]
            patch_grid = int(num_patches ** 0.5)
            mask_small = F.interpolate(
                masks_batch, size=(patch_grid, patch_grid), mode="bilinear", align_corners=False
            ).flatten(1)  # (B, num_patches)
            mask_weights = mask_small / (mask_small.sum(dim=1, keepdim=True) + 1e-6)
            dino_desc = (patch_features * mask_weights.unsqueeze(-1)).sum(dim=1)  # (B, dino_dim)
            has_obj = (masks_batch.flatten(1).sum(dim=1, keepdim=True) > 1e-6).float()
            dino_desc = dino_desc * has_obj

            slot = torch.cat([depth_stats, dino_desc], dim=1)  # (B, 5 + dino_dim)
            features[:, cls_idx * slot_dim : (cls_idx + 1) * slot_dim] = slot

        return features


_FASTSAM_WEIGHTS_ML = "/tmp/fastsam_s.mlpackage"
_MOBILECLIP_IMAGE_ML = "/tmp/mobileclip_s1_image_batched.mlpackage"

# ImageNet normalisation constants for MobileCLIP
_CLIP_MEAN = np.array([0.48145466, 0.4578275,  0.40821073], dtype=np.float32).reshape(1, 3, 1, 1)
_CLIP_STD  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 3, 1, 1)


class FastSAMCLIPBackbone(nn.Module):
    """Object perception backbone: FastSAM-s + MobileCLIP-S1 + Depth stats.

    Replaces Grounded SAM 2 (Grounding DINO + SAM 2 + DINOv2) with a faster pipeline:

    1. FastSAM-s — segment-everything (~16ms on CoreML Neural Engine)
    2. MobileCLIP-S1 — classify up to ``clip_max_masks`` crops against ``object_classes``
       prompts in one batched CoreML call (~9ms for 8 crops)
    3. For each object class: take the best-matching mask, extract 5 depth statistics
       + the CLIP image embedding (512-d for MobileCLIP-S1)

    On macOS both models are exported to CoreML automatically on first use and cached
    at ``/tmp/``.  On other platforms FastSAM runs on CUDA/CPU and MobileCLIP on PyTorch.

    Output: (B, num_classes * (5 + clip_feature_dim))
    """

    STATS_PER_CLASS = 5

    def __init__(
        self,
        object_classes: list[str],
        target_class: str,
        clip_feature_dim: int = 512,
        fastsam_weights_path: str = "/tmp/fastsam_s.pt",
        fastsam_conf: float = 0.35,
        fastsam_iou: float = 0.7,
        fastsam_imgsz: int = 640,
        mobileclip_model: str = "MobileCLIP-S1",
        mobileclip_pretrained: str = "datacompdr",
        clip_max_masks: int = 8,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.object_classes = object_classes
        self.num_classes = len(object_classes)
        self.target_idx = object_classes.index(target_class)
        self.clip_feature_dim = clip_feature_dim
        self.fastsam_weights_path = fastsam_weights_path
        self.fastsam_conf = fastsam_conf
        self.fastsam_iou = fastsam_iou
        self.fastsam_imgsz = fastsam_imgsz
        self.mobileclip_model = mobileclip_model
        self.mobileclip_pretrained = mobileclip_pretrained
        self.clip_max_masks = clip_max_masks
        self._device = device or ("mps" if _is_macos() else "cpu")
        self._use_coreml = _is_macos() and _coreml_available()

        self.out_channels = self.num_classes * (self.STATS_PER_CLASS + clip_feature_dim)

        # Lazy-loaded models — stored in lists so PyTorch doesn't register FastSAM/open_clip
        # as submodules (both are nn.Modules whose .train() has non-standard semantics).
        self._fastsam_container: list = []   # len==0 until loaded
        self._clip_model_container: list = []  # len==0 until loaded (non-CoreML path)
        self._clip_coreml = None       # coremltools MLModel (CoreML path)
        self._text_features = None     # (num_classes, clip_feature_dim) normalised text embeddings

    # ------------------------------------------------------------------
    # Lazy loaders
    # ------------------------------------------------------------------

    def _ensure_fastsam_coreml(self):
        """Export FastSAM to CoreML if not already done."""
        import shutil
        from ultralytics import FastSAM as _FastSAM

        pt_path = self.fastsam_weights_path
        if not os.path.exists(pt_path):
            logger.info("Downloading FastSAM-s weights…")
            m = _FastSAM("FastSAM-s.pt")
            shutil.copy2(m.ckpt_path, pt_path)

        if not os.path.exists(_FASTSAM_WEIGHTS_ML):
            logger.info("Exporting FastSAM-s to CoreML (one-time, ~4s)…")
            m = _FastSAM(pt_path)
            m.export(format="coreml", imgsz=self.fastsam_imgsz)
            exported = pt_path.replace(".pt", ".mlpackage")
            if os.path.exists(exported):
                shutil.move(exported, _FASTSAM_WEIGHTS_ML)

    def _ensure_clip_coreml(self):
        """Export MobileCLIP image encoder to batched CoreML if not already done."""
        import coremltools as ct
        import open_clip

        if os.path.exists(_MOBILECLIP_IMAGE_ML):
            return

        logger.info("Exporting MobileCLIP-S1 image encoder to CoreML (one-time, ~10s)…")
        model, _, _ = open_clip.create_model_and_transforms(
            self.mobileclip_model, pretrained=self.mobileclip_pretrained
        )
        model.eval()

        class _ImageEncoder(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.visual = m.visual
            def forward(self, x): return self.visual(x)

        encoder = _ImageEncoder(model)
        dummy = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            traced = torch.jit.trace(encoder, dummy)

        # Export with enumerated batch sizes so CoreML can batch all crops at once
        batch_shape = ct.EnumeratedShapes(shapes=[
            [n, 3, 224, 224] for n in range(1, self.clip_max_masks + 1)
        ])
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="image", shape=batch_shape, dtype=np.float32)],
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.macOS13,
            compute_precision=ct.precision.FLOAT32,
        )
        mlmodel.save(_MOBILECLIP_IMAGE_ML)
        logger.info("MobileCLIP CoreML model saved to %s", _MOBILECLIP_IMAGE_ML)

    @property
    def _fastsam(self):
        return self._fastsam_container[0] if self._fastsam_container else None

    @property
    def _clip_model(self):
        return self._clip_model_container[0] if self._clip_model_container else None

    def _load_models(self):
        if self._fastsam_container:
            return

        from ultralytics import FastSAM as _FastSAM

        if self._use_coreml:
            self._ensure_fastsam_coreml()
            self._ensure_clip_coreml()
            self._fastsam_container.append(_FastSAM(_FASTSAM_WEIGHTS_ML))
            import coremltools as ct
            self._clip_coreml = ct.models.MLModel(_MOBILECLIP_IMAGE_ML)
        else:
            pt_path = self.fastsam_weights_path
            if not os.path.exists(pt_path):
                import shutil
                m = _FastSAM("FastSAM-s.pt")
                shutil.copy2(m.ckpt_path, pt_path)
            self._fastsam_container.append(_FastSAM(pt_path))
            import open_clip
            clip_model, _, _ = open_clip.create_model_and_transforms(
                self.mobileclip_model, pretrained=self.mobileclip_pretrained
            )
            clip_model.eval().to(self._device)
            self._clip_model_container.append(clip_model)

        # Pre-compute text embeddings once (shared across all forward passes)
        self._compute_text_features()
        logger.info("FastSAMCLIPBackbone loaded (CoreML=%s)", self._use_coreml)

    def _compute_text_features(self):
        """Compute and cache normalised text embeddings for all object classes."""
        import open_clip
        tokenizer = open_clip.get_tokenizer(self.mobileclip_model)
        tokens = tokenizer(self.object_classes)

        if self._use_coreml:
            # Load a temporary CPU model just for text encoding (text encoder is tiny)
            model, _, _ = open_clip.create_model_and_transforms(
                self.mobileclip_model, pretrained=self.mobileclip_pretrained
            )
            model.eval()
            with torch.no_grad():
                feats = model.encode_text(tokens)
        else:
            with torch.no_grad():
                feats = self._clip_model.encode_text(tokens.to(self._device))

        feats = F.normalize(feats.float(), dim=-1)
        self._text_features = feats.cpu().numpy()  # (num_classes, clip_feature_dim)

    def train(self, mode: bool = True):
        """Override to prevent PyTorch from calling ultralytics FastSAM's .train() method."""
        return nn.Module.train(self, mode)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _encode_crops_coreml(self, img_np: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Encode a list of crops from one image using CoreML MobileCLIP.

        Args:
            img_np: (H, W, 3) uint8 RGB
            boxes_xyxy: (N, 4) int32 bounding boxes [x0, y0, x1, y1]
        Returns:
            (N, clip_feature_dim) float32 normalised embeddings
        """
        if len(boxes_xyxy) == 0:
            return np.zeros((0, self.clip_feature_dim), dtype=np.float32)

        H, W = img_np.shape[:2]
        img_t = torch.from_numpy(img_np).float().div(255.0).permute(2, 0, 1)  # (3, H, W)

        crops = []
        for x0, y0, x1, y1 in boxes_xyxy:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                x0, y0, x1, y1 = 0, 0, W, H
            crop = img_t[:, y0:y1, x0:x1].unsqueeze(0)
            crop = F.interpolate(crop, size=(224, 224), mode="bilinear", align_corners=False)
            crops.append(crop)

        batch = torch.cat(crops, dim=0).numpy()        # (N, 3, 224, 224)
        batch = (batch - _CLIP_MEAN) / _CLIP_STD       # normalise
        out = list(self._clip_coreml.predict({"image": batch}).values())[0]  # (N, dim)
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
        return (out / norms).astype(np.float32)

    def _encode_crops_torch(self, img_np: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Encode crops using PyTorch MobileCLIP (non-macOS path)."""
        if len(boxes_xyxy) == 0:
            return np.zeros((0, self.clip_feature_dim), dtype=np.float32)

        H, W = img_np.shape[:2]
        img_t = torch.from_numpy(img_np).float().div(255.0).permute(2, 0, 1).to(self._device)
        mean_t = torch.from_numpy(_CLIP_MEAN).to(self._device)
        std_t  = torch.from_numpy(_CLIP_STD).to(self._device)

        crops = []
        for x0, y0, x1, y1 in boxes_xyxy:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                x0, y0, x1, y1 = 0, 0, W, H
            crop = img_t[:, y0:y1, x0:x1].unsqueeze(0)
            crop = F.interpolate(crop, size=(224, 224), mode="bilinear", align_corners=False)
            crops.append(crop)

        batch = torch.cat(crops, dim=0)
        batch = (batch - mean_t) / std_t
        with torch.no_grad():
            out = self._clip_model.encode_image(batch)
        out = F.normalize(out.float(), dim=-1)
        return out.cpu().numpy().astype(np.float32)

    def forward(self, images: Tensor, depth_map: Tensor) -> Tensor:
        """
        Args:
            images:    (B, 3, H, W) normalized RGB images (ImageNet mean/std)
            depth_map: (B, 1, H, W) normalized depth map [0, 1]
        Returns:
            features: (B, num_classes * (5 + clip_feature_dim))
        """
        self._load_models()

        B, _, H, W = images.shape
        device = images.device

        # Denormalize to uint8 for FastSAM + CLIP
        _mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        _std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        imgs_np_f = images.detach().cpu().permute(0, 2, 3, 1).numpy()
        imgs_np = ((imgs_np_f * _std + _mean) * 255).clip(0, 255).astype("uint8")

        slot_dim = self.STATS_PER_CLASS + self.clip_feature_dim
        features = torch.zeros(B, self.num_classes * slot_dim, device=device, dtype=images.dtype)

        for b in range(B):
            img_pil = PIL.Image.fromarray(imgs_np[b])

            # --- FastSAM: segment everything ---
            results = self._fastsam.predict(
                img_pil,
                retina_masks=True,
                imgsz=self.fastsam_imgsz,
                conf=self.fastsam_conf,
                iou=self.fastsam_iou,
                verbose=False,
            )

            if not results or results[0].masks is None:
                continue

            all_masks = results[0].masks.data.cpu().numpy().astype(np.float32)  # (N, h, w)
            all_boxes = results[0].boxes.xyxy.cpu().numpy().astype(np.int32)    # (N, 4)

            # Resize masks to input resolution if needed
            mH, mW = all_masks.shape[1], all_masks.shape[2]
            if (mH, mW) != (H, W):
                mask_t = torch.from_numpy(all_masks).unsqueeze(1)  # (N, 1, mH, mW)
                mask_t = F.interpolate(mask_t, size=(H, W), mode="bilinear", align_corners=False)
                all_masks = mask_t.squeeze(1).numpy()

            N = len(all_masks)

            # Select top-K masks by area (largest objects are most likely manipulable)
            areas = all_masks.reshape(N, -1).sum(axis=1)
            topk_idx = np.argsort(areas)[::-1][: self.clip_max_masks]
            sel_masks = all_masks[topk_idx]   # (K, H, W)
            sel_boxes = all_boxes[topk_idx]   # (K, 4)

            # --- MobileCLIP: classify each crop ---
            if self._use_coreml:
                crop_embeds = self._encode_crops_coreml(imgs_np[b], sel_boxes)
            else:
                crop_embeds = self._encode_crops_torch(imgs_np[b], sel_boxes)
            # (K, clip_feature_dim)

            # Similarity: (K, num_classes)
            sims = crop_embeds @ self._text_features.T  # (K, C)

            # For each object class, find the best-matching mask
            for cls_idx in range(self.num_classes):
                if len(sims) == 0:
                    continue
                best_k = int(sims[:, cls_idx].argmax())
                best_sim = float(sims[best_k, cls_idx])

                # Use mask for depth stats
                mask_t = torch.from_numpy(sel_masks[best_k]).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
                dm = depth_map[b : b + 1]  # (1, 1, H, W)
                depth_stats = _extract_depth_stats(dm, mask_t).squeeze(0)  # (5,)

                # CLIP embedding for this crop (confidence-scaled so absent objects → zero)
                clip_embed = torch.from_numpy(crop_embeds[best_k]).to(device) * best_sim

                slot = torch.cat([depth_stats, clip_embed], dim=0)  # (5 + clip_dim,)
                features[b, cls_idx * slot_dim : (cls_idx + 1) * slot_dim] = slot

        return features


class SegDepthBackbone(nn.Module):
    """Combined Segmentation + Depth backbone — the recommended backbone for G-ACT.

    Produces two streams of features per camera:

    **Robot stream** (YOLO11-S):
      Per robot segment class: [mean_depth, std, min, max, area_ratio]
      → (num_robot_classes * 5) floats

    **Object stream** (FastSAMCLIPBackbone or legacy Grounded SAM 2):
      Per object class: [mean_depth, std, min, max, area_ratio, *clip_feat]
      → (num_object_classes * (5 + clip_feature_dim)) floats

    Both streams are concatenated into a single feature vector per camera,
    which is then projected to dim_model by a Linear layer in the transformer.

    The object stream is optional — if no object_classes are provided, only
    the robot stream is used (original behavior).

    Output: (B, robot_feat_dim + object_feat_dim) per camera
    """

    STATS_PER_CLASS = 5

    def __init__(
        self,
        segmentation_model_id: str = "riversnow/so101-segmentation-model",
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        num_robot_classes: int = 6,
        segmentation_confidence_threshold: float = 0.25,
        object_classes: Optional[list[str]] = None,
        target_class: Optional[str] = None,
        # FastSAM + CLIP options (used when use_fastsam_clip=True)
        use_fastsam_clip: bool = False,
        fastsam_weights_path: str = "/tmp/fastsam_s.pt",
        fastsam_conf: float = 0.35,
        fastsam_iou: float = 0.7,
        fastsam_imgsz: int = 640,
        mobileclip_model: str = "MobileCLIP-S1",
        mobileclip_pretrained: str = "datacompdr",
        clip_feature_dim: int = 512,
        clip_max_masks: int = 8,
        # Legacy Grounded SAM 2 options (used when use_fastsam_clip=False)
        grounding_dino_model_id: str = "IDEA-Research/grounding-dino-tiny",
        sam2_model_id: str = "facebook/sam2-hiera-tiny",
        dino_feature_model_id: str = "facebook/dinov2-small",
        dino_feature_dim: int = 384,
        grounding_threshold: float = 0.3,
        device: Optional[str] = None,
        debug_writer: Optional["DebugWriter"] = None,
    ):
        super().__init__()
        self.num_robot_classes = num_robot_classes
        self.use_objects = object_classes is not None and len(object_classes) > 0

        robot_feat_dim = num_robot_classes * self.STATS_PER_CLASS

        self.seg_backbone = SegmentationBackbone(
            model_id=segmentation_model_id,
            num_classes=num_robot_classes,
            confidence_threshold=segmentation_confidence_threshold,
            device=device,
        )
        self.depth_backbone = DepthBackbone(
            model_id=depth_model_id,
            device=device,
        )

        if self.use_objects:
            assert target_class is not None, "target_class must be specified when object_classes is provided"
            if use_fastsam_clip:
                self.object_backbone = FastSAMCLIPBackbone(
                    object_classes=object_classes,
                    target_class=target_class,
                    clip_feature_dim=clip_feature_dim,
                    fastsam_weights_path=fastsam_weights_path,
                    fastsam_conf=fastsam_conf,
                    fastsam_iou=fastsam_iou,
                    fastsam_imgsz=fastsam_imgsz,
                    mobileclip_model=mobileclip_model,
                    mobileclip_pretrained=mobileclip_pretrained,
                    clip_max_masks=clip_max_masks,
                    device=device,
                )
            else:
                self.object_backbone = ObjectGroundedSAM2Backbone(
                    object_classes=object_classes,
                    target_class=target_class,
                    grounding_dino_model_id=grounding_dino_model_id,
                    sam2_model_id=sam2_model_id,
                    dino_feature_model_id=dino_feature_model_id,
                    dino_feature_dim=dino_feature_dim,
                    grounding_threshold=grounding_threshold,
                    device=device,
                )
            object_feat_dim = self.object_backbone.out_channels
            self.target_idx = self.object_backbone.target_idx
        else:
            object_feat_dim = 0
            self.target_idx = None

        self.out_channels = robot_feat_dim + object_feat_dim
        self.debug_writer: Optional[DebugWriter] = debug_writer
        self._debug_step: int = 0

    def forward(self, images: Tensor) -> Tensor:
        """
        Args:
            images: (B, 3, H, W) normalized RGB images
        Returns:
            features: (B, out_channels) concatenated robot + object features
        """
        B = images.shape[0]
        device = images.device

        seg_masks = self.seg_backbone(images)    # (B, num_robot_classes, H, W)
        depth_map = self.depth_backbone(images)  # (B, 1, H, W)

        # --- Debug output (async, zero overhead on hot path) ---
        if self.debug_writer is not None:
            for b in range(B):
                cam_idx = b  # treat each batch item as a separate camera when B > 1
                self.debug_writer.write(
                    step=self._debug_step,
                    rgb=images[b],
                    seg_masks=seg_masks[b],
                    depth_map=depth_map[b],
                    cam_idx=cam_idx,
                )
            self._debug_step += 1

        # --- Robot stream ---
        robot_features = torch.zeros(
            B, self.num_robot_classes * self.STATS_PER_CLASS, device=device, dtype=images.dtype
        )
        for cls_idx in range(self.num_robot_classes):
            mask = seg_masks[:, cls_idx : cls_idx + 1]  # (B, 1, H, W)
            stats = _extract_depth_stats(depth_map, mask)
            offset = cls_idx * self.STATS_PER_CLASS
            robot_features[:, offset : offset + self.STATS_PER_CLASS] = stats

        if not self.use_objects:
            return robot_features

        # --- Object stream ---
        object_features = self.object_backbone(images, depth_map)  # (B, object_feat_dim)

        return torch.cat([robot_features, object_features], dim=1)  # (B, out_channels)


def build_backbone(config) -> nn.Module:
    """Factory function — constructs the appropriate backbone from config."""
    from gact.configuration_gact import BackboneType

    if config.backbone_type == BackboneType.RESNET:
        return ResNetBackbone(
            vision_backbone=config.vision_backbone,
            pretrained_backbone_weights=config.pretrained_backbone_weights,
            replace_final_stride_with_dilation=config.replace_final_stride_with_dilation,
        )
    elif config.backbone_type == BackboneType.SEGMENTATION:
        return SegmentationBackbone(
            model_id=config.segmentation_model_id,
            num_classes=config.segmentation_num_classes,
            confidence_threshold=config.segmentation_confidence_threshold,
        )
    elif config.backbone_type == BackboneType.DEPTH:
        return DepthBackbone(model_id=config.depth_model_id)
    elif config.backbone_type == BackboneType.SEG_DEPTH:
        debug_writer = None
        if getattr(config, "debug_output_dir", None):
            debug_writer = DebugWriter(config.debug_output_dir, save_raw=getattr(config, "debug_save_raw", True))
        return SegDepthBackbone(
            segmentation_model_id=config.segmentation_model_id,
            depth_model_id=config.depth_model_id,
            num_robot_classes=config.segmentation_num_classes,
            segmentation_confidence_threshold=config.segmentation_confidence_threshold,
            object_classes=config.object_classes,
            target_class=config.target_class,
            use_fastsam_clip=False,
            grounding_dino_model_id=config.grounding_dino_model_id,
            sam2_model_id=config.sam2_model_id,
            dino_feature_model_id=config.dino_feature_model_id,
            dino_feature_dim=config.dino_feature_dim,
            grounding_threshold=config.grounding_threshold,
            debug_writer=debug_writer,
        )
    elif config.backbone_type == BackboneType.FASTSAM_CLIP_DEPTH:
        debug_writer = None
        if getattr(config, "debug_output_dir", None):
            debug_writer = DebugWriter(config.debug_output_dir, save_raw=getattr(config, "debug_save_raw", True))
        return SegDepthBackbone(
            segmentation_model_id=config.segmentation_model_id,
            depth_model_id=config.depth_model_id,
            num_robot_classes=config.segmentation_num_classes,
            segmentation_confidence_threshold=config.segmentation_confidence_threshold,
            object_classes=config.object_classes,
            target_class=config.target_class,
            use_fastsam_clip=True,
            fastsam_weights_path=config.fastsam_weights_path,
            fastsam_conf=config.fastsam_conf,
            fastsam_iou=config.fastsam_iou,
            fastsam_imgsz=config.fastsam_imgsz,
            mobileclip_model=config.mobileclip_model,
            mobileclip_pretrained=config.mobileclip_pretrained,
            clip_feature_dim=config.clip_feature_dim,
            clip_max_masks=config.clip_max_masks,
            debug_writer=debug_writer,
        )
    else:
        raise ValueError(f"Unknown backbone_type: {config.backbone_type}")
