from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageChops, ImageOps
from skimage.metrics import structural_similarity as ssim

from backend.app.schemas import BoundingBox


@dataclass(frozen=True)
class DiffStats:
    bbox: BoundingBox | None
    diff_ratio: float
    coarse_diff: float
    ssim: float


def decode_image_to_rgb(image_str: str) -> Image.Image:
    payload = image_str.strip()
    if "base64," in payload:
        payload = payload.split("base64,", 1)[1]
    raw = base64.b64decode(payload)
    image = Image.open(io.BytesIO(raw))
    return image.convert("RGB")


def diff_bbox(
    before_rgb: Image.Image,
    reference_rgb: Image.Image,
    *,
    threshold: int = 24,
    min_changed_pixels: int = 250,
) -> DiffStats:
    if before_rgb.size != reference_rgb.size:
        reference_rgb = reference_rgb.resize(before_rgb.size)

    diff = ImageChops.difference(before_rgb, reference_rgb)
    diff_gray = ImageOps.grayscale(diff)
    bw = diff_gray.point(lambda p: 255 if p >= threshold else 0, mode="1")
    bbox = bw.getbbox()
    coarse_diff = _coarse_visual_diff(before_rgb, reference_rgb)

    before_arr = np.array(before_rgb.convert("L"))
    ref_arr = np.array(reference_rgb.convert("L"))
    ssim_val = ssim(before_arr, ref_arr, data_range=255)

    if bbox is None:
        return DiffStats(bbox=None, diff_ratio=0.0, coarse_diff=coarse_diff, ssim=ssim_val)

    changed = sum(1 for p in bw.getdata() if p)
    total = bw.size[0] * bw.size[1]
    diff_ratio = changed / total if total else 0.0
    if changed < min_changed_pixels:
        return DiffStats(bbox=None, diff_ratio=diff_ratio, coarse_diff=coarse_diff, ssim=ssim_val)

    x1, y1, x2, y2 = bbox
    return DiffStats(
        bbox=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)),
        diff_ratio=diff_ratio,
        coarse_diff=coarse_diff,
        ssim=ssim_val,
    )


def clamp_bbox(bbox: BoundingBox, *, width: int, height: int, padding: int = 4) -> BoundingBox:
    x1 = max(0.0, bbox.x1 - padding)
    y1 = max(0.0, bbox.y1 - padding)
    x2 = min(float(width), bbox.x2 + padding)
    y2 = min(float(height), bbox.y2 + padding)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def assess_visual_fix(before_stats: DiffStats, after_stats: DiffStats) -> tuple[bool, str]:
    if after_stats.bbox is None:
        return True, "After-render diff disappeared against the reference screenshot."

    if after_stats.ssim >= 0.98 and after_stats.diff_ratio <= 0.001:
        return True, (
            f"After-render is highly similar to reference (SSIM={after_stats.ssim:.4f}, "
            f"diff_ratio={after_stats.diff_ratio:.4f})."
        )

    # 相对改善：修复后 diff 显著低于修复前（Pipeline 在线判据）
    rel_thresh = max(0.001, before_stats.diff_ratio * 0.45)
    if after_stats.diff_ratio <= rel_thresh:
        return True, (
            f"Diff ratio improved from {before_stats.diff_ratio:.4f} to {after_stats.diff_ratio:.4f} "
            f"(threshold={rel_thresh:.4f})."
        )

    if (
        after_stats.ssim >= before_stats.ssim + 0.015
        and after_stats.coarse_diff <= before_stats.coarse_diff * 0.65
    ):
        return True, (
            f"SSIM improved {before_stats.ssim:.4f}->{after_stats.ssim:.4f}, "
            f"coarse_diff {before_stats.coarse_diff:.4f}->{after_stats.coarse_diff:.4f}."
        )

    # 区域修复：diff 绝对下降（局部 patch 生效时常满足）
    abs_drop = before_stats.diff_ratio - after_stats.diff_ratio
    min_drop = max(0.003, before_stats.diff_ratio * 0.025)
    if abs_drop >= min_drop and after_stats.ssim >= before_stats.ssim - 0.005:
        return True, (
            f"Regional diff dropped {before_stats.diff_ratio:.4f}->{after_stats.diff_ratio:.4f} "
            f"(drop={abs_drop:.4f}, min_drop={min_drop:.4f})."
        )

    if (
        abs_drop >= 0.004
        and after_stats.ssim >= before_stats.ssim + 0.004
        and after_stats.coarse_diff <= before_stats.coarse_diff * 0.92
    ):
        return True, (
            f"Regional SSIM/coarse improved with drop={abs_drop:.4f} "
            f"(ssim {before_stats.ssim:.4f}->{after_stats.ssim:.4f})."
        )

    return False, (
        f"No sufficient improvement (before_ratio={before_stats.diff_ratio:.4f}, "
        f"after_ratio={after_stats.diff_ratio:.4f}, before_ssim={before_stats.ssim:.4f}, "
        f"after_ssim={after_stats.ssim:.4f})."
    )


def diff_renders_vs_reference(
    before_b64: str,
    after_b64: str,
    reference_b64: str,
    *,
    crop_bbox: BoundingBox | None = None,
    viewport_width: int = 0,
    viewport_height: int = 0,
) -> tuple[DiffStats, DiffStats]:
    """Compare before/after renders against reference, optionally within a cropped region."""
    if crop_bbox is not None and viewport_width > 0 and viewport_height > 0:
        crop_box = expand_bbox(crop_bbox, 0.25, viewport_width, viewport_height)
        before_b64 = crop_image_base64(before_b64, crop_box)
        after_b64 = crop_image_base64(after_b64, crop_box)
        reference_b64 = crop_image_base64(reference_b64, crop_box)

    before_rgb = decode_image_to_rgb(before_b64)
    after_rgb = decode_image_to_rgb(after_b64)
    reference_rgb = decode_image_to_rgb(reference_b64)
    return diff_bbox(before_rgb, reference_rgb), diff_bbox(after_rgb, reference_rgb)


def _coarse_visual_diff(before_rgb: Image.Image, reference_rgb: Image.Image, *, size: int = 128) -> float:
    before_small = ImageOps.grayscale(before_rgb).resize((size, size))
    reference_small = ImageOps.grayscale(reference_rgb).resize((size, size))
    diff = ImageChops.difference(before_small, reference_small)
    values = list(diff.getdata())
    if not values:
        return 0.0
    return sum(values) / (len(values) * 255.0)


# ---------- 新增裁剪工具函数 ----------
def expand_bbox(bbox: BoundingBox, expand_ratio: float = 0.2, img_width: int = 0, img_height: int = 0) -> BoundingBox:
    width = bbox.width
    height = bbox.height
    pad_x = width * expand_ratio
    pad_y = height * expand_ratio
    x1 = bbox.x1 - pad_x
    y1 = bbox.y1 - pad_y
    x2 = bbox.x2 + pad_x
    y2 = bbox.y2 + pad_y
    if img_width > 0 and img_height > 0:
        x1 = max(0.0, min(x1, float(img_width)))
        y1 = max(0.0, min(y1, float(img_height)))
        x2 = max(0.0, min(x2, float(img_width)))
        y2 = max(0.0, min(y2, float(img_height)))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def union_bbox(bbox1: BoundingBox | None, bbox2: BoundingBox | None) -> BoundingBox | None:
    if bbox1 is None and bbox2 is None:
        return None
    if bbox1 is None:
        return bbox2
    if bbox2 is None:
        return bbox1
    x1 = min(bbox1.x1, bbox2.x1)
    y1 = min(bbox1.y1, bbox2.y1)
    x2 = max(bbox1.x2, bbox2.x2)
    y2 = max(bbox1.y2, bbox2.y2)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def crop_image_base64(base64_str: str, crop_bbox: BoundingBox) -> str:
    img = decode_image_to_rgb(base64_str)
    left = max(0, int(crop_bbox.x1))
    top = max(0, int(crop_bbox.y1))
    right = min(img.width, int(crop_bbox.x2))
    bottom = min(img.height, int(crop_bbox.y2))
    if left >= right or top >= bottom:
        return base64_str
    cropped = img.crop((left, top, right, bottom))
    buffered = io.BytesIO()
    cropped.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")
