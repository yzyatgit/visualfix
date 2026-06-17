"""B2 双图导出：raw → padded → processor resize（与训练一致）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from yzy.data.parquet_b2_localization import _load_b2_image


def _colour_map_n(colour_map: Any) -> int:
    if colour_map is None:
        return 0
    raw = colour_map
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return 0
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return 0
    if isinstance(raw, dict):
        return len(raw)
    return 0


def resize_like_processor(processor: Any, img: Image.Image) -> Image.Image:
    """用与 ``processor`` 相同的 smart_resize 规则得到模型输入分辨率。"""
    ip = processor.image_processor
    w, h = img.size
    if hasattr(ip, "smart_resize"):
        factor = int(getattr(ip, "patch_size", 14)) * int(getattr(ip, "merge_size", 2))
        min_px = int(getattr(ip, "min_pixels", 3136) or 3136)
        max_px = int(getattr(ip, "max_pixels", 262144) or 262144)
        nh, nw = ip.smart_resize(h, w, factor=factor, min_pixels=min_px, max_pixels=max_px)
        if (nw, nh) != (w, h):
            return img.resize((nw, nh), Image.Resampling.BICUBIC)
        return img.copy()
    return img.copy()


def export_sample_images(
    *,
    sample_idx: int,
    outline_png: bytes,
    refer_png: bytes,
    out_dir: Path,
    processor: Any | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """保存 raw / padded / resized（若提供 processor）三联图。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stages: dict[str, dict[str, Any]] = {}

    for name, raw in (("outline", outline_png), ("refer", refer_png)):
        pil_raw = Image.open(__import__("io").BytesIO(raw)).convert("RGB")
        pil_pad = _load_b2_image(raw)
        pil_raw.save(out_dir / f"{name}_raw.png")
        pil_pad.save(out_dir / f"{name}_padded.png")
        entry: dict[str, Any] = {
            "raw": list(pil_raw.size),
            "padded": list(pil_pad.size),
        }
        if processor is not None:
            pil_resized = resize_like_processor(processor, pil_pad)
            pil_resized.save(out_dir / f"{name}_resized.png")
            entry["resized"] = list(pil_resized.size)
        stages[name] = entry

    info = {
        "sample_idx": sample_idx,
        "stages": stages,
    }
    if meta:
        info["meta"] = meta
    (out_dir / "meta.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return info


def row_meta(row: dict[str, Any]) -> dict[str, Any]:
    cm = row.get("colour_map")
    return {
        "depth": row.get("depth"),
        "propagation": row.get("propagation"),
        "n_colours": _colour_map_n(cm),
        "colour_map": cm if isinstance(cm, (dict, str)) else str(cm),
        "source": row.get("_source"),
    }
