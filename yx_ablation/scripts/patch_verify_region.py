#!/usr/bin/env python3
"""区域裁剪 verify：在 target_bbox 内比较 before/after vs reference，避免全页 diff 淹没局部修复。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path("/root/yx_ablation")
IU = ROOT / "backend/app/services/image_utils.py"
FA = ROOT / "backend/app/services/finetuned_adapter.py"
MA = ROOT / "backend/app/services/model_adapter.py"
PL = ROOT / "backend/app/services/pipeline.py"


def _replace(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        if new.strip()[:60] in text:
            print(f"[skip] {label} already patched")
            return
        raise SystemExit(f"[fail] {label}: anchor not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {label}")


def patch_image_utils() -> None:
    old = '''    return False, (
        f"No sufficient improvement (before_ratio={before_stats.diff_ratio:.4f}, "
        f"after_ratio={after_stats.diff_ratio:.4f}, before_ssim={before_stats.ssim:.4f}, "
        f"after_ssim={after_stats.ssim:.4f})."
    )


def _coarse_visual_diff'''

    new = '''    # 区域修复：diff 绝对下降（局部 patch 生效时常满足）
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


def _coarse_visual_diff'''

    _replace(IU, old, new, "image_utils assess + diff_renders_vs_reference")


def patch_finetuned_verify() -> None:
    old = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
    ) -> VerificationResult:
        _ = prompt, error_type
        fixed = before_render.screenshot_base64 != after_render.screenshot_base64
        rationale = "Verification fell back to screenshot-diff heuristics."
        if reference_images:
            try:
                reference_rgb = decode_image_to_rgb(reference_images[0])
                before_rgb = decode_image_to_rgb(before_render.screenshot_base64)
                after_rgb = decode_image_to_rgb(after_render.screenshot_base64)
                before_stats = diff_bbox(before_rgb, reference_rgb)
                after_stats = diff_bbox(after_rgb, reference_rgb)
                fixed, rationale = assess_visual_fix(before_stats, after_stats)
            except Exception:
                pass
        return VerificationResult(fixed=fixed, rationale=rationale)'''

    new = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
        *,
        target_bbox: BoundingBox | None = None,
    ) -> VerificationResult:
        _ = prompt, error_type
        fixed = before_render.screenshot_base64 != after_render.screenshot_base64
        rationale = "Verification fell back to screenshot-diff heuristics."
        if reference_images:
            try:
                from backend.app.services.image_utils import diff_renders_vs_reference

                vp = before_render.viewport
                before_stats, after_stats = diff_renders_vs_reference(
                    before_render.screenshot_base64,
                    after_render.screenshot_base64,
                    reference_images[0],
                    crop_bbox=target_bbox,
                    viewport_width=vp.width,
                    viewport_height=vp.height,
                )
                fixed, rationale = assess_visual_fix(before_stats, after_stats)
            except Exception:
                pass
        return VerificationResult(fixed=fixed, rationale=rationale)'''

    _replace(FA, old, new, "finetuned verify_fix region")

    old_imp = '''    assess_visual_fix, clamp_bbox, decode_image_to_rgb, diff_bbox,
    expand_bbox, crop_image_base64  # 新增'''
    new_imp = '''    assess_visual_fix, clamp_bbox, decode_image_to_rgb, diff_bbox,
    expand_bbox, crop_image_base64, diff_renders_vs_reference  # 新增'''
    _replace(FA, old_imp, new_imp, "finetuned imports")


def patch_model_adapter() -> None:
    old_sig = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
    ) -> VerificationResult:
        raise NotImplementedError'''
    new_sig = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
        *,
        target_bbox: BoundingBox | None = None,
    ) -> VerificationResult:
        _ = target_bbox
        raise NotImplementedError'''
    _replace(MA, old_sig, new_sig, "base verify_fix sig")

    old_mock = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
    ) -> VerificationResult:
        _ = prompt, error_type
        if reference_images:
            try:
                reference_rgb = decode_image_to_rgb(reference_images[0])
                before_rgb = decode_image_to_rgb(before_render.screenshot_base64)
                after_rgb = decode_image_to_rgb(after_render.screenshot_base64)
                before_stats = diff_bbox(before_rgb, reference_rgb)
                after_stats = diff_bbox(after_rgb, reference_rgb)
                fixed = after_stats.bbox is None or after_stats.diff_ratio <= max(0.001, before_stats.diff_ratio * 0.45)
                return VerificationResult(
                    fixed=fixed,
                    rationale="Verification used the diff ratio change between before/after renders and the reference screenshot.",
                )
            except Exception:
                pass

        fixed = before_render.screenshot_base64 != after_render.screenshot_base64
        return VerificationResult(
            fixed=fixed,
            rationale="Verification fell back to checking whether the rendered screenshot changed.",
        )'''
    new_mock = '''    async def verify_fix(
        self,
        prompt: str,
        before_render: RenderArtifact,
        after_render: RenderArtifact,
        error_type: str,
        reference_images: list[str],
        *,
        target_bbox: BoundingBox | None = None,
    ) -> VerificationResult:
        _ = prompt, error_type
        if reference_images:
            try:
                from backend.app.services.image_utils import assess_visual_fix, diff_renders_vs_reference

                vp = before_render.viewport
                before_stats, after_stats = diff_renders_vs_reference(
                    before_render.screenshot_base64,
                    after_render.screenshot_base64,
                    reference_images[0],
                    crop_bbox=target_bbox,
                    viewport_width=vp.width,
                    viewport_height=vp.height,
                )
                fixed, rationale = assess_visual_fix(before_stats, after_stats)
                return VerificationResult(fixed=fixed, rationale=rationale)
            except Exception:
                pass

        fixed = before_render.screenshot_base64 != after_render.screenshot_base64
        return VerificationResult(
            fixed=fixed,
            rationale="Verification fell back to checking whether the rendered screenshot changed.",
        )'''
    _replace(MA, old_mock, new_mock, "mock verify_fix region")


def patch_pipeline() -> None:
    old = '''            verification = await self.repair_model_adapter.verify_fix(
                prompt=request.prompt,
                before_render=current_render,
                after_render=candidate_render,
                error_type=detection.error_type,
                reference_images=request.screenshots,
            )'''
    new = '''            from backend.app.services.image_utils import union_bbox

            verify_bbox = union_bbox(detection.bbox, target_node.bbox)
            verification = await self.repair_model_adapter.verify_fix(
                prompt=request.prompt,
                before_render=current_render,
                after_render=candidate_render,
                error_type=detection.error_type,
                reference_images=request.screenshots,
                target_bbox=verify_bbox,
            )'''
    _replace(PL, old, new, "pipeline verify target_bbox")


def main() -> None:
    patch_image_utils()
    patch_finetuned_verify()
    patch_model_adapter()
    patch_pipeline()
    import py_compile

    for p in (IU, FA, MA, PL):
        py_compile.compile(str(p), doraise=True)
    print("all patches applied")


if __name__ == "__main__":
    main()
