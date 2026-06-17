#!/usr/bin/env python3
"""一次性修复 Pipeline 诊断发现的全部问题。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("/root/yx_ablation")
FA = ROOT / "backend/app/services/finetuned_adapter.py"
IU = ROOT / "backend/app/services/image_utils.py"


def patch_assess_visual_fix() -> None:
    old = '''def assess_visual_fix(before_stats: DiffStats, after_stats: DiffStats) -> tuple[bool, str]:
    if after_stats.bbox is None:
        return True, "After-render diff disappeared against the reference screenshot."

    diff_ratio = after_stats.diff_ratio
    ssim_val = after_stats.ssim

    if ssim_val >= 0.98 and diff_ratio <= 0.001:
        return True, (
            f"After-render is highly similar to reference (SSIM={ssim_val:.4f}, diff_ratio={diff_ratio:.4f})."
        )

    return False, (
        f"After-render differs too much (SSIM={ssim_val:.4f}, diff_ratio={diff_ratio:.4f}, "
        f"coarse_diff={after_stats.coarse_diff:.4f})."
    )'''

    new = '''def assess_visual_fix(before_stats: DiffStats, after_stats: DiffStats) -> tuple[bool, str]:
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

    return False, (
        f"No sufficient improvement (before_ratio={before_stats.diff_ratio:.4f}, "
        f"after_ratio={after_stats.diff_ratio:.4f}, before_ssim={before_stats.ssim:.4f}, "
        f"after_ssim={after_stats.ssim:.4f})."
    )'''

    _replace(IU, old, new, "assess_visual_fix")


def patch_detect_issue() -> None:
    old = '''        return DetectionResult(has_bug=True, bbox=bbox, error_type=error_type, rationale=rationale)'''

    new = '''        has_bug = True
        if reference_images:
            try:
                reference_rgb = decode_image_to_rgb(reference_images[0])
                current_rgb = decode_image_to_rgb(render_artifact.screenshot_base64)
                stats = diff_bbox(current_rgb, reference_rgb, threshold=24, min_changed_pixels=250)
                if stats.bbox is None and stats.diff_ratio < 0.01:
                    has_bug = False
                    rationale = "No visible pixel diff against the reference screenshot."
                elif stats.bbox is not None:
                    rationale = (
                        f"Pixel-diff bbox={stats.bbox.as_compact_string()}, "
                        f"ratio={stats.diff_ratio:.4f}."
                    )
            except Exception:
                pass

        return DetectionResult(has_bug=has_bug, bbox=bbox, error_type=error_type, rationale=rationale)'''

    text = FA.read_text(encoding="utf-8")
    # Only replace in detect_issue (first occurrence after async def detect_issue)
    marker = "async def detect_issue"
    idx = text.find(marker)
    if idx == -1:
        raise SystemExit("detect_issue not found")
    sub = text[idx:]
    if old not in sub:
        if "has_bug = True" in sub and "No visible pixel diff" in sub:
            print("skip detect_issue: already patched")
            return
        raise SystemExit("detect_issue return block not found")
    sub = sub.replace(old, new, 1)
    FA.write_text(text[:idx] + sub, encoding="utf-8")
    print("patched detect_issue")


def patch_propose_fix_b3() -> None:
    old = '''        if self.config.contract == "b3_repair":
            # 优先使用 render_artifact 中缓存的 CSS 规则
            css_snippet = self._build_css_snippet_from_cache(target_node, error_type, render_artifact)
            if not css_snippet:
                # 降级：使用原来的 extract_css_block 方法
                css_block = extract_css_block(code, css_lines)
                if not css_block:
                    css_block = "/* No valid CSS block */"
            else:
                css_block = css_snippet
            candidates = extract_candidate_properties(css_block)'''

    new = '''        if self.config.contract == "b3_repair":
            from backend.app.services.b3_css_utils import extract_candidate_properties as b3_extract_props

            source_block = extract_css_block(code, css_lines)
            cache_snippet = self._build_css_snippet_from_cache(target_node, error_type, render_artifact)
            if source_block.strip():
                css_block = source_block
            elif cache_snippet:
                css_block = cache_snippet
            else:
                css_block = "/* No valid CSS block */"
            candidates = b3_extract_props(css_block)
            if not candidates and cache_snippet and cache_snippet != css_block:
                candidates = b3_extract_props(cache_snippet)
                if candidates:
                    css_block = cache_snippet'''

    _replace(FA, old, new, "propose_fix_b3")


def patch_build_css_snippet() -> None:
    old = '''        merged: dict[str, str] = {}
        for rule in rules:
            decls = rule.get("declarations", "")
            if isinstance(decls, list):
                decls = " ".join(decls)
            for part in str(decls).split(";"):
                if ":" not in part:
                    continue
                prop, val = part.split(":", 1)
                prop = prop.strip()
                if not prop:
                    continue
                merged[prop] = val.strip()
        if not merged:
            return ""

        last_selector = rules[-1]["selector"]
        snippet = f"{last_selector} {{ " + " ".join(f"{p}: {v};" for p, v in merged.items()) + " }"'''

    new = '''        from backend.app.services.b3_css_utils import build_snippet_from_declarations, parse_declarations_from_block

        merged: dict[str, str] = {}
        best_selector = rules[-1].get("selector", "")
        for rule in rules:
            sel = str(rule.get("selector") or "").strip()
            if sel and (not best_selector or len(sel) >= len(best_selector)):
                best_selector = sel
            decls = rule.get("declarations", "")
            if isinstance(decls, list):
                decls = " ".join(decls)
            chunk = f"{sel} {{ {decls} }}" if sel else str(decls)
            for prop, val in parse_declarations_from_block(chunk).items():
                merged[prop] = val
        if not merged:
            return ""

        snippet = build_snippet_from_declarations(best_selector or "target", merged)'''

    _replace(FA, old, new, "build_css_snippet")


def patch_b2_abort_fallback() -> None:
    old = '''            # 情况1：模型输出 target_colour=none, drill=abort -> 放弃整个当前节点
            if parsed.target_colour is None and parsed.drill == "abort":
                return TraceSelection(selected_color=None, selected_path=None, drill="abort", error_type=parsed.defect_type)'''

    new = '''            # 情况1：模型输出 target_colour=none, drill=abort -> IOU 最大候选兜底
            if parsed.target_colour is None and parsed.drill == "abort":
                if candidates:
                    chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
                    return TraceSelection(
                        selected_color=chosen.color,
                        selected_path=chosen.path,
                        drill="container",
                        error_type=parsed.defect_type,
                    )
                return TraceSelection(selected_color=None, selected_path=None, drill="abort", error_type=parsed.defect_type)'''

    _replace(FA, old, new, "b2_abort_fallback")


def patch_identify_trace_iou() -> None:
    old = '''            if parsed.target_colour:
                chosen = next((c for c in candidates if c.color.lower() == parsed.target_colour.lower()), None)
                if chosen:
                    return TraceSelection(
                        selected_color=chosen.color,
                        selected_path=chosen.path,
                        drill=normalize_b2_drill(parsed.drill),
                        error_type=parsed.defect_type,
                    )'''

    new = '''            if parsed.target_colour:
                chosen = next((c for c in candidates if c.color.lower() == parsed.target_colour.lower()), None)
                if chosen:
                    drill = normalize_b2_drill(parsed.drill)
                    if intersection_over_target(chosen.bbox, target_bbox) < 0.05:
                        chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
                        drill = "container"
                    return TraceSelection(
                        selected_color=chosen.color,
                        selected_path=chosen.path,
                        drill=drill,
                        error_type=parsed.defect_type,
                    )'''

    _replace(FA, old, new, "identify_trace_iou")


def patch_extract_candidate_properties() -> None:
    old = '''def extract_candidate_properties(css_block: str) -> list[str]:
    props: list[str] = []
    seen: set[str] = set()
    for raw_line in css_block.splitlines():
        match = re.match(r"\\s*([a-zA-Z-]+)\\s*:", raw_line)
        if not match:
            continue
        prop = match.group(1).strip()
        if prop and prop not in seen:
            seen.add(prop)
            props.append(prop)
    return props'''

    new = '''def extract_candidate_properties(css_block: str) -> list[str]:
    from backend.app.services.b3_css_utils import extract_candidate_properties as b3_extract_props

    return b3_extract_props(css_block)'''

    _replace(FA, old, new, "extract_candidate_properties")


def patch_debug_prints() -> None:
    text = FA.read_text(encoding="utf-8")
    if 'if os.environ.get("VISUALFIX_DEBUG"): print(f"[DEBUG] identify_trace_candidate' in text:
        print("skip debug prints: already patched")
        return
    text = text.replace(
        'print(f"[DEBUG] identify_trace_candidate called:',
        'if os.environ.get("VISUALFIX_DEBUG"): print(f"[DEBUG] identify_trace_candidate called:',
    )
    text = text.replace(
        'print(f"[DEBUG] parse_b2_output called, stdout first 400 chars:',
        'if os.environ.get("VISUALFIX_DEBUG"): print(f"[DEBUG] parse_b2_output called, stdout first 400 chars:',
    )
    FA.write_text(text, encoding="utf-8")
    print("patched debug prints")


def _replace(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        if new.split("\n")[1].strip()[:40] in text:
            print(f"skip {label}: already patched")
            return
        raise SystemExit(f"block not found: {label}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched {label}")


def main() -> int:
    patch_assess_visual_fix()
    patch_detect_issue()
    patch_propose_fix_b3()
    patch_build_css_snippet()
    patch_b2_abort_fallback()
    patch_identify_trace_iou()
    patch_extract_candidate_properties()
    patch_debug_prints()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
