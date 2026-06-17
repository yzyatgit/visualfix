from __future__ import annotations

import re
from abc import ABC, abstractmethod

from backend.app.schemas import (
    BoundingBox,
    DOMNode,
    DetectionResult,
    PatchProposal,
    PatchReplacement,
    RenderArtifact,
    TraceCandidate,
    TraceSelection,
    VerificationResult,
)
from backend.app.services.image_utils import clamp_bbox, decode_image_to_rgb, diff_bbox


class BaseModelAdapter(ABC):
    @abstractmethod
    async def detect_issue(self, prompt: str, code: str, render_artifact: RenderArtifact, reference_images: list[str]) -> DetectionResult:
        raise NotImplementedError

    @abstractmethod
    async def identify_trace_candidate(
        self,
        prompt: str,
        reference_images: list[str],
        target_bbox: BoundingBox,
        candidates: list[TraceCandidate],
        annotated_screenshot_base64: str,
        current_depth: int = 0,
        current_parent_path: str = "",
    ) -> TraceSelection:
        raise NotImplementedError

    @abstractmethod
    async def propose_fix(
        self,
        prompt: str,
        code: str,
        target_node: DOMNode,
        error_type: str,
        css_lines: str,
        render_artifact: RenderArtifact | None = None,
        reference_images: list[str] | None = None,
    ) -> PatchProposal:
        raise NotImplementedError

    @abstractmethod
    async def propose_end_to_end_fix(
        self,
        prompt: str,
        code: str,
        render_artifact: RenderArtifact,
        reference_images: list[str],
    ) -> PatchProposal:
        raise NotImplementedError

    @abstractmethod
    async def verify_fix(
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
        raise NotImplementedError


class MockModelAdapter(BaseModelAdapter):
    async def detect_issue(self, prompt: str, code: str, render_artifact: RenderArtifact, reference_images: list[str]) -> DetectionResult:
        _ = code
        error_type = infer_error_type(prompt)
        if reference_images:
            try:
                reference_rgb = decode_image_to_rgb(reference_images[0])
                current_rgb = decode_image_to_rgb(render_artifact.screenshot_base64)
                stats = diff_bbox(current_rgb, reference_rgb)
                if stats.bbox is None:
                    # 即使没有差异，也返回全视口 bbox（表示无 bug）
                    bbox = BoundingBox(x1=0, y1=0, x2=render_artifact.viewport.width, y2=render_artifact.viewport.height)
                    return DetectionResult(has_bug=False, bbox=bbox, error_type=error_type, rationale="No visible difference against the reference screenshot.")
                viewport = render_artifact.viewport
                bbox = clamp_bbox(stats.bbox, width=viewport.width, height=viewport.height, padding=6)
                return DetectionResult(
                    has_bug=True,
                    bbox=bbox,
                    error_type=error_type,
                    rationale="Mock detector used pixel diff between the rendered screenshot and the reference screenshot.",
                )
            except Exception:
                pass

        target = pick_target_node(prompt, render_artifact.flat_nodes)
        return DetectionResult(
            has_bug=True,
            bbox=target.bbox,
            error_type=error_type,
            rationale="Mock detector fell back to prompt-guided target-node guessing because no valid screenshot diff was available.",
        )

    async def identify_trace_candidate(
        self,
        prompt: str,
        reference_images: list[str],
        target_bbox: BoundingBox,
        candidates: list[TraceCandidate],
        annotated_screenshot_base64: str,
        current_depth: int = 0,
        current_parent_path: str = "",
    ) -> TraceSelection:
        _ = prompt, reference_images, annotated_screenshot_base64, current_depth, current_parent_path
        chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
        return TraceSelection(selected_color=chosen.color, selected_path=chosen.path, drill="container")

    async def propose_fix(
        self,
        prompt: str,
        code: str,
        target_node: DOMNode,
        error_type: str,
        css_lines: str,
        render_artifact: RenderArtifact | None = None,
        reference_images: list[str] | None = None,
    ) -> PatchProposal:
        _ = render_artifact, reference_images
        replacements = propose_minimal_css_replacements(code, css_lines, error_type)
        if not replacements:
            replacements = propose_code_wide_replacements(code, error_type)

        return build_patch_proposal(
            replacements=replacements,
            summary=f"Minimal patch proposal for `{target_node.tag_name}`.",
            root_cause=f"Likely caused by `{error_type}` around {target_node.path} (CSS lines {css_lines}).",
        )

    async def propose_end_to_end_fix(
        self,
        prompt: str,
        code: str,
        render_artifact: RenderArtifact,
        reference_images: list[str],
    ) -> PatchProposal:
        _ = render_artifact, reference_images
        error_type = infer_error_type(prompt)
        replacements = propose_code_wide_replacements(code, error_type)
        return build_patch_proposal(
            replacements=replacements,
            summary="End-to-end repair mode directly generated a CSS patch from screenshots plus code.",
            root_cause=f"Likely `{error_type}` inferred from the prompt and the overall page appearance.",
        )

    async def verify_fix(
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
        )


def build_patch_proposal(replacements: list[PatchReplacement], summary: str, root_cause: str) -> PatchProposal:
    diff_lines: list[str] = []
    for replacement in replacements:
        diff_lines.append(f"- {replacement.old}")
        diff_lines.append(f"+ {replacement.new}")

    return PatchProposal(
        diff="\n".join(diff_lines),
        replacements=replacements,
        summary=summary,
        root_cause=root_cause,
    )


def propose_minimal_css_replacements(code: str, css_lines: str, error_type: str) -> list[PatchReplacement]:
    range_match = re.fullmatch(r"(\d+)-(\d+)", css_lines.strip())
    if not range_match:
        return []

    start_line = int(range_match.group(1))
    end_line = int(range_match.group(2))
    if start_line <= 0 or end_line < start_line:
        return []

    lines = code.splitlines()
    start_idx = max(0, start_line - 1)
    end_idx = min(len(lines), end_line)
    block = lines[start_idx:end_idx]

    def replace_line(predicate, transform) -> list[PatchReplacement]:
        for line in block:
            if predicate(line):
                new_line = transform(line)
                if new_line != line:
                    return [PatchReplacement(old=line, new=new_line)]
        return []

    if error_type == "stacking":
        return replace_line(lambda l: "z-index" in l, lambda l: re.sub(r"z-index\s*:\s*\d+", "z-index: 10", l))

    if error_type == "style":
        return replace_line(
            lambda l: "opacity" in l or "color" in l,
            lambda l: re.sub(r"opacity\s*:\s*(0(\.\d+)?|1\.0+)", "opacity: 1", l),
        )

    if error_type == "size":
        found = replace_line(lambda l: "overflow" in l, lambda l: re.sub(r"overflow\s*:\s*hidden", "overflow: visible", l))
        if found:
            return found

    return replace_line(
        lambda l: re.search(r"\b(padding|gap|width|max-width)\s*:\s*[\d.]+(px|rem|%)", l) is not None,
        lambda l: shrink_first_numeric_css_value(l, delta=8),
    )


def propose_code_wide_replacements(code: str, error_type: str) -> list[PatchReplacement]:
    replacements: list[PatchReplacement] = []
    if error_type == "stacking" and "z-index" in code:
        match = re.search(r"z-index\s*:\s*\d+\s*;", code)
        if match:
            old = match.group(0)
            replacements.append(PatchReplacement(old=old, new="z-index: 10;"))
            return replacements

    candidates = [
        ("padding: 14px 18px;", "padding: 12px 16px;"),
        ("width: min(560px, 100%);", "width: min(520px, 100%);"),
        ("padding: 32px;", "padding: 28px;"),
        ("gap: 12px;", "gap: 8px;"),
        ("box-shadow: 0 18px 60px rgba(124, 71, 35, 0.16);", "box-shadow: 0 14px 42px rgba(124, 71, 35, 0.14);"),
    ]
    for old, new in candidates:
        if old in code:
            replacements.append(PatchReplacement(old=old, new=new))
            break

    return replacements


def shrink_first_numeric_css_value(line: str, delta: int) -> str:
    def repl(match: re.Match[str]) -> str:
        value = match.group(1)
        unit = match.group(2)
        try:
            next_value = max(0, int(float(value)) - delta)
            return f"{next_value}{unit}"
        except Exception:
            return match.group(0)

    return re.sub(r"(\d+(?:\.\d+)?)(px|rem|%)", repl, line, count=1)


def pick_target_node(prompt: str, nodes: list[DOMNode]) -> DOMNode:
    lower_prompt = prompt.lower()
    for node in nodes:
        classes = " ".join(node.classes).lower()
        if ("button" in lower_prompt or "按钮" in prompt) and node.tag_name == "button":
            return node
        if ("title" in lower_prompt or "标题" in prompt) and node.tag_name in {"h1", "h2", "h3"}:
            return node
        if "card" in classes or "primary" in classes:
            return node

    content_nodes = [node for node in nodes if node.tag_name not in {"body", "main"}]
    return max(content_nodes or nodes, key=lambda node: node.bbox.area)


def infer_error_type(prompt: str) -> str:
    lower = prompt.lower()
    if "遮挡" in prompt or "z-index" in lower or "stack" in lower:
        return "stacking"
    if "颜色" in prompt or "白底白字" in prompt or "style" in lower:
        return "style"
    if "溢出" in prompt or "裁剪" in prompt or "overflow" in lower or "size" in lower:
        return "size"
    if "missing" in lower or "缺失" in prompt:
        return "missing"
    return "layout"


def intersection_over_target(candidate_bbox: BoundingBox, target_bbox: BoundingBox) -> float:
    x1 = max(candidate_bbox.x1, target_bbox.x1)
    y1 = max(candidate_bbox.y1, target_bbox.y1)
    x2 = min(candidate_bbox.x2, target_bbox.x2)
    y2 = min(candidate_bbox.y2, target_bbox.y2)
    if x2 <= x1 or y2 <= y1 or target_bbox.area <= 0:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    return intersection / target_bbox.area


def css_lines_for_replacements(code: str, replacements: list[PatchReplacement]) -> str:
    lines = code.splitlines()
    matched: list[int] = []
    for replacement in replacements:
        for index, line in enumerate(lines, start=1):
            if replacement.old.strip() and replacement.old.strip() in line:
                matched.append(index)
                break
    if not matched:
        return "unknown"
    return f"{min(matched)}-{max(matched)}"
