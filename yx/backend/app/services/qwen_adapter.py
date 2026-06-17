from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from backend.app.schemas import (
    BoundingBox,
    DetectionResult,
    DOMNode,
    PatchProposal,
    PatchReplacement,
    RenderArtifact,
    TraceCandidate,
    TraceSelection,
    VerificationResult,
)
from backend.app.services.image_utils import clamp_bbox, decode_image_to_rgb, diff_bbox
from backend.app.services.model_adapter import (
    BaseModelAdapter,
    build_patch_proposal,
    css_lines_for_replacements,
    infer_error_type,
    intersection_over_target,
    propose_code_wide_replacements,
)


def safe_json_loads(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class QwenChatModelAdapter(BaseModelAdapter):
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float = 0.2,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls) -> "QwenChatModelAdapter":
        return cls.from_env_with_prefix("")

    @classmethod
    def from_env_with_prefix(cls, prefix: str) -> "QwenChatModelAdapter":
        model = first_env([f"{prefix}MODEL", "VISUALFIX_MODEL"], default="qwen3.5-plus-2026-02-15")
        base_url = first_env(
            [f"{prefix}BASE_URL", "VISUALFIX_BASE_URL"],
            default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        api_key = first_env([f"{prefix}API_KEY", "VISUALFIX_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"])
        if not api_key:
            raise RuntimeError("Missing VISUALFIX_API_KEY (or DASHSCOPE_API_KEY/OPENAI_API_KEY)")

        temperature = float(first_env([f"{prefix}TEMPERATURE", "VISUALFIX_TEMPERATURE"], default="0.2"))
        timeout_s = float(first_env([f"{prefix}TIMEOUT", "VISUALFIX_TIMEOUT"], default="60"))
        return cls(model=model, base_url=base_url, api_key=api_key, temperature=temperature, timeout_s=timeout_s)

    async def detect_issue(
        self,
        prompt: str,
        code: str,
        render_artifact: RenderArtifact,
        reference_images: list[str],
    ) -> DetectionResult:
        _ = code
        fallback_error_type = infer_error_type(prompt)
        bbox: BoundingBox | None = None
        diff_ratio: float | None = None
        if reference_images:
            try:
                reference_rgb = decode_image_to_rgb(reference_images[0])
                current_rgb = decode_image_to_rgb(render_artifact.screenshot_base64)
                stats = diff_bbox(current_rgb, reference_rgb)
                diff_ratio = stats.diff_ratio
                if stats.bbox is not None:
                    viewport = render_artifact.viewport
                    bbox = clamp_bbox(stats.bbox, width=viewport.width, height=viewport.height, padding=6)
            except Exception:
                bbox = None

        system = (
            "You are a frontend visual defect detector. "
            "Return JSON only with keys has_bug, error_type, rationale."
        )
        user = (
            f"Prompt: {prompt}\n"
            f"Viewport: {render_artifact.viewport.width}x{render_artifact.viewport.height}\n"
            f"Reference provided: {bool(reference_images)}\n"
            f"Pixel-diff bbox: {bbox.as_compact_string() if bbox else 'null'}\n"
            f"Pixel-diff ratio: {diff_ratio if diff_ratio is not None else 'null'}"
        )

        data = await self.try_chat_json(system, user)
        has_bug = True
        error_type = fallback_error_type
        rationale = "Model output was unavailable, so detection fell back to engineering heuristics."
        if isinstance(data, dict):
            if isinstance(data.get("has_bug"), bool):
                has_bug = data["has_bug"]
            if isinstance(data.get("error_type"), str) and data["error_type"].strip():
                error_type = data["error_type"].strip()
            if isinstance(data.get("rationale"), str) and data["rationale"].strip():
                rationale = data["rationale"].strip()

        if has_bug and bbox is None:
            nodes = [node for node in render_artifact.flat_nodes if node.tag_name not in {"body"}]
            if nodes:
                bbox = max(nodes, key=lambda n: n.bbox.area).bbox

        return DetectionResult(has_bug=has_bug, bbox=bbox, error_type=error_type, rationale=rationale)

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
        _ = reference_images, annotated_screenshot_base64, current_depth, current_parent_path
        if not candidates:
            return TraceSelection(selected_color=None, selected_path=None, drill="abort")

        system = (
            "You are selecting the color-coded DOM region most likely to contain the visual error. "
            "Return JSON only with keys selected_color, drill, error_type, rationale. "
            'drill must be one of "container", "child", or "abort".'
        )
        cand_text = "\n".join(
            [f"- color={c.color}, path={c.path}, bbox={c.bbox.as_compact_string()}" for c in candidates]
        )
        user = (
            f"Prompt: {prompt}\n"
            f"Target bbox: {target_bbox.as_compact_string()}\n"
            f"Candidates:\n{cand_text}\n"
            'Return {"selected_color": "red", "drill": "container", "error_type": "layout", "rationale": "..."}'
        )
        data = await self.try_chat_json(system, user)
        drill = "container"
        error_type: str | None = None
        if isinstance(data, dict):
            raw_drill = data.get("drill")
            if isinstance(raw_drill, str) and raw_drill.strip() in {"container", "child", "abort"}:
                drill = raw_drill.strip()
            if isinstance(data.get("error_type"), str) and data["error_type"].strip():
                error_type = data["error_type"].strip()
            if isinstance(data.get("selected_color"), str):
                chosen = next(
                    (c for c in candidates if c.color.lower() == data["selected_color"].strip().lower()),
                    None,
                )
                if chosen:
                    return TraceSelection(
                        selected_color=chosen.color,
                        selected_path=chosen.path,
                        drill=drill,
                        error_type=error_type,
                    )

        chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
        return TraceSelection(
            selected_color=chosen.color,
            selected_path=chosen.path,
            drill="container",
            error_type=error_type,
        )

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
        system = (
            "You are a CSS repair assistant. Return JSON only with keys summary, root_cause, replacements. "
            "Each replacement must be an exact old substring from the provided code."
        )
        _ = error_type  # B3 vision_only：与微调一致，不向修复模型传入错误类型
        user = (
            f"Prompt: {prompt}\n"
            f"Target DOM path: {target_node.path}\n"
            f"CSS lines: {css_lines}\n"
            f"Code:\n{code}"
        )
        data = await self.try_chat_json(system, user)
        replacements = parse_replacements(data, code)
        if not replacements:
            replacements = propose_code_wide_replacements(code, error_type)

        summary = value_or_default(data, "summary", f"Generated a minimal patch around {target_node.tag_name}.")
        root_cause = value_or_default(data, "root_cause", f"Likely related to {error_type} around {target_node.path}.")
        return build_patch_proposal(replacements, summary, root_cause)

    async def propose_end_to_end_fix(
        self,
        prompt: str,
        code: str,
        render_artifact: RenderArtifact,
        reference_images: list[str],
    ) -> PatchProposal:
        _ = render_artifact, reference_images
        error_type = infer_error_type(prompt)
        system = (
            "You are an end-to-end frontend visual repair model. "
            "Given screenshots plus HTML/CSS, return only the minimal CSS patch as JSON with summary, root_cause, replacements."
        )
        user = (
            f"Prompt: {prompt}\n"
            f"Inferred error type: {error_type}\n"
            f"Reference images count: {len(reference_images)}\n"
            f"Code:\n{code}"
        )
        data = await self.try_chat_json(system, user)
        replacements = parse_replacements(data, code)
        if not replacements:
            replacements = propose_code_wide_replacements(code, error_type)

        css_lines = css_lines_for_replacements(code, replacements)
        summary = value_or_default(data, "summary", "End-to-end mode produced a direct CSS patch.")
        root_cause = value_or_default(data, "root_cause", f"Likely overall-page {error_type}; matched CSS lines {css_lines}.")
        return build_patch_proposal(replacements, summary, root_cause)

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
        fixed = before_render.screenshot_base64 != after_render.screenshot_base64
        before_ratio: float | None = None
        after_ratio: float | None = None
        rationale = "Verification fell back to deterministic screenshot-diff metrics."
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
                before_ratio = before_stats.diff_ratio
                after_ratio = after_stats.diff_ratio
            except Exception:
                pass

        system = "You are a visual verification model. Return JSON only with fixed and rationale."
        user = (
            f"Prompt: {prompt}\n"
            f"Error type: {error_type}\n"
            f"Reference provided: {bool(reference_images)}\n"
            f"Before diff ratio: {before_ratio if before_ratio is not None else 'null'}\n"
            f"After diff ratio: {after_ratio if after_ratio is not None else 'null'}\n"
            f"Deterministic fixed: {fixed}"
        )
        data = await self.try_chat_json(system, user)
        rationale = "Verification fell back to deterministic screenshot-diff metrics."
        if isinstance(data, dict):
            if isinstance(data.get("fixed"), bool):
                fixed = data["fixed"]
            if isinstance(data.get("rationale"), str) and data["rationale"].strip():
                rationale = data["rationale"].strip()
        return VerificationResult(fixed=fixed, rationale=rationale)

    async def try_chat_json(self, system: str, user: str) -> dict[str, Any] | None:
        try:
            return await asyncio.to_thread(self.chat_json_sync, system, user)
        except Exception:
            return None

    def chat_json_sync(self, system: str, user: str) -> dict[str, Any] | None:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Qwen HTTPError {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Qwen URLError: {error.reason}") from error

        outer = json.loads(raw)
        choices = outer.get("choices")
        if not isinstance(choices, list) or not choices:
            return None

        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str):
            return None
        return safe_json_loads(content)


def parse_replacements(data: dict[str, Any] | None, code: str) -> list[PatchReplacement]:
    replacements: list[PatchReplacement] = []
    if not isinstance(data, dict):
        return replacements

    raw_repls = data.get("replacements")
    if not isinstance(raw_repls, list):
        return replacements

    for item in raw_repls[:3]:
        if not isinstance(item, dict):
            continue
        old = item.get("old")
        new = item.get("new")
        if not isinstance(old, str) or not isinstance(new, str):
            continue
        if old and old in code and old != new:
            replacements.append(PatchReplacement(old=old, new=new))
    return replacements


def value_or_default(data: dict[str, Any] | None, key: str, default: str) -> str:
    if isinstance(data, dict) and isinstance(data.get(key), str) and data[key].strip():
        return data[key].strip()
    return default


def first_env(keys: list[str], default: str | None = None) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default
