from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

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
from backend.app.services.image_utils import (
    assess_visual_fix, clamp_bbox, decode_image_to_rgb, diff_bbox,
    expand_bbox, crop_image_base64, diff_renders_vs_reference  # 新增
)
from backend.app.services.model_adapter import BaseModelAdapter, build_patch_proposal, infer_error_type, intersection_over_target

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LINE_FIX_SCRIPT = str(REPO_ROOT / "scripts" / "infer_lora_vl.py")
DEFAULT_B2_SCRIPT = str(REPO_ROOT / "scripts" / "infer_lora_b2_localize_web.py")
DEFAULT_B3_SCRIPT = str(REPO_ROOT / "scripts" / "infer_lora_b3_repair_web.py")


@dataclass(frozen=True)
class FinetunedAdapterConfig:
    role_name: str
    base_model_path: str
    adapter_path: str
    contract: str
    inference_script_path: str
    python_bin: str
    timeout_s: int
    image_max_pixels: int

    @property
    def summary(self) -> str:
        return f"finetuned:{self.role_name}:{self.adapter_path}:{self.contract}"


@dataclass(frozen=True)
class SlotMetadata:
    task: str
    contract: str
    infer_script: str | None
    image_max_pixels: int | None


@dataclass(frozen=True)
class ParsedLineFix:
    error_type: str
    line_num: int
    line_fix: str


@dataclass(frozen=True)
class ParsedB2Localization:
    target_colour: str | None
    drill: str
    defect_type: str | None


@dataclass(frozen=True)
class ParsedB3RepairEdit:
    property_name: str
    old_value: str
    new_value: str


@dataclass(frozen=True)
class ParsedB3Repair:
    edits: list[ParsedB3RepairEdit]


class FinetunedAdapter(BaseModelAdapter):
    def __init__(self, config: FinetunedAdapterConfig) -> None:
        self.config = config

    @classmethod
    def from_env_with_prefix(cls, prefix: str, *, role_name: str) -> "FinetunedAdapter":
        base_model_path = first_env([f"{prefix}BASE_MODEL_PATH", "VISUALFIX_BASE_MODEL_PATH"])
        adapter_path = first_env([f"{prefix}ADAPTER_PATH", "VISUALFIX_ADAPTER_PATH"])
        python_bin = first_env([f"{prefix}PYTHON_BIN", "VISUALFIX_PYTHON_BIN"], default="python") or "python"
        timeout_s = int(first_env([f"{prefix}TIMEOUT", "VISUALFIX_TIMEOUT"], default="600") or "600")

        if not base_model_path:
            raise RuntimeError(f"Missing {prefix}BASE_MODEL_PATH for finetuned adapter.")
        if not adapter_path:
            raise RuntimeError(f"Missing {prefix}ADAPTER_PATH for finetuned adapter.")

        slot_meta = load_slot_metadata(Path(adapter_path))
        contract = (first_env([f"{prefix}FINETUNED_CONTRACT", "VISUALFIX_FINETUNED_CONTRACT"]) or slot_meta.contract).strip().lower()
        if contract == "line_fix":
            script_path = first_env([f"{prefix}INFERENCE_SCRIPT_PATH", "VISUALFIX_INFERENCE_SCRIPT_PATH"]) or default_script_for_contract(contract)
        else:
            script_path = first_env([f"{prefix}INFERENCE_SCRIPT_PATH"]) or default_script_for_contract(contract)
        image_max_pixels = int(first_env([f"{prefix}IMAGE_MAX_PIXELS", "VISUALFIX_IMAGE_MAX_PIXELS"], default=str(slot_meta.image_max_pixels or 262144)) or str(slot_meta.image_max_pixels or 262144))

        config = FinetunedAdapterConfig(
            role_name=role_name,
            base_model_path=base_model_path,
            adapter_path=adapter_path,
            contract=contract,
            inference_script_path=script_path,
            python_bin=python_bin,
            timeout_s=timeout_s,
            image_max_pixels=image_max_pixels,
        )
        adapter = cls(config)
        adapter.ensure_ready()
        return adapter

    def ensure_ready(self) -> None:
        base_model = Path(self.config.base_model_path)
        adapter = Path(self.config.adapter_path)
        script = Path(self.config.inference_script_path)
        if not base_model.exists():
            raise RuntimeError(f"Base model path does not exist: {base_model}")
        if not adapter.exists():
            raise RuntimeError(f"Adapter path does not exist: {adapter}")
        if not (adapter / "adapter_config.json").exists():
            raise RuntimeError(f"Adapter directory is missing adapter_config.json: {adapter}")
        if not script.exists():
            raise RuntimeError(f"Inference script does not exist: {script}")

    async def detect_issue(self, prompt: str, code: str, render_artifact: RenderArtifact, reference_images: list[str]) -> DetectionResult:
        bbox = compute_bbox_from_reference(render_artifact, reference_images)
        error_type = infer_error_type(prompt)
        rationale = "Detection used pixel-diff or whole-viewport bbox."

        if self.config.contract == "line_fix" and reference_images:
            try:
                parsed = await asyncio.to_thread(self.run_line_fix_script, code, render_artifact.screenshot_base64, reference_images[0])
                if parsed.error_type:
                    error_type = parsed.error_type
                    rationale = "Issue type inferred from slot_1 line-fix output."
            except Exception:
                pass

        has_bug = True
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
        if os.environ.get("VISUALFIX_DEBUG"): print(f"[DEBUG] identify_trace_candidate called: contract={self.config.contract}, has_ref={bool(reference_images)}", flush=True)
        # ... 打印候选信息 ...
        if self.config.contract == "b2_localize" and reference_images:
            parsed = await asyncio.to_thread(
                self.run_b2_script,
                annotated_screenshot_base64,
                reference_images[0],
                candidates,
                current_depth,
                current_parent_path,
            )
            
            # 情况1：模型输出 target_colour=none, drill=abort -> IOU 最大候选兜底
            if parsed.target_colour is None and parsed.drill == "abort":
                if candidates:
                    chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
                    return TraceSelection(
                        selected_color=chosen.color,
                        selected_path=chosen.path,
                        drill="container",
                        error_type=parsed.defect_type,
                    )
                return TraceSelection(selected_color=None, selected_path=None, drill="abort", error_type=parsed.defect_type)
            
            # 情况2：模型输出 target_colour 有值且 drill=abort -> 排除该子节点
            if parsed.drill == "abort" and parsed.target_colour:
                chosen = next((c for c in candidates if c.color.lower() == parsed.target_colour.lower()), None)
                if chosen:
                    return TraceSelection(selected_color=chosen.color, selected_path=chosen.path, drill="abort", error_type=parsed.defect_type)
                else:
                    # 颜色不匹配，视为放弃整个节点
                    return TraceSelection(selected_color=None, selected_path=None, drill="abort", error_type=parsed.defect_type)
            
            # 正常 child / container
            if parsed.target_colour:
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
                    )
            # 其他情况（模型未返回颜色但有 drill）
            return TraceSelection(
                selected_color=None,
                selected_path=None,
                drill=normalize_b2_drill(parsed.drill),
                error_type=parsed.defect_type,
            )

        # Fallback (should not happen when b2_localize configured)
        if candidates:
            chosen = max(candidates, key=lambda item: intersection_over_target(item.bbox, target_bbox))
            return TraceSelection(selected_color=chosen.color, selected_path=chosen.path, drill="container")
        else:
            return TraceSelection(selected_color=None, selected_path=None, drill="abort")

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
        _ = prompt, target_node, error_type
        if render_artifact is None:
            raise RuntimeError("Finetuned repair requires the current render artifact.")
        reference_images = reference_images or []
        if not reference_images:
            raise RuntimeError("Finetuned repair requires a reference screenshot.")

        if self.config.contract == "line_fix":
            parsed = await asyncio.to_thread(self.run_line_fix_script, code, render_artifact.screenshot_base64, reference_images[0])
            replacements = replacements_from_line_fix(code, parsed.line_num, parsed.line_fix)
            if not replacements:
                raise RuntimeError("The finetuned line-fix output could not be mapped back to the current code.")
            return build_patch_proposal(
                replacements=replacements,
                summary=f"{self.config.role_name} used slot_1 line-fix inference.",
                root_cause=f"type={parsed.error_type}, line={parsed.line_num}, adapter={self.config.adapter_path}.",
            )

        if self.config.contract == "b3_repair":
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
                    css_block = cache_snippet

            # 裁剪预处理（B3阶段）：使用目标节点的 bbox 扩展20%裁剪两张图
            crop_box = expand_bbox(target_node.bbox, 0.2, render_artifact.viewport.width, render_artifact.viewport.height)
            bug_cropped = crop_image_base64(render_artifact.screenshot_base64, crop_box)
            fine_cropped = crop_image_base64(reference_images[0], crop_box)

            parsed = await asyncio.to_thread(
                self.run_b3_script,
                bug_cropped,
                fine_cropped,
                error_type,
                target_node.path,
                css_block,
                candidates,
            )
            replacements = replacements_from_b3_result(code, css_lines, parsed)
            if not replacements:
                return build_patch_proposal(
                    replacements=[],
                    summary=f"{self.config.role_name} produced B3 repair XML, but it could not be mapped back to the current CSS block.",
                    root_cause=f"edits={format_b3_edits(parsed.edits)}, css_lines={css_lines}.",
                )
            return build_patch_proposal(
                replacements=replacements,
                summary=f"{self.config.role_name} used slot_3 B3 repair XML inference.",
                root_cause=f"edits={format_b3_edits(parsed.edits)}.",
            )

        raise RuntimeError(f"{self.config.role_name} with contract `{self.config.contract}` cannot propose fixes.")
        
    def _build_css_snippet_from_cache(self, target_node: DOMNode, defect_type: str, render_artifact: RenderArtifact) -> str:
        """从 css_rules 缓存构造 B3 css_snippet。

        Pipeline 中 B2 为 vision_only_no_type，不输出 defect_type。不按类型过滤属性，
        将目标元素的全部 CSS 声明交给 B3，由其从 candidates 中选择 property（与 L1 评测一致）。
        """
        _ = defect_type
        path = target_node.path
        rules = render_artifact.css_rules.get(path, [])
        if not rules:
            return ""

        from backend.app.services.b3_css_utils import build_snippet_from_declarations, parse_declarations_from_block

        merged: dict[str, str] = {}
        best_selector = str(rules[-1].get("selector") or "target")
        for rule in rules:
            sel = str(rule.get("selector") or "").strip() or best_selector
            if len(sel) >= len(best_selector):
                best_selector = sel
            decls = rule.get("declarations", "")
            if isinstance(decls, list):
                decls = " ".join(decls)
            chunk = f"{sel} {{ {decls} }}" if sel else str(decls)
            for prop, val in parse_declarations_from_block(chunk).items():
                merged[prop] = val
        if not merged:
            return ""

        return build_snippet_from_declarations(best_selector, merged)
        
    async def propose_end_to_end_fix(
        self,
        prompt: str,
        code: str,
        render_artifact: RenderArtifact,
        reference_images: list[str],
    ) -> PatchProposal:
        _ = prompt
        if self.config.contract != "line_fix":
            raise RuntimeError(f"{self.config.role_name} uses contract `{self.config.contract}` and cannot serve scheme A.")
        if not reference_images:
            raise RuntimeError("Finetuned scheme A requires a reference screenshot.")

        parsed = await asyncio.to_thread(self.run_line_fix_script, code, render_artifact.screenshot_base64, reference_images[0])
        replacements = replacements_from_line_fix(code, parsed.line_num, parsed.line_fix)
        if not replacements:
            return build_patch_proposal(
                replacements=[],
                summary="Scheme A line-fix output could not be mapped back to the current code.",
                root_cause=f"type={parsed.error_type}, line={parsed.line_num}, adapter={self.config.adapter_path}.",
            )
        return build_patch_proposal(
            replacements=replacements,
            summary="Scheme A used slot_1 line-fix inference.",
            root_cause=f"type={parsed.error_type}, line={parsed.line_num}, adapter={self.config.adapter_path}.",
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
        return VerificationResult(fixed=fixed, rationale=rationale)

    def run_line_fix_script(self, code: str, bug_image_b64: str, fine_image_b64: str) -> ParsedLineFix:
        from backend.app.services.vlm_model_pool import get_vlm, infer_line_fix, use_model_pool

        if use_model_pool():
            loaded = get_vlm(
                base_model=self.config.base_model_path,
                adapter=self.config.adapter_path,
                image_max_pixels=self.config.image_max_pixels,
            )
            bug_png = _image_b64_to_png_bytes(bug_image_b64)
            fine_png = _image_b64_to_png_bytes(fine_image_b64)
            data = infer_line_fix(loaded, html_bug=code, bug_png=bug_png, fine_png=fine_png)
            return ParsedLineFix(
                error_type=str(data.get("type") or "unknown"),
                line_num=parse_int(data.get("line_num")),
                line_fix=str(data.get("line_fix") or "").rstrip(),
            )

        with tempfile.TemporaryDirectory(prefix="visualfix-slot1-") as temp_dir:
            temp = Path(temp_dir)
            html_path = temp / "buggy.html"
            bug_path = temp / "bug.png"
            fine_path = temp / "fine.png"
            html_path.write_text(code, encoding="utf-8")
            write_base64_image(bug_image_b64, bug_path)
            write_base64_image(fine_image_b64, fine_path)

            result = run_script(
                python_bin=self.config.python_bin,
                script_path=self.config.inference_script_path,
                timeout_s=self.config.timeout_s,
                args=[
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--html-bug", str(html_path),
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--parse",
                ],
            )
            return parse_line_fix_output(result.stdout)

    def run_b2_script(
        self,
        outline_b64: str,
        refer_b64: str,
        candidates: list[TraceCandidate],
        depth: int,
        parent_selector: str,
    ) -> ParsedB2Localization:
        _ = depth, parent_selector
        from backend.app.services.vlm_model_pool import get_vlm, infer_b2_localize, use_model_pool

        colour_map = {c.color: c.path for c in candidates}
        try:
            if use_model_pool():
                loaded = get_vlm(
                    base_model=self.config.base_model_path,
                    adapter=self.config.adapter_path,
                    image_max_pixels=self.config.image_max_pixels,
                )
                data = infer_b2_localize(
                    loaded,
                    outline_png=_image_b64_to_png_bytes(outline_b64),
                    refer_png=_image_b64_to_png_bytes(refer_b64),
                    colour_map=colour_map,
                )
                return parse_b2_output(json.dumps(data, ensure_ascii=False), candidates)

            with tempfile.TemporaryDirectory(prefix="visualfix-slot2-") as temp_dir:
                temp = Path(temp_dir)
                outline_path = temp / "outline.png"
                refer_path = temp / "refer.png"
                write_base64_image(outline_b64, outline_path)
                write_base64_image(refer_b64, refer_path)
                colour_map_str = json.dumps(colour_map, ensure_ascii=False)
                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-outline", str(outline_path),
                    "--image-refer", str(refer_path),
                    "--colour-map", colour_map_str,
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                return parse_b2_output(result.stdout, candidates)
        except Exception as e:
            print(f"[ERROR] B2 inference failed: {e}", flush=True)
            return ParsedB2Localization(target_colour=None, drill="abort", defect_type=None)

    def run_b3_script(
        self,
        bug_b64: str,
        fine_b64: str,
        defect_type: str,
        selector: str,
        css_block: str,
        candidates: list[str],
    ) -> ParsedB3Repair:
        _ = defect_type, selector
        from backend.app.services.vlm_model_pool import get_vlm, infer_b3_repair, use_model_pool

        try:
            if use_model_pool():
                loaded = get_vlm(
                    base_model=self.config.base_model_path,
                    adapter=self.config.adapter_path,
                    image_max_pixels=self.config.image_max_pixels,
                )
                data = infer_b3_repair(
                    loaded,
                    bug_png=_image_b64_to_png_bytes(bug_b64),
                    fine_png=_image_b64_to_png_bytes(fine_b64),
                    css_snippet=css_block,
                    candidates=candidates,
                )
                return parse_b3_output(json.dumps(data, ensure_ascii=False))

            with tempfile.TemporaryDirectory(prefix="visualfix-slot3-") as temp_dir:
                temp = Path(temp_dir)
                bug_path = temp / "bug.png"
                fine_path = temp / "fine.png"
                write_base64_image(bug_b64, bug_path)
                write_base64_image(fine_b64, fine_path)
                args = [
                    "--base-model", self.config.base_model_path,
                    "--adapter", self.config.adapter_path,
                    "--image-bug", str(bug_path),
                    "--image-fine", str(fine_path),
                    "--css-snippet", css_block,
                    "--candidates", json.dumps(candidates),
                    "--image-max-pixels", str(self.config.image_max_pixels),
                    "--json",
                ]
                result = run_script(
                    python_bin=self.config.python_bin,
                    script_path=self.config.inference_script_path,
                    timeout_s=self.config.timeout_s,
                    args=args,
                )
                return parse_b3_output(result.stdout)
        except Exception as e:
            print(f"[ERROR] B3 inference failed: {e}", flush=True)
            return ParsedB3Repair(edits=[])


def default_script_for_contract(contract: str) -> str:
    if contract == "line_fix":
        return DEFAULT_LINE_FIX_SCRIPT
    if contract == "b2_localize":
        return DEFAULT_B2_SCRIPT
    if contract == "b3_repair":
        return DEFAULT_B3_SCRIPT
    raise RuntimeError(f"Unsupported finetuned contract: {contract}")


def load_slot_metadata(adapter_path: Path) -> SlotMetadata:
    slot_info_path = adapter_path.parent / "SLOT_INFO.json"
    task = ""
    contract = "line_fix"
    infer_script = None
    image_max_pixels = None
    if slot_info_path.exists():
        data = json.loads(slot_info_path.read_text(encoding="utf-8"))
        task = str(data.get("task") or "")
        infer_script = str(data.get("infer_script") or "") or None
        image_max_pixels = parse_int(data.get("image_max_pixels")) or None
        if task == "parquet_line_fix":
            contract = "line_fix"
        elif task == "parquet_b2_localization":
            contract = "b2_localize"
        elif task == "parquet_b3_repair":
            contract = "b3_repair"
    return SlotMetadata(task=task, contract=contract, infer_script=infer_script, image_max_pixels=image_max_pixels)


def run_script(*, python_bin: str, script_path: str, timeout_s: int, args: list[str]) -> subprocess.CompletedProcess[str]:
    command = [python_bin, script_path, *args]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError(f"Python binary not found for finetuned inference: {python_bin}") from error
    if result.returncode != 0:
        raise RuntimeError(
            "Finetuned inference script failed.\n"
            f"command={' '.join(command)}\n"
            f"stdout={result.stdout.strip()}\n"
            f"stderr={result.stderr.strip()}"
        )
    return result


def compute_bbox_from_reference(render_artifact: RenderArtifact, reference_images: list[str]) -> BoundingBox:
    """始终返回一个 bbox，如果无法从差分获得则返回整个视口"""
    if not reference_images:
        return BoundingBox(x1=0, y1=0, x2=render_artifact.viewport.width, y2=render_artifact.viewport.height)
    try:
        reference_rgb = decode_image_to_rgb(reference_images[0])
        current_rgb = decode_image_to_rgb(render_artifact.screenshot_base64)
        stats = diff_bbox(current_rgb, reference_rgb, threshold=24, min_changed_pixels=250)
        if stats.bbox is not None:
            viewport = render_artifact.viewport
            bbox_area = stats.bbox.width * stats.bbox.height
            viewport_area = viewport.width * viewport.height
            if bbox_area < 0.7 * viewport_area:
                return clamp_bbox(stats.bbox, width=viewport.width, height=viewport.height, padding=6)
        # 差分没有有效 bbox，返回整个视口
        return BoundingBox(x1=0, y1=0, x2=render_artifact.viewport.width, y2=render_artifact.viewport.height)
    except Exception:
        return BoundingBox(x1=0, y1=0, x2=render_artifact.viewport.width, y2=render_artifact.viewport.height)


def parse_line_fix_output(stdout: str) -> ParsedLineFix:
    data = extract_parsed_json(stdout)
    if isinstance(data, dict):
        error_type = str(data.get("type") or "unknown").strip() or "unknown"
        line_num = parse_int(data.get("line_num"))
        line_fix = str(data.get("line_fix") or "").rstrip()
        if line_num > 0 and line_fix:
            return ParsedLineFix(error_type=error_type, line_num=line_num, line_fix=line_fix)

    text_match = re.search(r"type:\s*(.+?)\s*$", stdout, flags=re.MULTILINE)
    line_match = re.search(r"^\s*(\d+)\|([^\n]+)\s*$", stdout, flags=re.MULTILINE)
    if text_match and line_match:
        return ParsedLineFix(error_type=text_match.group(1).strip(), line_num=int(line_match.group(1)), line_fix=line_match.group(2).rstrip())
    raise RuntimeError(f"Unable to parse line-fix output: {stdout.strip()}")


def parse_b2_output(stdout: str, candidates: list[TraceCandidate]) -> ParsedB2Localization:
    if os.environ.get("VISUALFIX_DEBUG"): print(f"[DEBUG] parse_b2_output called, stdout first 400 chars: {stdout[:400]}", flush=True)
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", stdout)
        if not match:
            raise RuntimeError(f"Unable to parse B2 output: {stdout.strip()}")
        data = json.loads(match.group(0))
    colour = str(data.get("target_colour") or "").strip()
    drill = str(data.get("drill") or "abort").strip().lower()
    defect_type = str(data.get("defect_type") or "").strip().lower() or None
    matched_colour = match_candidate_colour(colour, candidates)
    return ParsedB2Localization(
        target_colour=matched_colour,
        drill=normalize_b2_drill(drill),
        defect_type=defect_type,
    )


def parse_b3_output(stdout: str) -> ParsedB3Repair:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", stdout)
        if not match:
            raise RuntimeError(f"Unable to parse B3 output: {stdout.strip()}")
        data = json.loads(match.group(0))
    property_name = str(data.get("property") or "").strip()
    old_value = str(data.get("old_value") or "").strip()
    new_value = str(data.get("new_value") or "").strip()
    if property_name and new_value:
        edits = [ParsedB3RepairEdit(property_name=property_name, old_value=old_value, new_value=new_value)]
    else:
        edits = parse_b3_edits_from_json(data)
    return ParsedB3Repair(edits=edits)


def extract_parsed_json(stdout: str) -> dict[str, Any] | None:
    marker = "--- parsed ---"
    if marker in stdout:
        tail = stdout.split(marker, 1)[1].strip()
        try:
            parsed = json.loads(tail)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    matches = re.findall(r"\{[\s\S]*?\}", stdout)
    for raw in reversed(matches):
        try:
            parsed = json.loads(raw)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_b2_drill(value: str) -> str:
    value = value.strip().lower()
    if value in {"child", "children"}:
        return "child"
    if value in {"container", "self", "stop"}:
        return "container"
    if value in {"abort", "none"}:
        return "abort"
    return "container"


def match_candidate_colour(raw_colour: str, candidates: list[TraceCandidate]) -> str | None:
    normalized = raw_colour.strip().lower()
    if not normalized or normalized == "none":
        return None
    for candidate in candidates:
        if candidate.color.lower() == normalized:
            return candidate.color
    return None


def extract_css_block(code: str, css_lines: str) -> str:
    match = re.fullmatch(r"(\d+)-(\d+)", css_lines.strip())
    if not match:
        return ""
    start_line = int(match.group(1))
    end_line = int(match.group(2))
    lines = code.splitlines()
    if start_line < 1 or end_line > len(lines):
        return ""
    return "\n".join(lines[max(0, start_line - 1): min(len(lines), end_line)])


def extract_candidate_properties(css_block: str) -> list[str]:
    from backend.app.services.b3_css_utils import extract_candidate_properties as b3_extract_props

    return b3_extract_props(css_block)


def replacements_from_b3_result(code: str, css_lines: str, repair: ParsedB3Repair) -> list[PatchReplacement]:
    range_match = re.fullmatch(r"(\d+)-(\d+)", css_lines.strip())
    if not range_match:
        return []

    start_line = int(range_match.group(1))
    end_line = int(range_match.group(2))
    lines = code.splitlines()
    working_lines = list(lines)
    line_replacements: list[PatchReplacement] = []
    pending_insertions: dict[int, list[str]] = {}

    for edit in repair.edits:
        edit_changed = False
        property_match_line: int | None = None
        property_match_indent = ""

        for line_num in range(start_line, min(end_line, len(working_lines)) + 1):
            current = working_lines[line_num - 1]
            match = re.match(r"(\s*)([a-zA-Z-]+)\s*:\s*([^;]+);?", current)
            if not match:
                continue
            indent, property_name, current_value = match.groups()
            if property_name != edit.property_name:
                continue
            property_match_line = line_num
            property_match_indent = indent
            current_value = current_value.strip()
            if edit.old_value and current_value != edit.old_value:
                continue
            new_line = f"{indent}{edit.property_name}: {edit.new_value};"
            if new_line != current:
                line_replacements.append(PatchReplacement(old=current, new=new_line, line_num=line_num))
                working_lines[line_num - 1] = new_line
            edit_changed = True
            break

        if edit_changed:
            continue

        if property_match_line is not None:
            current = working_lines[property_match_line - 1]
            indent = property_match_indent or re.match(r"(\s*)", current).group(1)
            new_line = f"{indent}{edit.property_name}: {edit.new_value};"
            if new_line != current:
                line_replacements.append(PatchReplacement(old=current, new=new_line, line_num=property_match_line))
                working_lines[property_match_line - 1] = new_line
            continue

        insert_before_line: int | None = None
        for line_num in range(start_line, min(end_line, len(working_lines)) + 1):
            if "}" in working_lines[line_num - 1]:
                insert_before_line = line_num
                break
        if insert_before_line is not None:
            indent = infer_block_indent(working_lines, start_line, insert_before_line)
            insertion_line = f"{indent}{edit.property_name}: {edit.new_value};"
            pending_insertions.setdefault(insert_before_line, [])
            if insertion_line not in pending_insertions[insert_before_line]:
                pending_insertions[insert_before_line].append(insertion_line)

    if pending_insertions:
        for line_num, insertion_lines in sorted(pending_insertions.items()):
            current = working_lines[line_num - 1]
            new_line = "\n".join([*insertion_lines, current])
            line_replacements.append(PatchReplacement(old=current, new=new_line, line_num=line_num))
            working_lines[line_num - 1] = new_line

    if not line_replacements:
        return []
    line_replacements.sort(key=lambda item: (item.line_num or 0))
    return line_replacements


def infer_block_indent(lines: list[str], start_line: int, end_line: int) -> str:
    for line_num in range(start_line, min(end_line, len(lines)) + 1):
        match = re.match(r"(\s+)\S", lines[line_num - 1])
        if match:
            return match.group(1)
    return "  "


def parse_b3_edits_from_json(data: dict[str, Any]) -> list[ParsedB3RepairEdit]:
    edits: list[ParsedB3RepairEdit] = []
    raw_edits = data.get("edits")
    if isinstance(raw_edits, list):
        for item in raw_edits:
            if not isinstance(item, dict):
                continue
            property_name = str(item.get("property") or "").strip()
            old_value = str(item.get("old_value") or "").strip()
            new_value = str(item.get("new_value") or "").strip()
            if property_name and new_value:
                edits.append(ParsedB3RepairEdit(property_name=property_name, old_value=old_value, new_value=new_value))
    if edits:
        return edits

    property_name = str(data.get("property") or "").strip()
    old_value = str(data.get("old_value") or "").strip()
    new_value = str(data.get("new_value") or "").strip()
    if property_name and new_value:
        edits.append(ParsedB3RepairEdit(property_name=property_name, old_value=old_value, new_value=new_value))
    return edits


def parse_b3_edits_from_xml(root: ET.Element) -> list[ParsedB3RepairEdit]:
    edits: list[ParsedB3RepairEdit] = []

    def build_edit(node: ET.Element) -> ParsedB3RepairEdit | None:
        property_name = (node.findtext("property") or node.attrib.get("property") or "").strip()
        old_value = (node.findtext("old_value") or node.attrib.get("old_value") or "").strip()
        new_value = (node.findtext("new_value") or node.attrib.get("new_value") or "").strip()
        if property_name and new_value:
            return ParsedB3RepairEdit(property_name=property_name, old_value=old_value, new_value=new_value)
        return None

    direct = build_edit(root)
    if direct is not None:
        edits.append(direct)

    for child in root:
        if child.tag.lower() in {"edit", "item", "change", "repair-item"}:
            edit = build_edit(child)
            if edit is not None:
                edits.append(edit)

    dedup: list[ParsedB3RepairEdit] = []
    seen: set[tuple[str, str, str]] = set()
    for edit in edits:
        key = (edit.property_name, edit.old_value, edit.new_value)
        if key in seen:
            continue
        seen.add(key)
        dedup.append(edit)
    return dedup


def format_b3_edits(edits: list[ParsedB3RepairEdit]) -> str:
    return "[" + ", ".join(f"{edit.property_name}: {edit.old_value} -> {edit.new_value}" for edit in edits) + "]"


def replacements_from_line_fix(code: str, line_num: int, line_fix: str) -> list[PatchReplacement]:
    lines = code.splitlines()
    if line_num <= 0 or line_num > len(lines):
        return []
    old_line = lines[line_num - 1]
    if old_line == line_fix:
        return []
    return [PatchReplacement(old=old_line, new=line_fix, line_num=line_num)]


def write_base64_image(data: str, destination: Path) -> None:
    image = decode_base64_image(data)
    image.save(destination)


def decode_base64_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        _, encoded = data.split(",", 1)
    else:
        encoded = data
    image_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")



def _image_b64_to_png_bytes(data: str) -> bytes:
    import io
    image = decode_base64_image(data)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

def parse_int(value: object) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def first_env(keys: list[str], default: str | None = None) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default
