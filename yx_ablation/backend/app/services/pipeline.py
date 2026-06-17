from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from backend.app.schemas import (
    BoundingBox,
    DOMNode,
    PipelineStep,
    ReportPayload,
    TraceResult,
    VerificationResult,
    VisualDebugRequest,
    VisualDebugResponse,
    VisualIssue,
)
from backend.app.services.css_locator import locate_css_lines
from backend.app.services.model_adapter import BaseModelAdapter, css_lines_for_replacements, infer_error_type, intersection_over_target
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer

EventEmitter = Callable[[dict[str, Any]], Awaitable[None]]


def extract_css_block_from_code(code: str, css_lines: str) -> str:
    """根据行号范围提取 CSS 块，无效时返回空字符串。"""
    match = re.fullmatch(r"(\d+)-(\d+)", css_lines.strip())
    if not match:
        return ""
    start_line = int(match.group(1))
    end_line = int(match.group(2))
    lines = code.splitlines()
    if start_line < 1 or end_line > len(lines):
        return ""
    return "\n".join(lines[start_line - 1:end_line])


class VisualFixPipeline:
    def __init__(
        self,
        render_engine: PlaywrightRenderEngine,
        end_to_end_model_adapter: BaseModelAdapter,
        locate_model_adapter: BaseModelAdapter,
        repair_model_adapter: BaseModelAdapter,
        tracer: HierarchicalTracer,
    ) -> None:
        self.render_engine = render_engine
        self.end_to_end_model_adapter = end_to_end_model_adapter
        self.locate_model_adapter = locate_model_adapter
        self.repair_model_adapter = repair_model_adapter
        self.tracer = tracer

    async def run(self, request: VisualDebugRequest) -> VisualDebugResponse:
        return await self._run_internal(request, emit=noop_emit)

    async def run_stream(self, request: VisualDebugRequest) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def emit(event: dict[str, Any]) -> None:
            await queue.put(event)

        async def runner() -> None:
            try:
                result = await self._run_internal(request, emit=emit)
                await queue.put({"type": "result", "payload": result.model_dump()})
            except Exception as error:
                await queue.put({"type": "error", "payload": {"message": str(error)}})
            finally:
                await queue.put(None)

        task = asyncio.create_task(runner())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            await task

    async def _run_internal(self, request: VisualDebugRequest, emit: EventEmitter) -> VisualDebugResponse:
        if request.strategy == "end_to_end":
            return await self._run_end_to_end(request, emit)
        return await self._run_pipeline(request, emit)

    async def _run_end_to_end(self, request: VisualDebugRequest, emit: EventEmitter) -> VisualDebugResponse:
        steps = build_steps()
        artifacts: dict[str, Any] = {
            "strategy": "end_to_end",
            "reference_screenshot": request.screenshots[0] if request.screenshots else None,
            "iterations": [],
        }

        await emit(
            {
                "type": "session",
                "payload": {
                    "message": "VisualFix 已切换到方案 A：端到端修复。系统会直接从截图与代码生成最小化补丁。",
                },
            }
        )

        current_code = request.code
        current_render = await self.render_engine.render(current_code, request.viewport)
        artifacts["initial_screenshot"] = current_render.screenshot_base64
        complete_step(steps, "render", "已完成服务端渲染、截图采集与 DOM bbox 提取。")
        await emit_step(emit, steps, "render", iteration=1, max_iterations=1)

        complete_step(steps, "locate", "方案 A 不显式执行分层定位，定位与修复已合并为单步 VLM 推理。")
        await emit_step(emit, steps, "locate", iteration=1, max_iterations=1)

        activate_step(steps, "fix", "方案 A：直接根据错误截图、参考截图与代码生成最小化补丁。")
        detection = await self.end_to_end_model_adapter.detect_issue(request.prompt, current_code, current_render, request.screenshots)
        patch = await self.end_to_end_model_adapter.propose_end_to_end_fix(
            prompt=request.prompt,
            code=current_code,
            render_artifact=current_render,
            reference_images=request.screenshots,
        )
        candidate_code = apply_replacements(current_code, patch.replacements)
        if candidate_code == current_code:
            fail_step(steps, "fix", "端到端模式未生成有效补丁，未命中原始代码。")
            fail_step(steps, "verify", "由于没有有效补丁，无法执行视觉验证。")
            await emit_step(emit, steps, "fix", iteration=1, max_iterations=1)
            await emit_step(emit, steps, "verify", iteration=1, max_iterations=1)
            return build_response(
                request=request,
                strategy_label="方案 A：端到端修复",
                steps=steps,
                artifacts=artifacts,
                detection=detection,
                trace_result=None,
                patch=patch,
                verification=None,
                fixed=False,
                dom_path="端到端模式未显式输出 DOM 路径",
                css_lines=css_lines_for_replacements(current_code, patch.replacements),
            )

        candidate_render = await self.render_engine.render(candidate_code, request.viewport)
        complete_step(steps, "fix", "端到端模式已直接生成并应用最小化 CSS diff。")
        await emit_step(emit, steps, "fix", iteration=1, max_iterations=1, extra={"patch_diff": patch.diff})

        activate_step(steps, "verify", "正在对端到端修复前后截图执行视觉验证。")
        verification = await self.end_to_end_model_adapter.verify_fix(
            prompt=request.prompt,
            before_render=current_render,
            after_render=candidate_render,
            error_type=detection.error_type,
            reference_images=request.screenshots,
        )
        artifacts["iterations"].append(
            {
                "iteration": 1,
                "error_type": detection.error_type,
                "patch": patch.diff,
                "candidate_screenshot": candidate_render.screenshot_base64,
                "verification": verification.model_dump(),
            }
        )

        fixed = verification.fixed
        if fixed:
            complete_step(steps, "verify", "视觉验证通过，端到端补丁已生效。")
            artifacts["repaired_code"] = candidate_code
            artifacts["repaired_screenshot"] = candidate_render.screenshot_base64
        else:
            fail_step(steps, "verify", "视觉验证未通过，端到端模式当前未成功修复。")
        await emit_step(emit, steps, "verify", iteration=1, max_iterations=1)

        return build_response(
            request=request,
            strategy_label="方案 A：端到端修复",
            steps=steps,
            artifacts=artifacts,
            detection=detection,
            trace_result=None,
            patch=patch,
            verification=verification,
            fixed=fixed,
            dom_path="端到端模式未显式输出 DOM 路径",
            css_lines=css_lines_for_replacements(current_code, patch.replacements),
        )

    async def _run_pipeline(self, request: VisualDebugRequest, emit: EventEmitter) -> VisualDebugResponse:
        steps = build_steps()
        artifacts: dict[str, Any] = {
            "strategy": "pipeline",
            "reference_screenshot": request.screenshots[0] if request.screenshots else None,
            "iterations": [],
        }

        await emit(
            {
                "type": "session",
                "payload": {
                    "message": "VisualFix 已切换到方案 B：Pipeline。系统会先分层定位，再执行最小化修复与闭环验证。",
                },
            }
        )

        current_code = request.code
        current_render = await self.render_engine.render(current_code, request.viewport)
        artifacts["initial_screenshot"] = current_render.screenshot_base64
        complete_step(steps, "render", "已完成服务端渲染、截图采集与 DOM bbox 提取。")
        await emit_step(emit, steps, "render", iteration=1, max_iterations=request.max_iterations)

        final_detection = None
        final_trace: TraceResult | None = None
        final_patch = None
        final_verification: VerificationResult | None = None
        fixed = False
        excluded_trace_paths: set[str] = set()

        for iteration in range(1, max(1, request.max_iterations) + 1):
            activate_step(steps, "locate", f"第 {iteration}/{request.max_iterations} 轮：执行视觉检测与颜色编码分层定位。")
            detection = await self.locate_model_adapter.detect_issue(request.prompt, current_code, current_render, request.screenshots)
            final_detection = detection

            if not detection.has_bug :
                fixed = True
                complete_step(steps, "locate", "未检测到视觉异常区域，停止后续修复。")
                complete_step(steps, "fix", "无需修复。")
                complete_step(steps, "verify", "无需验证。")
                await emit_step(emit, steps, "locate", iteration=iteration, max_iterations=request.max_iterations)
                await emit_step(emit, steps, "fix", iteration=iteration, max_iterations=request.max_iterations)
                await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)
                break

            trace_result = await self.tracer.trace(
                current_code,
                detection.bbox,
                request.viewport,
                current_render.root,
                prompt=request.prompt,
                reference_images=request.screenshots,
                excluded_paths=excluded_trace_paths,
            )
            final_trace = trace_result
            if trace_result.predicted_error_type:
                detection.error_type = trace_result.predicted_error_type
            if trace_result.search_exhausted:
                fallback_node = choose_fallback_target_node(
                    current_render.flat_nodes,
                    detection.bbox,
                    excluded_paths=excluded_trace_paths,
                )
                if fallback_node is None:
                    fail_step(steps, "locate", "当前层级候选已搜索完，未找到新的有效修复目标。")
                    fail_step(steps, "fix", "定位搜索已耗尽，本轮不再生成补丁。")
                    fail_step(steps, "verify", "由于未找到新的修复目标，停止后续验证。")
                    await emit_step(emit, steps, "locate", iteration=iteration, max_iterations=request.max_iterations)
                    await emit_step(emit, steps, "fix", iteration=iteration, max_iterations=request.max_iterations)
                    await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)
                    break
                trace_result.target_path = fallback_node.path
                trace_result.css_lines = locate_css_lines(current_code, fallback_node)
                trace_result.search_exhausted = False
                target_node = fallback_node
            else:
                target_node = next(node for node in current_render.flat_nodes if node.path == trace_result.target_path)
            bbox_str = detection.bbox.as_compact_string() if detection.bbox else "None"
            complete_step(
                steps,
                "locate",
                f"已定位到 {trace_result.target_path}，问题类型为 {detection.error_type}，bbox={bbox_str}。",
            )
            # 提取 CSS 块内容并传递给前端
            css_block = extract_css_block_from_code(current_code, trace_result.css_lines)
            await emit_step(
                emit,
                steps,
                "locate",
                iteration=iteration,
                max_iterations=request.max_iterations,
                extra={"css_block": css_block},
            )

            activate_step(steps, "fix", f"第 {iteration}/{request.max_iterations} 轮：生成最小化 CSS diff。")
            try:
                patch = await self.repair_model_adapter.propose_fix(
                    prompt=request.prompt,
                    code=current_code,
                    target_node=target_node,
                    error_type=detection.error_type,
                    css_lines=trace_result.css_lines,
                    render_artifact=current_render,
                    reference_images=request.screenshots,
                )
            except Exception as error:
                excluded_trace_paths.add(trace_result.target_path)
                fail_step(steps, "fix", f"修复模型未生成可用补丁：{error}")
                fail_step(steps, "verify", "由于修复阶段失败，已回退并继续搜索其它候选。")
                await emit_step(emit, steps, "fix", iteration=iteration, max_iterations=request.max_iterations)
                await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)
                continue
            final_patch = patch
            candidate_code = apply_replacements(current_code, patch.replacements)
            if candidate_code == current_code:
                excluded_trace_paths.add(trace_result.target_path)
                fail_step(steps, "fix", "补丁未命中原始代码，未能生成有效改动。")
                fail_step(steps, "verify", "由于没有有效补丁，已回退并继续搜索其它候选。")
                await emit_step(emit, steps, "fix", iteration=iteration, max_iterations=request.max_iterations)
                await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)
                continue

            candidate_render = await self.render_engine.render(candidate_code, request.viewport)
            complete_step(steps, "fix", "已生成最小化 diff，并应用到候选修复版本。")
            await emit_step(
                emit, steps, "fix",
                iteration=iteration,
                max_iterations=request.max_iterations,
                extra={"patch_diff": patch.diff}
            )

            activate_step(steps, "verify", f"第 {iteration}/{request.max_iterations} 轮：对修复前后与参考截图执行闭环验证。")
            from backend.app.services.image_utils import union_bbox

            verify_bbox = union_bbox(detection.bbox, target_node.bbox)
            verification = await self.repair_model_adapter.verify_fix(
                prompt=request.prompt,
                before_render=current_render,
                after_render=candidate_render,
                error_type=detection.error_type,
                reference_images=request.screenshots,
                target_bbox=verify_bbox,
            )
            final_verification = verification
            artifacts["iterations"].append(
                {
                    "iteration": iteration,
                    "bbox": detection.bbox.model_dump() if detection.bbox else None,
                    "error_type": detection.error_type,
                    "target_path": trace_result.target_path,
                    "css_lines": trace_result.css_lines,
                    "patch": patch.diff,
                    "candidate_screenshot": candidate_render.screenshot_base64,
                    "verification": verification.model_dump(),
                    "trace_rounds": [round_.model_dump() for round_ in trace_result.rounds],
                }
            )

            if verification.fixed:
                fixed = True
                complete_step(steps, "verify", "视觉验证通过，补丁已生效。")
                artifacts["repaired_code"] = candidate_code
                artifacts["repaired_screenshot"] = candidate_render.screenshot_base64
                await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)
                break

            fail_step(steps, "verify", "视觉验证未通过，已回滚当前补丁并进入下一轮。")
            excluded_trace_paths.add(trace_result.target_path)
            await emit_step(emit, steps, "verify", iteration=iteration, max_iterations=request.max_iterations)

        if final_detection is None:
            final_detection = await self.locate_model_adapter.detect_issue(request.prompt, current_code, current_render, request.screenshots)

        return build_response(
            request=request,
            strategy_label="方案 B：Pipeline",
            steps=steps,
            artifacts=artifacts,
            detection=final_detection,
            trace_result=final_trace,
            patch=final_patch,
            verification=final_verification,
            fixed=fixed,
            dom_path=final_trace.target_path if final_trace else "未定位",
            css_lines=final_trace.css_lines if final_trace else "未定位",
        )


async def emit_step(
    emit: EventEmitter,
    steps: list[PipelineStep],
    step_id: str,
    *,
    iteration: int,
    max_iterations: int,
    extra: dict[str, Any] | None = None,
) -> None:
    step = next(item for item in steps if item.id == step_id)
    order = ["render", "locate", "fix", "verify"]
    payload = {
        "id": step.id,
        "name": step.name,
        "status": step.status,
        "detail": step.detail,
        "module_index": order.index(step.id) + 1,
        "module_total": len(order),
        "iteration": iteration,
        "max_iterations": max_iterations,
    }
    if extra:
        payload.update(extra)
    await emit({"type": "step", "payload": payload})


async def noop_emit(event: dict[str, Any]) -> None:
    _ = event


def build_steps() -> list[PipelineStep]:
    return [
        PipelineStep(id="render", name="模块 1：渲染引擎", status="active", detail="Fixed viewport render + DOM bbox extraction."),
        PipelineStep(id="locate", name="模块 2：分层定位", status="idle", detail="Waiting for locate stage."),
        PipelineStep(id="fix", name="模块 3：最小化修复", status="idle", detail="Waiting for patch generation."),
        PipelineStep(id="verify", name="模块 4：视觉验证", status="idle", detail="Waiting for visual verification."),
    ]


def build_response(
    *,
    request: VisualDebugRequest,
    strategy_label: str,
    steps: list[PipelineStep],
    artifacts: dict[str, Any],
    detection,
    trace_result: TraceResult | None,
    patch,
    verification: VerificationResult | None,
    fixed: bool,
    dom_path: str,
    css_lines: str,
) -> VisualDebugResponse:
    error_type = detection.error_type if detection else infer_error_type(request.prompt)
    bbox = detection.bbox.as_compact_string() if detection and detection.bbox else "[]"
    root_cause = patch.root_cause if patch else "No patch was produced."
    summary = verification.rationale if verification else "Verification was not executed."
    patch_diff = patch.diff if patch else ""

    issues: list[VisualIssue] = []
    if fixed:
        issues.append(VisualIssue(title="Repair completed", body=f"{strategy_label} finished with fixed=true."))
    else:
        issues.append(VisualIssue(title="Repair incomplete", body=f"{strategy_label} did not fully fix the defect in the current run."))
    if detection and detection.bbox is not None:
        issues.append(VisualIssue(title="Error type", body=f"{error_type}, bbox={bbox}."))
        issues.append(VisualIssue(title="Detector rationale", body=detection.rationale))

    report = ReportPayload(
        strategy=strategy_label,
        scenario=scenario_for_request(request),
        viewport=f"{request.viewport.width} × {request.viewport.height}",
        errorType=error_type,
        bbox=bbox,
        domPath=dom_path,
        cssLines=css_lines,
        rootCause=root_cause,
        iterationCount=len(artifacts.get("iterations", [])),
        validation="fixed=true" if fixed else "fixed=false",
        patch=patch_diff,
        summary=summary,
    )

    return VisualDebugResponse(
        issues=issues,
        pipeline=steps,
        report=report,
        artifacts=artifacts,
    )


def apply_replacements(code: str, replacements) -> str:
    updated = code
    for replacement in replacements:
        line_num = getattr(replacement, "line_num", None)
        if line_num is not None:
            lines = updated.splitlines()
            if 1 <= line_num <= len(lines) and lines[line_num - 1] == replacement.old:
                lines[line_num - 1] = replacement.new
                updated = "\n".join(lines)
                continue
        if replacement.old in updated:
            updated = updated.replace(replacement.old, replacement.new, 1)
    return updated


def scenario_for_request(request: VisualDebugRequest) -> str:
    return "Reference screenshot driven" if request.screenshots else "Prompt only"


def choose_fallback_target_node(
    nodes: list[DOMNode],
    target_bbox: BoundingBox | None,
    *,
    excluded_paths: set[str],
) -> DOMNode | None:
    excluded_paths = excluded_paths or set()
    candidates = [
        node for node in nodes
        if node.path not in excluded_paths and node.tag_name not in {"body", "main", "html"} and node.bbox.area > 0
    ]
    if not candidates:
        return None

    if target_bbox is None:
        # 没有 bbox 信息时，选择面积最大的节点
        return max(candidates, key=lambda n: n.bbox.area)

    def score(node: DOMNode) -> tuple[float, int, int, float]:
        overlap = intersection_over_target(node.bbox, target_bbox)
        is_layout_container = int(
            node.tag_name in {"div", "section", "ul", "li", "nav", "header", "footer"} and (
                len(node.children) > 0 or bool(node.classes) or node.id_attr is not None
            )
        )
        has_semantic_hook = int(bool(node.classes) or node.id_attr is not None)
        return overlap, is_layout_container, has_semantic_hook, -node.bbox.area

    best = max(candidates, key=score)
    if score(best)[0] <= 0:
        return None
    return best


def complete_step(steps: list[PipelineStep], step_id: str, detail: str) -> None:
    step = next(item for item in steps if item.id == step_id)
    step.status = "done"
    step.detail = detail


def activate_step(steps: list[PipelineStep], step_id: str, detail: str) -> None:
    step = next(item for item in steps if item.id == step_id)
    step.status = "active"
    step.detail = detail


def fail_step(steps: list[PipelineStep], step_id: str, detail: str) -> None:
    step = next(item for item in steps if item.id == step_id)
    step.status = "failed"
    step.detail = detail
