from __future__ import annotations

from backend.app.schemas import BoundingBox, DOMNode, TraceCandidate, TraceResult, TraceRound, Viewport
from backend.app.services.css_locator import locate_css_lines
from backend.app.services.model_adapter import BaseModelAdapter
from backend.app.services.render_engine import PlaywrightRenderEngine

TRACE_PALETTE = [
    "red", "blue", "green", "yellow", "orange", "purple", "cyan", "magenta",
    "lime", "pink", "teal", "indigo", "coral", "gold", "violet", "crimson",
]

TRACE_HEX_MAP = {
    "red": "#FF0000",
    "blue": "#0000FF",
    "green": "#00CC00",
    "yellow": "#FFD700",
    "orange": "#FF6600",
    "purple": "#8800FF",
    "cyan": "#00CCFF",
    "magenta": "#FF00FF",
    "lime": "#00FF66",
    "pink": "#FF69B4",
    "teal": "#00CED1",
    "indigo": "#4B0082",
    "coral": "#FF4500",
    "gold": "#FFA500",
    "violet": "#EE82EE",
    "crimson": "#DC143C",
}


class HierarchicalTracer:
    def __init__(self, render_engine: PlaywrightRenderEngine, model_adapter: BaseModelAdapter) -> None:
        self.render_engine = render_engine
        self.model_adapter = model_adapter

    async def trace(
        self,
        code: str,
        target_bbox: BoundingBox,
        viewport: Viewport,
        root: DOMNode,
        *,
        prompt: str = "",
        reference_images: list[str] | None = None,
        max_depth: int = 10,
        excluded_paths: set[str] | None = None,
    ) -> TraceResult:
        reference_images = reference_images or []
        excluded_paths = set(excluded_paths or [])
        rounds: list[TraceRound] = []

        result_node = await self._search_node(
            node=root,
            depth=0,
            code=code,
            target_bbox=target_bbox,
            viewport=viewport,
            prompt=prompt,
            reference_images=reference_images,
            max_depth=max_depth,
            excluded_paths=excluded_paths,
            rounds=rounds,
        )
        if result_node is None:
            result_node = root

        return TraceResult(
            target_path=result_node.path,
            css_lines=locate_css_lines(code, result_node),
            rounds=rounds,
            search_exhausted=(result_node.path == root.path and len(rounds) == 0),
            predicted_error_type=(rounds[-1].error_type if rounds else None),
        )

    async def _search_node(
        self,
        node: DOMNode,
        depth: int,
        code: str,
        target_bbox: BoundingBox,
        viewport: Viewport,
        prompt: str,
        reference_images: list[str],
        max_depth: int,
        excluded_paths: set[str],
        rounds: list[TraceRound],
    ) -> DOMNode | None:
        if node.path in excluded_paths:
            return None
        if depth >= max_depth:
            return node

        while True:
            candidates = self._build_candidates(node.children, excluded_paths=excluded_paths)
            if not candidates:
                return node

            annotations = {cand.path: TRACE_HEX_MAP.get(cand.color, cand.color) for cand in candidates}
            annotated = await self.render_engine.render_with_annotations(code, viewport, annotations)

            selection = await self.model_adapter.identify_trace_candidate(
                prompt=prompt,
                reference_images=reference_images,
                target_bbox=target_bbox,
                candidates=candidates,
                annotated_screenshot_base64=annotated.screenshot_base64,
                current_depth=depth,
                current_parent_path=node.path,
            )

            rounds.append(
                TraceRound(
                    depth=depth,
                    parent_path=node.path,
                    annotated_screenshot_base64=annotated.screenshot_base64,
                    selected_color=selection.selected_color,
                    selected_path=selection.selected_path,
                    drill=selection.drill,
                    error_type=selection.error_type,
                    candidates=candidates,
                )
            )

            if selection.drill == "abort":
                if selection.selected_path is None:
                    return None
                selected_node = next((child for child in node.children if child.path == selection.selected_path), None)
                if selected_node:
                    excluded_paths.add(selected_node.path)
                continue

            if selection.drill == "container":
                selected_node = next((child for child in node.children if child.path == selection.selected_path), None)
                if selected_node is None:
                    return node
                return selected_node

            if selection.drill == "child":
                selected_node = next((child for child in node.children if child.path == selection.selected_path), None)
                if selected_node is None:
                    return node
                if not selected_node.children or depth + 1 >= max_depth:
                    return selected_node
                child_result = await self._search_node(
                    node=selected_node,
                    depth=depth + 1,
                    code=code,
                    target_bbox=target_bbox,
                    viewport=viewport,
                    prompt=prompt,
                    reference_images=reference_images,
                    max_depth=max_depth,
                    excluded_paths=excluded_paths,
                    rounds=rounds,
                )
                if child_result is not None:
                    return child_result
                excluded_paths.add(selected_node.path)
                continue

            return node

    def _build_candidates(self, children: list[DOMNode], *, excluded_paths: set[str] | None = None) -> list[TraceCandidate]:
        excluded_paths = excluded_paths or set()
        visible_children = [
            child for child in children
            if child.bbox.area > 0 and child.path not in excluded_paths
        ]
        visible_children = visible_children[: len(TRACE_PALETTE)]
        candidates: list[TraceCandidate] = []
        for idx, child in enumerate(visible_children):
            candidates.append(
                TraceCandidate(
                    color=TRACE_PALETTE[idx % len(TRACE_PALETTE)],
                    path=child.path,
                    tag_name=child.tag_name,
                    bbox=child.bbox,
                )
            )
        return candidates
