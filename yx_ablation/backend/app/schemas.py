from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DebugStrategy = Literal["end_to_end", "pipeline"]


class Viewport(BaseModel):
    width: int = 1280
    height: int = 720


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_compact_string(self) -> str:
        return f"[{self.x1:.2f}, {self.y1:.2f}, {self.x2:.2f}, {self.y2:.2f}]"


class DOMNode(BaseModel):
    path: str
    tag_name: str
    id_attr: str | None = None
    classes: list[str] = Field(default_factory=list)
    text_preview: str = ""
    bbox: BoundingBox
    is_container: bool = False
    children: list["DOMNode"] = Field(default_factory=list)


class RenderArtifact(BaseModel):
    screenshot_base64: str
    viewport: Viewport
    root: DOMNode
    flat_nodes: list[DOMNode]


class RenderRequest(BaseModel):
    code: str
    viewport: Viewport = Field(default_factory=Viewport)


class TraceCandidate(BaseModel):
    color: str
    path: str
    tag_name: str
    bbox: BoundingBox


class TraceSelection(BaseModel):
    selected_color: str | None = None
    selected_path: str | None = None
    drill: Literal["container", "child", "abort"] = "container"
    error_type: str | None = None


class TraceRound(BaseModel):
    depth: int
    parent_path: str
    annotated_screenshot_base64: str
    selected_color: str | None = None
    selected_path: str | None = None
    drill: Literal["container", "child", "abort"] = "container"
    error_type: str | None = None
    candidates: list[TraceCandidate]


class TraceResult(BaseModel):
    target_path: str
    css_lines: str
    rounds: list[TraceRound]
    search_exhausted: bool = False
    predicted_error_type: str | None = None


class TraceRequest(BaseModel):
    code: str
    target_bbox: BoundingBox
    viewport: Viewport = Field(default_factory=Viewport)


class DetectionResult(BaseModel):
    has_bug: bool
    bbox: BoundingBox | None = None
    error_type: str = "unknown"
    rationale: str = ""


class PatchReplacement(BaseModel):
    old: str
    new: str
    line_num: int | None = None


class PatchProposal(BaseModel):
    diff: str
    replacements: list[PatchReplacement] = Field(default_factory=list)
    summary: str
    root_cause: str


class VerificationResult(BaseModel):
    fixed: bool
    rationale: str


class PipelineStep(BaseModel):
    id: str
    name: str
    status: Literal["done", "active", "idle", "failed"]
    detail: str


class VisualIssue(BaseModel):
    title: str
    body: str


class ReportPayload(BaseModel):
    strategy: str
    scenario: str
    viewport: str
    errorType: str
    bbox: str
    domPath: str
    cssLines: str
    rootCause: str
    iterationCount: int
    validation: str
    patch: str
    summary: str


class VisualDebugRequest(BaseModel):
    prompt: str
    code: str
    screenshots: list[str] = Field(default_factory=list)
    strategy: DebugStrategy = "pipeline"
    viewport: Viewport = Field(default_factory=Viewport)
    max_iterations: int = 20


class VisualDebugResponse(BaseModel):
    issues: list[VisualIssue]
    pipeline: list[PipelineStep]
    report: ReportPayload
    artifacts: dict = Field(default_factory=dict)
