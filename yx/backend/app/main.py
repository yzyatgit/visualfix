from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv

from backend.app.schemas import RenderRequest, TraceRequest, VisualDebugRequest
from backend.app.services.finetuned_adapter import FinetunedScriptAdapter
from backend.app.services.model_adapter import MockModelAdapter
from backend.app.services.pipeline import VisualFixPipeline
from backend.app.services.qwen_adapter import QwenChatModelAdapter
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer

logger = logging.getLogger("visualfix")

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

app = FastAPI(title="VisualFix Backend", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_adapter(prefix: str, *, role_name: str) -> tuple[object, str]:
    provider = _resolve_provider(prefix)

    if provider == "finetuned":
        adapter = FinetunedScriptAdapter.from_env_with_prefix(prefix, role_name=role_name)
        return adapter, adapter.config.summary

    if provider == "api":
        adapter = QwenChatModelAdapter.from_env_with_prefix(prefix)
        return adapter, f"api:{role_name}:{adapter.model}"

    return MockModelAdapter(), f"mock:{role_name}"


def _build_model_bundle() -> tuple[object, object, object, dict[str, str]]:
    end_to_end_adapter, end_to_end_summary = _build_adapter("VISUALFIX_END_TO_END_", role_name="scheme_a")
    locate_adapter, locate_summary = _build_adapter("VISUALFIX_LOCATE_", role_name="scheme_b_locate")
    repair_adapter, repair_summary = _build_adapter("VISUALFIX_REPAIR_", role_name="scheme_b_repair")

    _assert_supported_role_provider("VISUALFIX_LOCATE_", locate_adapter, "scheme B locate")
    _assert_supported_role_provider("VISUALFIX_REPAIR_", repair_adapter, "scheme B repair")

    if any(isinstance(item, MockModelAdapter) for item in [end_to_end_adapter, locate_adapter, repair_adapter]):
        logger.warning("VisualFix backend is using MockModelAdapter for at least one configured model slot.")
    else:
        logger.info("VisualFix backend initialized finetuned/API adapters for all configured model slots.")

    return end_to_end_adapter, locate_adapter, repair_adapter, {
        "scheme_a": end_to_end_summary,
        "scheme_b_locate": locate_summary,
        "scheme_b_repair": repair_summary,
    }


def _has_any_api_key(*keys: str) -> bool:
    return any(os.environ.get(key) for key in keys)


def _resolve_provider(prefix: str) -> str:
    explicit = (os.environ.get(f"{prefix}PROVIDER") or os.environ.get("VISUALFIX_PROVIDER") or "auto").strip().lower()
    if explicit in {"mock", "api", "finetuned"}:
        return explicit

    if _has_any_env(f"{prefix}ADAPTER_PATH", "VISUALFIX_ADAPTER_PATH") and _has_any_env(f"{prefix}BASE_MODEL_PATH", "VISUALFIX_BASE_MODEL_PATH"):
        return "finetuned"

    if _has_any_api_key(f"{prefix}API_KEY", "VISUALFIX_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"):
        return "api"

    return "mock"


def _has_any_env(*keys: str) -> bool:
    return any(os.environ.get(key) for key in keys)


def _assert_supported_role_provider(prefix: str, adapter: object, role_label: str) -> None:
    if not isinstance(adapter, FinetunedScriptAdapter):
        return
    script = Path(adapter.config.inference_script_path)
    allowed = {
        "scheme_b_locate": ("infer_lora_b2_localize_web.py", "infer_lora_b2_localize"),
        "scheme_b_repair": ("infer_lora_b3_repair_web.py",),
        "scheme_a": ("infer_lora_vl.py",),
    }
    role = adapter.config.role_name
    if role not in allowed:
        return
    if not any(token in script.name for token in allowed[role]):
        raise RuntimeError(
            f"{role_label} finetuned adapter requires a compatible inference script "
            f"({', '.join(allowed[role])}), got {script}."
        )


render_engine = PlaywrightRenderEngine()
end_to_end_model_adapter, locate_model_adapter, repair_model_adapter, adapter_summary = _build_model_bundle()
tracer = HierarchicalTracer(render_engine=render_engine, model_adapter=locate_model_adapter)
pipeline = VisualFixPipeline(
    render_engine=render_engine,
    end_to_end_model_adapter=end_to_end_model_adapter,
    locate_model_adapter=locate_model_adapter,
    repair_model_adapter=repair_model_adapter,
    tracer=tracer,
)


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "service": "visualfix-backend",
        "models": adapter_summary,
    }


@app.post("/api/render")
async def render_page(request: RenderRequest) -> dict:
    artifact = await render_engine.render(request.code, request.viewport)
    return artifact.model_dump()


@app.post("/api/trace")
async def trace_page(request: TraceRequest) -> dict:
    artifact = await render_engine.render(request.code, request.viewport)
    traced = await tracer.trace(request.code, request.target_bbox, request.viewport, artifact.root)
    return {
        "render": artifact.model_dump(),
        "trace": traced.model_dump(),
    }


@app.post("/api/visual-debug")
async def visual_debug(request: VisualDebugRequest) -> dict:
    result = await pipeline.run(request)
    return result.model_dump()


@app.post("/api/visual-debug/stream")
async def visual_debug_stream(request: VisualDebugRequest) -> StreamingResponse:
    async def event_stream():
        async for event in pipeline.run_stream(request):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
