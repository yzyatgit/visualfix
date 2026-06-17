#!/usr/bin/env python3
"""Pipeline 单 case 诊断：定位 B2/B3/verify 哪一环拖低 Fix Rate。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if key and key not in os.environ:
            os.environ[key] = val


_load_env_file(_ROOT / "backend" / ".env")
os.environ.setdefault("VISUALFIX_USE_MODEL_POOL", "1")
os.environ.setdefault("VISUALFIX_DIAGNOSE", "1")

from backend.app.schemas import VisualDebugRequest, Viewport
from backend.app.services.finetuned_adapter import FinetunedAdapter, format_b3_edits
from backend.app.services.image_utils import (
    assess_visual_fix,
    decode_image_to_rgb,
    diff_bbox,
    diff_renders_vs_reference,
)
from backend.app.schemas import BoundingBox
from backend.app.services.model_adapter import MockModelAdapter
from backend.app.services.pipeline import VisualFixPipeline
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer
from backend.app.services.vlm_model_pool import use_model_pool, warmup_env_slots


def _resolve_provider(prefix: str) -> str:
    explicit = (os.environ.get(f"{prefix}PROVIDER") or os.environ.get("VISUALFIX_PROVIDER") or "auto").strip().lower()
    if explicit in {"mock", "api", "finetuned"}:
        return explicit
    if os.environ.get(f"{prefix}ADAPTER_PATH") and os.environ.get(f"{prefix}BASE_MODEL_PATH"):
        return "finetuned"
    return "mock"


def _build_adapter(prefix: str, role_name: str, *, force_mock: bool = False):
    if force_mock:
        return MockModelAdapter()
    if _resolve_provider(prefix) == "finetuned":
        return FinetunedAdapter.from_env_with_prefix(prefix, role_name=role_name)
    return MockModelAdapter()


def _wrap_b2_diag(adapter: object) -> None:
    if not isinstance(adapter, FinetunedAdapter):
        return
    adapter._diag_events = []  # type: ignore[attr-defined]
    orig = adapter.run_b2_script

    def wrapped(outline_b64, refer_b64, candidates, depth, parent_selector):
        colour_map = {c.color: c.path for c in candidates}
        adapter._diag_events.append(  # type: ignore[attr-defined]
            {
                "stage": "b2_in",
                "depth": depth,
                "parent": parent_selector,
                "candidates": [{"color": c.color, "path": c.path} for c in candidates],
            }
        )
        result = orig(outline_b64, refer_b64, candidates, depth, parent_selector)
        adapter._diag_events.append(  # type: ignore[attr-defined]
            {
                "stage": "b2_out",
                "target_colour": result.target_colour,
                "drill": result.drill,
                "defect_type": result.defect_type,
            }
        )
        return result

    adapter.run_b2_script = wrapped  # type: ignore[method-assign]


def _wrap_b3_diag(adapter: object) -> None:
    if not isinstance(adapter, FinetunedAdapter):
        return
    if not hasattr(adapter, "_diag_events"):
        adapter._diag_events = []  # type: ignore[attr-defined]
    orig = adapter.run_b3_script

    def wrapped(bug_b64, fine_b64, defect_type, selector, css_block, candidates):
        adapter._diag_events.append(  # type: ignore[attr-defined]
            {
                "stage": "b3_in",
                "selector": selector,
                "defect_type": defect_type,
                "css_block_len": len(css_block or ""),
                "css_block_preview": (css_block or "")[:400],
                "candidates": list(candidates or []),
            }
        )
        result = orig(bug_b64, fine_b64, defect_type, selector, css_block, candidates)
        adapter._diag_events.append(  # type: ignore[attr-defined]
            {
                "stage": "b3_out",
                "edits": format_b3_edits(result.edits),
                "n_edits": len(result.edits),
            }
        )
        return result

    adapter.run_b3_script = wrapped  # type: ignore[method-assign]


def _load_case(path: Path, *, case_id: str | None, index: int) -> dict:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if case_id:
        for ln in lines:
            row = json.loads(ln)
            if row.get("case_id") == case_id:
                return row
        raise SystemExit(f"case_id not found: {case_id}")
    if index < 0 or index >= len(lines):
        raise SystemExit(f"index out of range: {index} (n={len(lines)})")
    return json.loads(lines[index])


def _bbox_from_iter(it: dict[str, Any]) -> BoundingBox | None:
    raw = it.get("bbox")
    if not isinstance(raw, dict):
        return None
    try:
        return BoundingBox(**raw)
    except Exception:
        return None


def _diff_report(
    bug_b64: str,
    cand_b64: str,
    ref_b64: str,
    *,
    crop_bbox: BoundingBox | None = None,
    viewport_width: int = 0,
    viewport_height: int = 0,
) -> dict[str, Any]:
    if crop_bbox is not None and viewport_width > 0 and viewport_height > 0:
        before, after = diff_renders_vs_reference(
            bug_b64,
            cand_b64,
            ref_b64,
            crop_bbox=crop_bbox,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
        )
        scope = "region"
    else:
        bug_rgb = decode_image_to_rgb(bug_b64)
        cand_rgb = decode_image_to_rgb(cand_b64)
        ref_rgb = decode_image_to_rgb(ref_b64)
        before = diff_bbox(bug_rgb, ref_rgb)
        after = diff_bbox(cand_rgb, ref_rgb)
        scope = "full_page"
    fixed, rationale = assess_visual_fix(before, after)
    return {
        "scope": scope,
        "before_diff_ratio": round(before.diff_ratio, 6),
        "after_diff_ratio": round(after.diff_ratio, 6),
        "before_ssim": round(before.ssim, 4),
        "after_ssim": round(after.ssim, 4),
        "before_coarse_diff": round(before.coarse_diff, 4),
        "after_coarse_diff": round(after.coarse_diff, 4),
        "verify_fixed": fixed,
        "verify_rationale": rationale,
        "diff_ratio_delta": round(before.diff_ratio - after.diff_ratio, 6),
    }


def _pair_diag_events(b2_events: list[dict], b3_events: list[dict], n_iter: int) -> list[dict]:
    rounds: list[dict] = []
    bi = bj = 0
    for it in range(1, n_iter + 1):
        row: dict[str, Any] = {"iteration": it}
        if bi < len(b2_events) and b2_events[bi].get("stage") == "b2_in":
            row["b2_in"] = b2_events[bi]
            bi += 1
        if bi < len(b2_events) and b2_events[bi].get("stage") == "b2_out":
            row["b2_out"] = b2_events[bi]
            bi += 1
        if bj < len(b3_events) and b3_events[bj].get("stage") == "b3_in":
            row["b3_in"] = b3_events[bj]
            bj += 1
        if bj < len(b3_events) and b3_events[bj].get("stage") == "b3_out":
            row["b3_out"] = b3_events[bj]
            bj += 1
        rounds.append(row)
    return rounds


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    if use_model_pool() and not args.mock:
        print("[diag] warming up model pool...", flush=True)
        warmup_env_slots()

    render_engine = PlaywrightRenderEngine()
    e2e = _build_adapter("VISUALFIX_END_TO_END_", "scheme_a", force_mock=args.mock)
    locate = _build_adapter("VISUALFIX_LOCATE_", "scheme_b_locate", force_mock=args.mock)
    repair = _build_adapter("VISUALFIX_REPAIR_", "scheme_b_repair", force_mock=args.mock)
    _wrap_b2_diag(locate)
    _wrap_b3_diag(repair)

    pipeline = VisualFixPipeline(
        render_engine=render_engine,
        end_to_end_model_adapter=e2e,
        locate_model_adapter=locate,
        repair_model_adapter=repair,
        tracer=HierarchicalTracer(render_engine=render_engine, model_adapter=locate),
    )

    case = _load_case(Path(args.cases), case_id=args.case_id, index=args.index)
    screenshots = list(case.get("screenshots", []))
    viewport = Viewport(**case.get("viewport", {"width": 1280, "height": 720}))
    if not screenshots:
        ref = await render_engine.render(case["code"].replace("#ff0000", "#118ab2"), viewport)
        screenshots = [ref.screenshot_base64]

    req = VisualDebugRequest(
        prompt=case.get("prompt", "页面存在视觉缺陷，请修复。"),
        code=case["code"],
        screenshots=screenshots,
        strategy="pipeline",
        viewport=viewport,
        max_iterations=args.k,
    )

    if isinstance(locate, FinetunedAdapter):
        locate._diag_events = []  # type: ignore[attr-defined]
    if isinstance(repair, FinetunedAdapter):
        repair._diag_events = []  # type: ignore[attr-defined]

    resp = await pipeline.run(req)
    artifacts = resp.artifacts or {}
    initial = artifacts.get("initial_screenshot") or ""
    ref_b64 = screenshots[0]
    iterations_raw = artifacts.get("iterations") or []

    iteration_reports: list[dict[str, Any]] = []
    for it in iterations_raw:
        cand = it.get("candidate_screenshot") or ""
        visual = (
            _diff_report(
                initial,
                cand,
                ref_b64,
                crop_bbox=_bbox_from_iter(it),
                viewport_width=viewport.width,
                viewport_height=viewport.height,
            )
            if cand and initial and ref_b64
            else {}
        )
        verification = it.get("verification") or {}
        if verification:
            visual["pipeline_verify_fixed"] = verification.get("fixed")
            visual["pipeline_verify_rationale"] = verification.get("rationale")
        iteration_reports.append(
            {
                "iteration": it.get("iteration"),
                "target_path": it.get("target_path"),
                "error_type": it.get("error_type"),
                "css_lines": it.get("css_lines"),
                "patch_preview": (it.get("patch") or "")[:300],
                "pipeline_validation": verification.get("fixed"),
                "pipeline_rationale": verification.get("rationale"),
                "pixel_diag": visual,
                "trace_rounds": [
                    {
                        "depth": r.get("depth"),
                        "parent": r.get("parent_path"),
                        "selected_color": r.get("selected_color"),
                        "selected_path": r.get("selected_path"),
                        "drill": r.get("drill"),
                    }
                    for r in (it.get("trace_rounds") or [])
                ],
            }
        )

    b2_events = getattr(locate, "_diag_events", []) if isinstance(locate, FinetunedAdapter) else []
    b3_events = getattr(repair, "_diag_events", []) if isinstance(repair, FinetunedAdapter) else []
    diag_pairs = _pair_diag_events(b2_events, b3_events, max(len(iteration_reports), 1))

    for i, row in enumerate(iteration_reports):
        if i < len(diag_pairs):
            row["adapter_diag"] = diag_pairs[i]

    report = {
        "case_id": case.get("case_id"),
        "meta": case.get("meta"),
        "k": args.k,
        "final_fixed": resp.report.validation,
        "final_dom_path": resp.report.domPath,
        "iteration_count": resp.report.iterationCount,
        "detection": {
            "error_type": resp.report.errorType,
            "bbox": resp.report.bbox,
        },
        "iterations": iteration_reports,
        "headline": _headline(iteration_reports, resp.report.validation or ""),
    }
    return report


def _headline(iterations: list[dict], validation: str) -> str:
    if (validation or "").lower() in {"fixed=true", "通过"}:
        return "Pipeline 判定修复成功。"
    if not iterations:
        return "未进入修复迭代（可能 detect 无 bug 或 trace 失败）。"
    last = iterations[-1]
    b3_in = (last.get("adapter_diag") or {}).get("b3_in") or {}
    b3_out = (last.get("adapter_diag") or {}).get("b3_out") or {}
    px = last.get("pixel_diag") or {}
    if b3_in.get("css_block_len", 0) == 0:
        return "B3 输入 css_block 为空 → 高概率 snippet/降级问题。"
    if (b3_out.get("n_edits") or 0) == 0:
        return "B3 未产出有效 edits → 修复模型或 candidates 问题。"
    if px.get("verify_fixed") is False and (px.get("diff_ratio_delta") or 0) > 0:
        return "B3 有补丁但像素 diff 改善不足 → verify 未通过（可能定位错或补丁不对）。"
    if px.get("verify_fixed") is False and (px.get("diff_ratio_delta") or 0) <= 0:
        return "补丁未改善相对参考图的 diff（或定位目标错误）。"
    return "请查看各轮 adapter_diag 与 pixel_diag。"


def _print_human(report: dict[str, Any]) -> None:
    print("=" * 60)
    print(f"case_id: {report['case_id']}  k={report['k']}  fixed={report['final_fixed']}")
    print(f"结论: {report['headline']}")
    print(f"target: {report['final_dom_path']}  iterations={report['iteration_count']}")
    print("=" * 60)
    for it in report["iterations"]:
        print(f"\n--- 第 {it['iteration']} 轮 ---")
        print(f"  target_path: {it.get('target_path')}")
        print(f"  css_lines:   {it.get('css_lines')}")
        ad = it.get("adapter_diag") or {}
        b2o = ad.get("b2_out") or {}
        b3i = ad.get("b3_in") or {}
        b3o = ad.get("b3_out") or {}
        if b2o:
            print(f"  B2 → colour={b2o.get('target_colour')} drill={b2o.get('drill')}")
        if b3i:
            print(f"  B3 in → css_len={b3i.get('css_block_len')} candidates={b3i.get('candidates')}")
            prev = (b3i.get("css_block_preview") or "").replace("\n", " ")
            if prev:
                print(f"           snippet: {prev[:200]}...")
        if b3o:
            print(f"  B3 out → {b3o.get('edits')}")
        px = it.get("pixel_diag") or {}
        if px:
            print(
                f"  pixel({px.get('scope')}) before={px.get('before_diff_ratio')} "
                f"after={px.get('after_diff_ratio')} delta={px.get('diff_ratio_delta')} "
                f"diag_verify={px.get('verify_fixed')}"
            )
        if it.get("pipeline_validation") is not None:
            print(
                f"  pipeline verify={it.get('pipeline_validation')} | "
                f"{(it.get('pipeline_rationale') or '')[:100]}"
            )
        print(f"  patch: {(it.get('patch_preview') or '')[:120]}")
        tr = it.get("trace_rounds") or []
        if tr:
            print(f"  trace rounds: {len(tr)}")
            for r in tr:
                print(f"    d={r.get('depth')} {r.get('selected_color')}→{r.get('selected_path')} drill={r.get('drill')}")


def main() -> int:
    p = argparse.ArgumentParser(description="Diagnose one Pipeline case")
    p.add_argument("--cases", default="/root/yx/cases/pipeline_eval.jsonl")
    p.add_argument("--case-id", default=None)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--out", default=None, help="JSON report path")
    args = p.parse_args()

    report = asyncio.run(_run(args))
    _print_human(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n[diag] wrote {out}")
    else:
        print("\n[diag] JSON (use --out to save):")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
