#!/usr/bin/env python3
"""L2 batch Pipeline eval: Fix Rate@K, scheme A comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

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

from backend.app.schemas import VisualDebugRequest, Viewport
from backend.app.services.finetuned_adapter import FinetunedScriptAdapter
from backend.app.services.model_adapter import MockModelAdapter
from backend.app.services.pipeline import VisualFixPipeline
from backend.app.services.qwen_adapter import QwenChatModelAdapter
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer


def _resolve_provider(prefix: str) -> str:
    explicit = (os.environ.get(f"{prefix}PROVIDER") or os.environ.get("VISUALFIX_PROVIDER") or "auto").strip().lower()
    if explicit in {"mock", "api", "finetuned"}:
        return explicit
    if os.environ.get(f"{prefix}ADAPTER_PATH") and os.environ.get(f"{prefix}BASE_MODEL_PATH"):
        return "finetuned"
    if os.environ.get(f"{prefix}API_KEY") or os.environ.get("VISUALFIX_API_KEY"):
        return "api"
    return "mock"


def _build_adapter(prefix: str, role_name: str, *, force_mock: bool = False):
    if force_mock:
        return MockModelAdapter()
    provider = _resolve_provider(prefix)
    if provider == "finetuned":
        return FinetunedScriptAdapter.from_env_with_prefix(prefix, role_name=role_name)
    if provider == "api":
        return QwenChatModelAdapter.from_env_with_prefix(prefix)
    return MockModelAdapter()


def _load_cases(path: Path, n: int) -> list[dict]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
        if len(cases) >= n:
            break
    return cases


async def _run_one(
    pipeline: VisualFixPipeline,
    render_engine: PlaywrightRenderEngine,
    case: dict,
    *,
    strategy: str,
    max_k: int,
) -> dict:
    screenshots = list(case.get("screenshots", []))
    viewport = Viewport(**case.get("viewport", {"width": 1280, "height": 720}))
    if not screenshots:
        ref_code = case.get("reference_code") or case["code"].replace("#ff0000", "#118ab2").replace("#ff0000", "#118ab2")
        ref = await render_engine.render(ref_code, viewport)
        screenshots = [ref.screenshot_base64]

    req = VisualDebugRequest(
        prompt=case.get("prompt", "页面存在视觉缺陷，请修复。"),
        code=case["code"],
        screenshots=screenshots,
        strategy=strategy,  # type: ignore[arg-type]
        viewport=viewport,
        max_iterations=max_k,
    )
    resp = await pipeline.run(req)
    val = (resp.report.validation or "").strip().lower()
    fixed = val in ("通过", "fixed=true")
    return {
        "case_id": case.get("case_id"),
        "strategy": strategy,
        "max_iterations": max_k,
        "fixed": fixed,
        "validation": resp.report.validation,
        "iteration_count": resp.report.iterationCount,
    }


async def _run_eval(cases: list[dict], k_values: list[int], compare_scheme_a: bool, *, force_mock: bool) -> dict:
    render_engine = PlaywrightRenderEngine()
    e2e = _build_adapter("VISUALFIX_END_TO_END_", "scheme_a", force_mock=force_mock)
    locate = _build_adapter("VISUALFIX_LOCATE_", "scheme_b_locate", force_mock=force_mock)
    repair = _build_adapter("VISUALFIX_REPAIR_", "scheme_b_repair", force_mock=force_mock)
    tracer = HierarchicalTracer(render_engine=render_engine, model_adapter=locate)
    pipeline = VisualFixPipeline(
        render_engine=render_engine,
        end_to_end_model_adapter=e2e,
        locate_model_adapter=locate,
        repair_model_adapter=repair,
        tracer=tracer,
    )

    curve: list[dict] = []
    records: list[dict] = []
    for k in k_values:
        ok = 0
        for case in cases:
            r = await _run_one(pipeline, render_engine, case, strategy="pipeline", max_k=k)
            r["k"] = k
            records.append(r)
            ok += int(r["fixed"])
        rate = ok / len(cases) if cases else 0.0
        curve.append({"k": k, "fix_rate": round(rate, 4), "n": len(cases), "fixed": ok})

    p_b2 = float(os.environ.get("ABLATION_P_B2", "0.45"))
    p_b3 = float(os.environ.get("ABLATION_P_B3", "0.57"))
    p_round = p_b2 * p_b3
    theory = {k: round(1 - (1 - p_round) ** k, 4) for k in k_values}

    theory_vs_actual = [
        {"k": row["k"], "actual": row["fix_rate"], "theory": theory.get(row["k"], 0.0)}
        for row in curve
    ]

    result = {
        "n_cases": len(cases),
        "k_values": k_values,
        "fix_rate_curve": curve,
        "records": records,
        "theory": {"p_b2": p_b2, "p_b3": p_b3, "p_round": round(p_round, 4), "by_k": theory},
        "theory_vs_actual": theory_vs_actual,
    }

    if compare_scheme_a:
        a_records = []
        a_ok = 0
        for case in cases:
            r = await _run_one(pipeline, render_engine, case, strategy="end_to_end", max_k=1)
            a_records.append(r)
            a_ok += int(r["fixed"])
        result["scheme_a"] = {
            "fix_rate": round(a_ok / len(cases), 4) if cases else 0.0,
            "records": a_records,
        }
        result["rq2_pipeline_vs_scheme_a"] = {
            "pipeline_k5": next((c["fix_rate"] for c in curve if c["k"] == 5), None),
            "scheme_a_k1": result["scheme_a"]["fix_rate"],
        }
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Batch Pipeline Fix Rate eval")
    p.add_argument("--cases", default="/root/yx/cases/pipeline_eval.jsonl")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--k", default="1,5,10", help="Comma-separated max_iterations values")
    p.add_argument("--out-dir", default="/root/autodl-tmp/yzy/outputs/ablation_study")
    p.add_argument("--compare-scheme-a", action="store_true")
    p.add_argument("--mock", action="store_true", help="Use MockModelAdapter (smoke test without GPU)")
    args = p.parse_args()

    cases_path = Path(args.cases)
    if not cases_path.exists():
        print(f"cases file missing: {cases_path}")
        return 1

    k_values = [int(x.strip()) for x in args.k.split(",") if x.strip()]
    cases = _load_cases(cases_path, args.n)
    if not cases:
        print("no cases loaded")
        return 1

    result = asyncio.run(_run_eval(cases, k_values, args.compare_scheme_a, force_mock=args.mock))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "fix_rate_vs_k.json").write_text(
        json.dumps({"curve": result["fix_rate_curve"], "records": result["records"]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "fix_rate_theory_vs_actual.json").write_text(
        json.dumps(
            {
                "theory": result["theory"],
                "theory_vs_actual": result["theory_vs_actual"],
                "headline_k5_actual": next((c["fix_rate"] for c in result["fix_rate_curve"] if c["k"] == 5), None),
                "headline_k5_theory": result["theory"]["by_k"].get(5),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.compare_scheme_a:
        (out_dir / "rq2_pipeline_vs_scheme_a.json").write_text(
            json.dumps(result["rq2_pipeline_vs_scheme_a"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
