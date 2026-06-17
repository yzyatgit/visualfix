#!/usr/bin/env python3
"""L2 batch Pipeline eval: Fix Rate@K, scheme A comparison, checkpoint resume."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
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
from backend.app.services.finetuned_adapter import FinetunedAdapter
from backend.app.services.model_adapter import MockModelAdapter
from backend.app.services.pipeline import VisualFixPipeline
from backend.app.services.qwen_adapter import QwenChatModelAdapter
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer

CHECKPOINT_VERSION = 1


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
        return FinetunedAdapter.from_env_with_prefix(prefix, role_name=role_name)
    if provider == "api":
        return QwenChatModelAdapter.from_env_with_prefix(prefix)
    return MockModelAdapter()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


def _summarize_timing(seconds: list[float]) -> dict:
    if not seconds:
        return {"n": 0, "total_sec": 0.0, "mean_sec": 0.0, "median_sec": 0.0, "p90_sec": 0.0}
    return {
        "n": len(seconds),
        "total_sec": round(sum(seconds), 2),
        "mean_sec": round(statistics.mean(seconds), 2),
        "median_sec": round(statistics.median(seconds), 2),
        "p90_sec": round(_percentile(seconds, 0.9), 2),
        "min_sec": round(min(seconds), 2),
        "max_sec": round(max(seconds), 2),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_key(case_id: str, strategy: str, k: int) -> str:
    return f"{case_id}|{strategy}|{k}"


def _config_fingerprint(
    *,
    cases_path: Path,
    n_cases: int,
    k_values: list[int],
    block_size: int,
    interleave_k: bool,
    compare_scheme_a: bool,
) -> dict:
    return {
        "cases": str(cases_path.resolve()),
        "n_cases": n_cases,
        "k_values": k_values,
        "block_size": block_size,
        "interleave_k": interleave_k,
        "compare_scheme_a": compare_scheme_a,
    }


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _upsert_record(records: list[dict], row: dict) -> None:
    key = _run_key(
        str(row.get("case_id")),
        str(row.get("strategy") or "pipeline"),
        int(row.get("k") or row.get("max_iterations") or 0),
    )
    records[:] = [
        r
        for r in records
        if _run_key(
            str(r.get("case_id")),
            str(r.get("strategy") or "pipeline"),
            int(r.get("k") or r.get("max_iterations") or 0),
        )
        != key
    ]
    records.append(row)


def _save_records_jsonl(path: Path, records: list[dict]) -> None:
    _rewrite_records_jsonl(path, records)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_run_queue(
    cases: list[dict],
    k_values: list[int],
    *,
    block_size: int,
    interleave_k: bool,
    compare_scheme_a: bool,
) -> list[tuple[dict, int, str, int | None]]:
    """Return (case, k, strategy, block_index). block_index is None outside block mode."""
    runs: list[tuple[dict, int, str, int | None]] = []
    if block_size > 0 and interleave_k:
        n_blocks = (len(cases) + block_size - 1) // block_size
        for block_idx in range(n_blocks):
            block = cases[block_idx * block_size : (block_idx + 1) * block_size]
            for k in k_values:
                for case in block:
                    runs.append((case, k, "pipeline", block_idx))
        if compare_scheme_a:
            for case in cases:
                runs.append((case, 1, "end_to_end", None))
    else:
        for k in k_values:
            for case in cases:
                runs.append((case, k, "pipeline", None))
        if compare_scheme_a:
            for case in cases:
                runs.append((case, 1, "end_to_end", None))
    return runs


def _curve_from_records(records: list[dict], k_values: list[int], n_cases: int) -> list[dict]:
    curve: list[dict] = []
    for k in k_values:
        rows = [r for r in records if r.get("strategy") == "pipeline" and r.get("k") == k]
        fixed = sum(1 for r in rows if r.get("fixed"))
        denom = n_cases if rows else 0
        curve.append(
            {
                "k": k,
                "fix_rate": round(fixed / denom, 4) if denom else 0.0,
                "n": denom,
                "fixed": fixed,
                "complete": denom == n_cases,
            }
        )
    return curve


def _build_timing_summary(
    *,
    records: list[dict],
    k_values: list[int],
    warmup_sec: float,
    wall_sec: float,
    compare_scheme_a: bool,
    scheme_a_records: list[dict] | None,
) -> dict:
    by_k: dict[str, dict] = {}
    for k in k_values:
        rows = [r for r in records if r.get("k") == k and r.get("strategy") == "pipeline"]
        secs = [float(r["elapsed_sec"]) for r in rows if "elapsed_sec" in r]
        by_k[str(k)] = {
            **_summarize_timing(secs),
            "cases_per_hour": round(len(secs) / (sum(secs) / 3600), 2) if secs and sum(secs) > 0 else 0.0,
            "sec_per_iteration": round(
                sum(secs) / max(1, sum(int(r.get("iteration_count") or 0) for r in rows)),
                2,
            )
            if secs
            else 0.0,
        }

    all_secs = [float(r["elapsed_sec"]) for r in records if "elapsed_sec" in r]
    summary = {
        "warmup_sec": round(warmup_sec, 2),
        "eval_wall_sec": round(wall_sec, 2),
        "overall": {
            **_summarize_timing(all_secs),
            "cases_per_hour": round(len(all_secs) / (sum(all_secs) / 3600), 2) if all_secs and sum(all_secs) > 0 else 0.0,
        },
        "by_k": by_k,
        "notes": [
            "elapsed_sec = single pipeline.run() wall time per case",
            "warmup_sec = VLM model pool load before first case",
            "cases_per_hour = throughput after warmup (higher is better)",
        ],
    }
    if compare_scheme_a and scheme_a_records:
        a_secs = [float(r["elapsed_sec"]) for r in scheme_a_records if "elapsed_sec" in r]
        summary["scheme_a"] = _summarize_timing(a_secs)
    return summary


def _persist_artifacts(
    out_dir: Path,
    *,
    records: list[dict],
    k_values: list[int],
    n_cases: int,
    compare_scheme_a: bool,
    completed_keys: set[str],
    total_runs: int,
    config: dict,
    warmup_sec: float,
    last_meta: dict,
    final: bool = False,
) -> None:
    curve = _curve_from_records(records, k_values, n_cases)
    scheme_a_records = [r for r in records if r.get("strategy") == "end_to_end"]
    wall_sec = float(last_meta.get("wall_sec") or 0.0)
    timing = _build_timing_summary(
        records=[r for r in records if r.get("strategy") == "pipeline"],
        k_values=k_values,
        warmup_sec=warmup_sec,
        wall_sec=wall_sec,
        compare_scheme_a=compare_scheme_a,
        scheme_a_records=scheme_a_records or None,
    )

    progress = {
        "done": len(completed_keys),
        "total_runs": total_runs,
        "resume_keys": len(completed_keys),
        "updated_at": _utc_now(),
        "config": config,
        **last_meta,
        "warmup_sec": round(warmup_sec, 2),
        "partial_fix_rate_curve": curve,
        "timing_by_k": timing.get("by_k", {}),
        "artifact_files": {
            "checkpoint": "checkpoint.json",
            "records": "records.jsonl",
            "progress": "progress.json",
            "partial_results": "partial_results.json",
        },
    }
    _atomic_write_json(out_dir / "progress.json", progress)

    partial = {
        "status": "complete" if final and len(completed_keys) >= total_runs else "in_progress",
        "updated_at": _utc_now(),
        "n_cases": n_cases,
        "k_values": k_values,
        "done_runs": len(completed_keys),
        "total_runs": total_runs,
        "fix_rate_curve": curve,
        "records_count": len(records),
        "timing": timing,
    }
    if compare_scheme_a and scheme_a_records:
        partial["scheme_a"] = {
            "fix_rate": round(sum(1 for r in scheme_a_records if r.get("fixed")) / n_cases, 4)
            if n_cases
            else 0.0,
            "n": len(scheme_a_records),
            "complete": len(scheme_a_records) == n_cases,
        }
    _atomic_write_json(out_dir / "partial_results.json", partial)

    if final:
        (out_dir / "fix_rate_vs_k.json").write_text(
            json.dumps({"curve": curve, "records": records, "timing": timing}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "timing_summary.json").write_text(
            json.dumps(timing, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _load_cases(path: Path, n: int) -> list[dict]:
    cases = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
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


def _warmup_model_pool(*, force_mock: bool) -> None:
    if force_mock:
        return
    from backend.app.services.vlm_model_pool import use_model_pool, warmup_env_slots

    if not use_model_pool():
        print("[batch] model pool disabled (VISUALFIX_USE_MODEL_POOL=0)", flush=True)
        return
    print("[batch] warming up VLM model pool (slot_1/2/3)...", flush=True)
    loaded = warmup_env_slots()
    print(f"[batch] model pool ready: {len(loaded)} adapter(s)", flush=True)


def _prune_error_records(records: list[dict], completed_keys: set[str]) -> tuple[list[dict], set[str], int]:
    """Resume 时剔除 error 记录，使失败 run 可重试。"""
    good: list[dict] = []
    good_keys: set[str] = set()
    dropped = 0
    for row in records:
        if row.get("error"):
            dropped += 1
            continue
        good.append(row)
        good_keys.add(
            _run_key(
                str(row.get("case_id")),
                str(row.get("strategy") or "pipeline"),
                int(row.get("k") or row.get("max_iterations") or 0),
            )
        )
    return good, good_keys, dropped


def _rewrite_records_jsonl(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _init_resume_state(
    out_dir: Path,
    *,
    config: dict,
    resume: bool,
    fresh: bool,
) -> tuple[list[dict], set[str], float, bool]:
    checkpoint_path = out_dir / "checkpoint.json"
    records_path = out_dir / "records.jsonl"

    if fresh and checkpoint_path.exists():
        print("[batch] --fresh: ignoring existing checkpoint/records", flush=True)
        return [], set(), 0.0, False

    checkpoint = _load_checkpoint(checkpoint_path)
    if not resume or checkpoint is None:
        return [], set(), 0.0, False

    records = _load_jsonl(records_path)

    saved_cfg = checkpoint.get("config") or {}
    if saved_cfg != config:
        print("[batch] checkpoint config mismatch; refusing to resume", flush=True)
        print(json.dumps({"expected": config, "checkpoint": saved_cfg}, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2)

    completed = set(checkpoint.get("completed_keys") or [])
    records, completed, dropped = _prune_error_records(records, completed)
    if dropped:
        print(f"[batch] resume: pruned {dropped} error records; {len(completed)} successful runs kept", flush=True)
        _rewrite_records_jsonl(records_path, records)
        checkpoint["completed_keys"] = sorted(completed)
        checkpoint["done_runs"] = len(completed)
        _atomic_write_json(checkpoint_path, checkpoint)

    warmup_sec = float(checkpoint.get("warmup_sec") or 0.0)
    resumed = len(completed) > 0 or dropped > 0
    if resumed:
        print(
            f"[batch] resume from checkpoint: {len(completed)} runs done, "
            f"{len(records)} records loaded",
            flush=True,
        )
    return records, completed, warmup_sec, resumed


async def _run_eval(
    cases: list[dict],
    k_values: list[int],
    compare_scheme_a: bool,
    *,
    force_mock: bool,
    out_dir: Path | None = None,
    block_size: int = 0,
    interleave_k: bool = False,
    resume: bool = False,
    fresh: bool = False,
    config: dict | None = None,
) -> dict:
    if out_dir is None:
        raise ValueError("out_dir is required for checkpoint persistence")

    config = config or {}
    records, completed_keys, resumed_warmup, did_resume = _init_resume_state(
        out_dir,
        config=config,
        resume=resume,
        fresh=fresh,
    )

    run_queue = _build_run_queue(
        cases,
        k_values,
        block_size=block_size,
        interleave_k=interleave_k,
        compare_scheme_a=compare_scheme_a,
    )
    total_runs = len(run_queue)
    pending = []
    for case, k, strategy, block_idx in run_queue:
        case_id = str(case.get("case_id"))
        key = _run_key(case_id, strategy, k)
        if key not in completed_keys:
            pending.append((case, k, strategy, block_idx, key))

    t_job = time.perf_counter()
    warmup_sec = resumed_warmup
    if not did_resume:
        t_warmup = time.perf_counter()
        _warmup_model_pool(force_mock=force_mock)
        warmup_sec = time.perf_counter() - t_warmup

    render_engine = PlaywrightRenderEngine(reuse_browser=not force_mock)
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

    mode = "block-interleave" if block_size > 0 and interleave_k else "k-major"
    print(
        f"[batch] start n_cases={len(cases)} k_values={k_values} total_runs={total_runs} "
        f"pending={len(pending)} mode={mode} block_size={block_size or 'off'} "
        f"resume={did_resume} warmup_sec={warmup_sec:.1f} "
        f"browser_reuse={not force_mock}",
        flush=True,
    )

    records_path = out_dir / "records.jsonl"
    checkpoint_path = out_dir / "checkpoint.json"
    done = len(completed_keys)

    await render_engine.start()
    try:
        for case, k, strategy, block_idx, key in pending:
            done += 1
            case_id = case.get("case_id")
            t_case = time.perf_counter()
            try:
                r = await _run_one(pipeline, render_engine, case, strategy=strategy, max_k=k)
            except Exception as exc:
                r = {
                    "case_id": case_id,
                    "strategy": strategy,
                    "max_iterations": k,
                    "fixed": False,
                    "validation": "error",
                    "iteration_count": 0,
                    "error": str(exc)[:500],
                }
                print(f"[batch] ERROR {case_id} k={k} strategy={strategy}: {exc}", flush=True)
            elapsed = time.perf_counter() - t_case
            r["elapsed_sec"] = round(elapsed, 2)
            r["k"] = k
            if block_idx is not None:
                r["block_index"] = block_idx
                r["block_size"] = block_size
            if not r.get("error"):
                _upsert_record(records, r)
                completed_keys.add(key)
                _save_records_jsonl(records_path, records)
            else:
                print(f"[batch] skip checkpoint for error run {case_id} k={k}", flush=True)
            checkpoint_payload = {
                "version": CHECKPOINT_VERSION,
                "updated_at": _utc_now(),
                "config": config,
                "completed_keys": sorted(completed_keys),
                "done_runs": len(completed_keys),
                "total_runs": total_runs,
                "warmup_sec": round(warmup_sec, 2),
                "started_at": (_load_checkpoint(checkpoint_path) or {}).get("started_at") or _utc_now(),
            }
            _atomic_write_json(checkpoint_path, checkpoint_payload)

            err = r.get("error")
            extra = f" err={err[:80]}" if err else ""
            block_note = ""
            if block_idx is not None:
                lo = block_idx * block_size
                hi = min(len(cases) - 1, lo + block_size - 1)
                block_note = f" block={block_idx} cases={lo}-{hi}"
            print(
                f"[batch] [{done}/{total_runs}] {case_id} strategy={strategy} k={k}{block_note} "
                f"fixed={r['fixed']} iters={r.get('iteration_count', 0)} "
                f"elapsed={elapsed:.1f}s{extra}",
                flush=True,
            )

            wall_sec = time.perf_counter() - t_job
            last_meta = {
                "last_case_id": case_id,
                "last_k": k,
                "last_strategy": strategy,
                "last_elapsed_sec": round(elapsed, 2),
                "wall_sec": round(wall_sec, 2),
                "mode": mode,
                "block_size": block_size,
            }
            if block_idx is not None:
                last_meta["last_block_index"] = block_idx

            _persist_artifacts(
                out_dir,
                records=records,
                k_values=k_values,
                n_cases=len(cases),
                compare_scheme_a=compare_scheme_a,
                completed_keys=completed_keys,
                total_runs=total_runs,
                config=config,
                warmup_sec=warmup_sec,
                last_meta=last_meta,
                final=False,
            )

            if block_idx is not None and strategy == "pipeline" and interleave_k:
                block_cases = cases[block_idx * block_size : (block_idx + 1) * block_size]
                if all(
                    _run_key(str(c.get("case_id")), "pipeline", k) in completed_keys
                    for c in block_cases
                ):
                    lo = block_idx * block_size
                    hi = lo + len(block_cases) - 1
                    print(f"[batch] checkpoint block={block_idx} cases={lo}-{hi} k={k} complete", flush=True)
    finally:
        await render_engine.close()

    pipeline_records = [r for r in records if r.get("strategy") == "pipeline"]
    curve = _curve_from_records(pipeline_records, k_values, len(cases))
    for row in curve:
        if row.get("complete"):
            timing = _summarize_timing(
                [float(r["elapsed_sec"]) for r in pipeline_records if r.get("k") == row["k"] and "elapsed_sec" in r]
            )
            print(
                f"[batch] k={row['k']} done fix_rate={row['fix_rate']:.4f} "
                f"({row['fixed']}/{row['n']}) timing mean={timing['mean_sec']}s "
                f"p90={timing['p90_sec']}s "
                f"throughput={timing['n'] / (timing['total_sec'] / 3600) if timing['total_sec'] else 0:.1f} cases/h",
                flush=True,
            )

    p_b2 = float(os.environ.get("ABLATION_P_B2", "0.45"))
    p_b3 = float(os.environ.get("ABLATION_P_B3", "0.57"))
    p_indep = p_b2 * p_b3
    p_joint = float(os.environ.get("ABLATION_P_JOINT_ROUND", "0.195"))

    def _fix_rate_at_k(p_round: float) -> dict[int, float]:
        return {k: round(1 - (1 - p_round) ** k, 4) for k in k_values}

    theory_indep = _fix_rate_at_k(p_indep)
    theory_joint = _fix_rate_at_k(p_joint)
    theory_vs_actual = [
        {
            "k": row["k"],
            "actual": row["fix_rate"],
            "theory_independent_product": theory_indep.get(row["k"], 0.0),
            "theory_l1_joint_strict": theory_joint.get(row["k"], 0.0),
        }
        for row in curve
    ]

    scheme_a_records = [r for r in records if r.get("strategy") == "end_to_end"]
    wall_sec = time.perf_counter() - t_job
    all_done = len(completed_keys) >= total_runs
    result = {
        "n_cases": len(cases),
        "k_values": k_values,
        "block_size": block_size,
        "interleave_k": interleave_k,
        "fix_rate_curve": curve,
        "records": pipeline_records,
        "theory": {
            "reporting_note": (
                "independent_product: B2/B3 边际乘积上界。"
                " l1_joint_strict: 用 L1 联合 p 外推 1-(1-p)^K，假定各轮 i.i.d.（Pipeline 中常不成立）。"
                " K=1 可对照联合 p；K>=2 以实测 fix_rate_curve 为准。"
            ),
            "independent_product": {
                "label": "乐观上界：假设 B2/B3 独立，单轮成功率 = 边际乘积",
                "p_b2": p_b2,
                "p_b3": p_b3,
                "p_round": round(p_indep, 4),
                "by_k": theory_indep,
            },
            "l1_joint_strict_index": {
                "label": "L1 离线 B2∧B3 联合 strict（index 配对，n=200）",
                "p_round": p_joint,
                "source": "yzy/docs/ABLATION_RESULTS.md §3.3",
                "by_k": theory_joint,
            },
        },
        "theory_vs_actual": theory_vs_actual,
    }

    if compare_scheme_a:
        a_ok = sum(1 for r in scheme_a_records if r.get("fixed"))
        result["scheme_a"] = {
            "fix_rate": round(a_ok / len(cases), 4) if cases else 0.0,
            "records": scheme_a_records,
        }
        result["rq2_pipeline_vs_scheme_a"] = {
            "pipeline_k5": next((c["fix_rate"] for c in curve if c["k"] == 5), None),
            "scheme_a_k1": result["scheme_a"]["fix_rate"],
        }

    result["timing"] = _build_timing_summary(
        records=pipeline_records,
        k_values=k_values,
        warmup_sec=warmup_sec,
        wall_sec=wall_sec,
        compare_scheme_a=compare_scheme_a,
        scheme_a_records=scheme_a_records or None,
    )

    _persist_artifacts(
        out_dir,
        records=records,
        k_values=k_values,
        n_cases=len(cases),
        compare_scheme_a=compare_scheme_a,
        completed_keys=completed_keys,
        total_runs=total_runs,
        config=config,
        warmup_sec=warmup_sec,
        last_meta={"wall_sec": round(wall_sec, 2), "status": "complete" if all_done else "incomplete"},
        final=all_done,
    )
    result["_all_done"] = all_done
    result["_pending_runs"] = max(0, total_runs - len(completed_keys))
    return result


def main() -> int:
    p = argparse.ArgumentParser(description="Batch Pipeline Fix Rate eval")
    p.add_argument("--cases", default="/root/yx/cases/pipeline_eval.jsonl")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--k", default="1,5,10", help="Comma-separated max_iterations values")
    p.add_argument("--out-dir", default="/root/autodl-tmp/yzy/outputs/ablation_study")
    p.add_argument("--compare-scheme-a", action="store_true")
    p.add_argument("--mock", action="store_true", help="Use MockModelAdapter (smoke test without GPU)")
    p.add_argument(
        "--block-size",
        type=int,
        default=0,
        help="Block size for interleaved scheduling (e.g. 20 => cases 0-19, 20-39, ...)",
    )
    p.add_argument(
        "--interleave-k",
        action="store_true",
        help="Within each block run k=1 then k=5 then k=10 before next block",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint.json in --out-dir when config matches",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing checkpoint and start a new run in --out-dir",
    )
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _config_fingerprint(
        cases_path=cases_path,
        n_cases=len(cases),
        k_values=k_values,
        block_size=args.block_size,
        interleave_k=args.interleave_k,
        compare_scheme_a=args.compare_scheme_a,
    )

    auto_resume = (out_dir / "checkpoint.json").exists() and not args.fresh
    resume = args.resume or auto_resume
    if auto_resume and not args.resume:
        print("[batch] found checkpoint.json, auto-resume enabled (use --fresh to restart)", flush=True)

    result = asyncio.run(
        _run_eval(
            cases,
            k_values,
            args.compare_scheme_a,
            force_mock=args.mock,
            out_dir=out_dir,
            block_size=args.block_size,
            interleave_k=args.interleave_k,
            resume=resume,
            fresh=args.fresh,
            config=config,
        )
    )
    print(f"[batch] writing results -> {out_dir}", flush=True)

    joint_by_k = result["theory"]["l1_joint_strict_index"]["by_k"]
    indep_by_k = result["theory"]["independent_product"]["by_k"]
    (out_dir / "fix_rate_theory_vs_actual.json").write_text(
        json.dumps(
            {
                "theory": result["theory"],
                "theory_vs_actual": result["theory_vs_actual"],
                "headline_k5_actual": next((c["fix_rate"] for c in result["fix_rate_curve"] if c["k"] == 5), None),
                "headline_k5_theory_independent": indep_by_k.get(5),
                "headline_k5_theory_l1_joint": joint_by_k.get(5),
                "recommended_baseline": "theory_l1_joint_strict",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.compare_scheme_a and result.get("_all_done"):
        (out_dir / "rq2_pipeline_vs_scheme_a.json").write_text(
            json.dumps(result["rq2_pipeline_vs_scheme_a"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    all_done = result.pop("_all_done", True)
    result.pop("_pending_runs", None)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    if not all_done:
        print(
            f"[batch] INCOMPLETE: {result.get('fix_rate_curve')} — resume with same --out-dir",
            flush=True,
        )
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
