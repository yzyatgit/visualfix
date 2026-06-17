#!/usr/bin/env python3
"""Track A API eval: Qwen API end-to-end or full-API pipeline on case subset."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_YX = Path("/root/yx")
if str(_YX) not in sys.path:
    sys.path.insert(0, str(_YX))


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


_load_env_file(_YX / "backend" / ".env")

from backend.app.schemas import VisualDebugRequest, Viewport
from backend.app.services.model_adapter import MockModelAdapter
from backend.app.services.pipeline import VisualFixPipeline
from backend.app.services.qwen_adapter import QwenChatModelAdapter
from backend.app.services.render_engine import PlaywrightRenderEngine
from backend.app.services.tracer import HierarchicalTracer

CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_key(case_id: str) -> str:
    return str(case_id)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _rewrite_records_jsonl(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _upsert_record(records: list[dict], row: dict) -> None:
    key = _run_key(str(row.get("case_id")))
    records[:] = [r for r in records if _run_key(str(r.get("case_id"))) != key]
    records.append(row)


def _load_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_config(*, cases_path: Path, n: int, strategy: str, provider: str) -> dict:
    return {
        "cases": str(cases_path.resolve()),
        "n": n,
        "strategy": strategy,
        "provider": provider,
    }


def _prune_error_records(records: list[dict], completed_keys: set[str]) -> tuple[list[dict], set[str], int]:
    good: list[dict] = []
    good_keys: set[str] = set()
    dropped = 0
    for row in records:
        if row.get("error"):
            dropped += 1
            continue
        good.append(row)
        good_keys.add(_run_key(str(row.get("case_id"))))
    return good, good_keys, dropped


def _init_resume_state(
    out_dir: Path,
    *,
    config: dict,
    resume: bool,
    fresh: bool,
) -> tuple[list[dict], set[str], bool]:
    checkpoint_path = out_dir / "checkpoint.json"
    records_path = out_dir / "records.jsonl"

    if fresh and checkpoint_path.exists():
        print("[api_eval] --fresh: ignoring existing checkpoint/records", flush=True)
        return [], set(), False

    checkpoint = _load_checkpoint(checkpoint_path)
    if not resume or checkpoint is None:
        return [], set(), False

    records = _load_jsonl(records_path)
    saved_cfg = checkpoint.get("config") or {}
    if saved_cfg != config:
        print("[api_eval] checkpoint config mismatch; refusing to resume", flush=True)
        print(json.dumps({"expected": config, "checkpoint": saved_cfg}, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2)

    completed = set(checkpoint.get("completed_keys") or [])
    records, completed, dropped = _prune_error_records(records, completed)
    if dropped:
        print(f"[api_eval] resume: pruned {dropped} error records; {len(completed)} successful runs kept", flush=True)
        _rewrite_records_jsonl(records_path, records)
        checkpoint["completed_keys"] = sorted(completed)
        checkpoint["done_runs"] = len(completed)
        _atomic_write_json(checkpoint_path, checkpoint)

    resumed = len(completed) > 0 or dropped > 0
    if resumed:
        print(
            f"[api_eval] resume from checkpoint: {len(completed)} runs done, "
            f"{len(records)} records loaded",
            flush=True,
        )
    return records, completed, resumed


def _api_or_mock():
    try:
        return QwenChatModelAdapter.from_env_with_prefix("")
    except RuntimeError:
        return MockModelAdapter()


def _load_cases(n: int, cases_path: Path | None = None) -> list[dict]:
    cases_path = cases_path or Path("/root/yx/cases/pipeline_eval.jsonl")
    if not cases_path.exists():
        return [_synthetic_case(i) for i in range(n)]
    cases: list[dict] = []
    with cases_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            cases.append(json.loads(line))
            if len(cases) >= n:
                break
    while len(cases) < n:
        cases.append(_synthetic_case(len(cases)))
    return cases


def _synthetic_case(i: int) -> dict:
    return {
        "case_id": f"synthetic_{i}",
        "prompt": "按钮颜色与参考不一致，请修复。",
        "code": (
            "<!DOCTYPE html><html><head><style>"
            ".btn { background: #ff0000; color: white; padding: 12px; }"
            "</style></head><body><button class='btn'>Submit</button></body></html>"
        ),
        "screenshots": [],
        "viewport": {"width": 800, "height": 600},
    }


def _summarize(records: list[dict], *, strategy: str, provider: str, n_cases: int) -> dict:
    ok_records = [r for r in records if not r.get("error")]
    ok = sum(1 for r in ok_records if r.get("fixed"))
    elig = len(ok_records)
    return {
        "strategy": strategy,
        "provider": provider,
        "n": n_cases,
        "done_runs": elig,
        "fix_rate": round(ok / elig, 4) if elig else 0.0,
        "fixed": ok,
        "error_runs": sum(1 for r in records if r.get("error")),
        "records": records,
    }


def _persist_progress(
    out_dir: Path,
    *,
    config: dict,
    records: list[dict],
    completed_keys: set[str],
    total_runs: int,
    provider: str,
    wall_sec: float,
    final: bool = False,
) -> None:
    ok_records = [r for r in records if not r.get("error")]
    fixed = sum(1 for r in ok_records if r.get("fixed"))
    progress = {
        "status": "complete" if final else "in_progress",
        "updated_at": _utc_now(),
        "done": len(completed_keys),
        "total_runs": total_runs,
        "fix_rate": round(fixed / len(ok_records), 4) if ok_records else 0.0,
        "fixed": fixed,
        "error_runs": sum(1 for r in records if r.get("error")),
        "provider": provider,
        "wall_sec": round(wall_sec, 2),
        "config": config,
        "artifact_files": {
            "checkpoint": "checkpoint.json",
            "records": "records.jsonl",
            "progress": "progress.json",
            "results": "results.json",
        },
    }
    _atomic_write_json(out_dir / "progress.json", progress)


async def _run_one(
    pipeline: VisualFixPipeline,
    render_engine: PlaywrightRenderEngine,
    case: dict,
    *,
    strategy: str,
) -> dict:
    screenshots = list(case.get("screenshots", []))
    viewport = Viewport(**case.get("viewport", {"width": 800, "height": 600}))
    if not screenshots and strategy == "end_to_end":
        ref = await render_engine.render(
            case["code"].replace("#ff0000", "#118ab2"),
            viewport,
        )
        screenshots = [ref.screenshot_base64]

    req = VisualDebugRequest(
        prompt=case.get("prompt", "视觉缺陷"),
        code=case["code"],
        screenshots=screenshots,
        strategy=strategy,  # type: ignore[arg-type]
        viewport=viewport,
        max_iterations=5 if strategy == "pipeline" else 1,
    )
    resp = await pipeline.run(req)
    val = (resp.report.validation or "").strip().lower()
    fixed = val in ("通过", "fixed=true")
    return {
        "case_id": case.get("case_id"),
        "strategy": strategy,
        "fixed": fixed,
        "validation": resp.report.validation,
        "iteration_count": resp.report.iterationCount,
    }


async def _run_eval(
    cases: list[dict],
    *,
    strategy: str,
    out_dir: Path,
    config: dict,
    resume: bool,
    fresh: bool,
) -> dict:
    records, completed_keys, did_resume = _init_resume_state(
        out_dir,
        config=config,
        resume=resume,
        fresh=fresh,
    )

    pending = [c for c in cases if _run_key(str(c.get("case_id"))) not in completed_keys]
    total_runs = len(cases)

    api = _api_or_mock()
    provider = "api" if isinstance(api, QwenChatModelAdapter) else "mock"
    render_engine = PlaywrightRenderEngine()
    tracer = HierarchicalTracer(render_engine=render_engine, model_adapter=api)
    pipeline = VisualFixPipeline(
        render_engine=render_engine,
        end_to_end_model_adapter=api,
        locate_model_adapter=api,
        repair_model_adapter=api,
        tracer=tracer,
    )

    print(
        f"[api_eval] start strategy={strategy} provider={provider} "
        f"n_cases={len(cases)} total_runs={total_runs} pending={len(pending)} "
        f"resume={did_resume}",
        flush=True,
    )

    records_path = out_dir / "records.jsonl"
    checkpoint_path = out_dir / "checkpoint.json"
    t_job = time.perf_counter()
    done = len(completed_keys)

    for case in pending:
        done += 1
        case_id = case.get("case_id")
        key = _run_key(str(case_id))
        t_case = time.perf_counter()
        try:
            r = await _run_one(pipeline, render_engine, case, strategy=strategy)
        except Exception as exc:
            r = {
                "case_id": case_id,
                "strategy": strategy,
                "fixed": False,
                "validation": "error",
                "iteration_count": 0,
                "error": str(exc)[:500],
            }
            print(f"[api_eval] ERROR {case_id}: {exc}", flush=True)

        r["elapsed_sec"] = round(time.perf_counter() - t_case, 2)
        wall_sec = time.perf_counter() - t_job

        if not r.get("error"):
            _upsert_record(records, r)
            completed_keys.add(key)
            _rewrite_records_jsonl(records_path, records)
        else:
            print(f"[api_eval] skip checkpoint for error run {case_id}", flush=True)

        checkpoint_payload = {
            "version": CHECKPOINT_VERSION,
            "updated_at": _utc_now(),
            "config": config,
            "completed_keys": sorted(completed_keys),
            "done_runs": len(completed_keys),
            "total_runs": total_runs,
            "started_at": (_load_checkpoint(checkpoint_path) or {}).get("started_at") or _utc_now(),
        }
        _atomic_write_json(checkpoint_path, checkpoint_payload)
        _persist_progress(
            out_dir,
            config=config,
            records=records,
            completed_keys=completed_keys,
            total_runs=total_runs,
            provider=provider,
            wall_sec=wall_sec,
        )

        print(
            f"[api_eval] {done}/{total_runs} {case_id} fixed={r.get('fixed')} "
            f"elapsed={r['elapsed_sec']}s err={bool(r.get('error'))}",
            flush=True,
        )

    wall_sec = time.perf_counter() - t_job
    all_done = len(completed_keys) >= total_runs
    result = _summarize(records, strategy=strategy, provider=provider, n_cases=len(cases))
    result["wall_sec"] = round(wall_sec, 2)
    result["status"] = "complete" if all_done else "incomplete"
    result["pending_runs"] = max(0, total_runs - len(completed_keys))

    _persist_progress(
        out_dir,
        config=config,
        records=records,
        completed_keys=completed_keys,
        total_runs=total_runs,
        provider=provider,
        wall_sec=wall_sec,
        final=all_done,
    )
    result["_all_done"] = all_done
    return result


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir:
        return Path(args.out_dir)
    if args.out:
        out = Path(args.out)
        if out.suffix == ".json":
            return out.parent / out.stem
        return out
    raise SystemExit("--out-dir is required (or pass --out path.json to derive a directory)")


def main() -> int:
    p = argparse.ArgumentParser(description="Batch API eval with checkpoint resume")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--strategy", choices=["end_to_end", "pipeline"], default="end_to_end")
    p.add_argument("--provider", default="api")
    p.add_argument("--cases", default="/root/yx/cases/pipeline_eval.jsonl", help="pipeline_eval.jsonl path")
    p.add_argument("--out-dir", default=None, help="Output directory for checkpoint + results")
    p.add_argument("--out", default=None, help="Legacy: also write final results.json to this path")
    p.add_argument("--resume", action="store_true", help="Resume when checkpoint.json exists")
    p.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint and restart")
    args = p.parse_args()

    if args.provider == "api" and not os.environ.get("VISUALFIX_API_KEY"):
        print("[api_eval] VISUALFIX_API_KEY missing — will use mock adapter", flush=True)

    cases_path = Path(args.cases)
    cases = _load_cases(args.n, cases_path)
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _build_config(
        cases_path=cases_path,
        n=args.n,
        strategy=args.strategy,
        provider=args.provider,
    )

    auto_resume = (out_dir / "checkpoint.json").exists() and not args.fresh
    if auto_resume and not args.resume:
        print("[api_eval] found checkpoint.json, auto-resume enabled (use --fresh to restart)", flush=True)

    result = asyncio.run(
        _run_eval(
            cases,
            strategy=args.strategy,
            out_dir=out_dir,
            config=config,
            resume=args.resume or auto_resume,
            fresh=args.fresh,
        )
    )

    all_done = result.pop("_all_done", result.get("status") == "complete")
    records = result.pop("records")
    payload = {**result, "records": records}
    results_path = out_dir / "results.json"
    if all_done:
        results_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif results_path.exists():
        results_path.unlink()

    if args.out and all_done:
        legacy_out = Path(args.out)
        legacy_out.parent.mkdir(parents=True, exist_ok=True)
        legacy_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
