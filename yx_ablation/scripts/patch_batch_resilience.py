#!/usr/bin/env python3
"""批评估容错：Playwright 超时加长 + 单 case 失败不中断整批。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path("/root/yx_ablation")
RE = ROOT / "backend/app/services/render_engine.py"
BE = ROOT / "scripts/batch_pipeline_eval.py"


def patch_render_engine() -> None:
    text = RE.read_text(encoding="utf-8")
    old = """            page = browser.new_page(viewport={"width": viewport.width, "height": viewport.height})
            page.set_content(code, wait_until="load")"""
    new = """            page = browser.new_page(viewport={"width": viewport.width, "height": viewport.height})
            page.set_default_timeout(60_000)
            page.set_default_navigation_timeout(60_000)
            try:
                page.set_content(code, wait_until="load", timeout=60_000)
            except Exception:
                page.set_content(code, wait_until="domcontentloaded", timeout=60_000)"""
    if old not in text:
        if "set_default_timeout(60_000)" in text:
            print("skip render_engine: already patched")
            return
        raise SystemExit("render_engine anchor not found")
    RE.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched render_engine timeout")


def patch_batch_eval() -> None:
    text = BE.read_text(encoding="utf-8")
    old = """        for case in cases:
            r = await _run_one(pipeline, render_engine, case, strategy="pipeline", max_k=k)
            r["k"] = k
            records.append(r)
            ok += int(r["fixed"])"""
    new = """        for case in cases:
            try:
                r = await _run_one(pipeline, render_engine, case, strategy="pipeline", max_k=k)
            except Exception as exc:
                r = {
                    "case_id": case.get("case_id"),
                    "strategy": "pipeline",
                    "max_iterations": k,
                    "fixed": False,
                    "validation": "error",
                    "iteration_count": 0,
                    "error": str(exc)[:500],
                }
                print(f"[batch] ERROR {case.get('case_id')} k={k}: {exc}", flush=True)
            r["k"] = k
            records.append(r)
            ok += int(r["fixed"])"""
    if old not in text:
        if '"error": str(exc)' in text:
            print("skip batch_eval pipeline loop: already patched")
        else:
            raise SystemExit("batch_eval pipeline loop anchor not found")
    else:
        text = text.replace(old, new, 1)

    old2 = """        for case in cases:
            r = await _run_one(pipeline, render_engine, case, strategy="end_to_end", max_k=1)
            a_records.append(r)
            a_ok += int(r["fixed"])"""
    new2 = """        for case in cases:
            try:
                r = await _run_one(pipeline, render_engine, case, strategy="end_to_end", max_k=1)
            except Exception as exc:
                r = {
                    "case_id": case.get("case_id"),
                    "strategy": "end_to_end",
                    "max_iterations": 1,
                    "fixed": False,
                    "validation": "error",
                    "iteration_count": 0,
                    "error": str(exc)[:500],
                }
                print(f"[batch] ERROR scheme_a {case.get('case_id')}: {exc}", flush=True)
            a_records.append(r)
            a_ok += int(r["fixed"])"""
    if old2 in text:
        text = text.replace(old2, new2, 1)
        BE.write_text(text, encoding="utf-8")
        print("patched batch_eval error handling")
    elif '"error": str(exc)' in text:
        BE.write_text(text, encoding="utf-8")
        print("patched batch_eval pipeline loop only")
    else:
        BE.write_text(text, encoding="utf-8")
        print("patched batch_eval pipeline loop only (no scheme_a block)")


def main() -> None:
    patch_render_engine()
    patch_batch_eval()
    import py_compile

    py_compile.compile(str(RE), doraise=True)
    py_compile.compile(str(BE), doraise=True)
    print("done")


if __name__ == "__main__":
    main()
