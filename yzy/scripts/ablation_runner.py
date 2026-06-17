#!/usr/bin/env python3
"""VisualFix ablation orchestrator: checkpoint, resume, logging, figures, bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_MANIFEST = Path(__file__).resolve().parent / "ablation_manifest.yaml"
_DEFAULT_OUT = Path("/root/autodl-tmp/yzy/outputs/ablation_study")
_CONDA_PYTHON = Path("/root/miniconda3/envs/yzy_lora/bin/python")


def _python_prefix() -> str:
    if _CONDA_PYTHON.exists():
        return f"source /root/miniconda3/etc/profile.d/conda.sh && conda activate yzy_lora && "
    return ""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _manifest_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is None:
        raise RuntimeError("PyYAML required: pip install pyyaml")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid manifest: {path}")
    return data


def train_running() -> bool:
    train_dirs = ("lora_b2_no_type_v3", "lora_b3_v4", "lora_b3_v5")
    try:
        out = subprocess.run(
            ["pgrep", "-f", r"python.*train\.py"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    for pid_s in out.stdout.split():
        try:
            cwd = Path(f"/proc/{pid_s.strip()}/cwd").resolve()
        except OSError:
            continue
        if any(part in cwd.parts for part in train_dirs):
            return True
    return False


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def init_checkpoint(manifest: dict[str, Any], manifest_path: Path, out_root: Path) -> dict[str, Any]:
    text = manifest_path.read_text(encoding="utf-8")
    tasks_state: dict[str, Any] = {}
    for task in manifest.get("tasks", []):
        tasks_state[task["id"]] = {"status": "pending"}
    return {
        "run_id": f"ablation_{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "manifest_path": str(manifest_path),
        "manifest_hash": _manifest_hash(text),
        "slots_provisional": manifest.get("slots_provisional", {}),
        "slots_final": None,
        "tasks": tasks_state,
        "updated_at": _utc_now(),
    }


def load_or_init_checkpoint(manifest: dict[str, Any], manifest_path: Path, out_root: Path, resume: bool) -> dict[str, Any]:
    ckpt_path = out_root / "run_checkpoint.json"
    if resume and ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        # sync new tasks from manifest
        for task in manifest.get("tasks", []):
            tid = task["id"]
            if tid not in ckpt.get("tasks", {}):
                ckpt.setdefault("tasks", {})[tid] = {"status": "pending"}
        return ckpt
    return init_checkpoint(manifest, manifest_path, out_root)


def expand_cmd(cmd: str, manifest: dict[str, Any], out_root: Path, offset: int = 0) -> str:
    paths = dict(manifest.get("paths", {}))
    paths["out_root"] = str(out_root)
    paths["offset"] = str(offset)

    def repl(m: re.Match[str]) -> str:
        key = m.group(1)
        if key in paths:
            return str(paths[key])
        return m.group(0)

    return re.sub(r"\{(\w+)\}", repl, cmd)


def deps_satisfied(task: dict[str, Any], ckpt: dict[str, Any]) -> bool:
    for dep in task.get("depends_on", []):
        if dep == "slot_final_frozen":
            if not ckpt.get("slots_final"):
                return False
            continue
        dep_state = ckpt.get("tasks", {}).get(dep, {})
        if dep_state.get("status") != "done":
            return False
    return True


def outputs_exist(out_root: Path, outputs: list[str]) -> bool:
    return all((out_root / rel).exists() for rel in outputs)


def write_task_meta(task_dir: Path, task: dict[str, Any], cmd: str, started: str, finished: str | None, exit_code: int | None) -> None:
    meta = {
        "task_id": task["id"],
        "track": task.get("track"),
        "rq": task.get("rq", []),
        "command": cmd,
        "started_at": started,
        "finished_at": finished,
        "exit_code": exit_code,
    }
    (task_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extract_summary_from_outputs(out_root: Path, outputs: list[str], task_dir: Path) -> None:
    """Copy or symlink first summary.json found into task_dir/summary.json."""
    for rel in outputs:
        p = out_root / rel
        if p.name == "summary.json" and p.exists():
            (task_dir / "summary.json").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
            return
        parent_summary = p.parent / "summary.json"
        if parent_summary.exists():
            (task_dir / "summary.json").write_text(parent_summary.read_text(encoding="utf-8"), encoding="utf-8")
            return


def run_task(
    task: dict[str, Any],
    manifest: dict[str, Any],
    out_root: Path,
    ckpt: dict[str, Any],
    retry_failed: bool,
) -> bool:
    tid = task["id"]
    state = ckpt["tasks"].setdefault(tid, {"status": "pending"})
    status = state.get("status", "pending")

    if status == "done":
        return True
    if status == "skipped":
        return True
    if status == "failed" and not retry_failed:
        return False
    if status == "running":
        # resume interrupted run
        pass

    offset = 0
    if task.get("resumable") and state.get("progress"):
        offset = int(state["progress"].get("offset", 0))

    cmd = expand_cmd(task["cmd"], manifest, out_root, offset=offset)
    task_dir = out_root / "tasks" / tid
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "run.log"

    state["status"] = "running"
    state["started_at"] = state.get("started_at") or _utc_now()
    ckpt["updated_at"] = _utc_now()
    atomic_write_json(out_root / "run_checkpoint.json", ckpt)

    shell_cmd = _python_prefix() + cmd
    print(f"[runner] START {tid}: {shell_cmd}")
    started = _utc_now()
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{_REPO}:{_REPO.parent / 'yx'}:{env.get('PYTHONPATH', '')}"

    with log_path.open("a", encoding="utf-8") as log_f:
        log_f.write(f"\n=== {started} ===\n$ {shell_cmd}\n")
        log_f.flush()
        proc = subprocess.run(
            shell_cmd,
            shell=True,
            executable="/bin/bash",
            cwd=str(_REPO),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )

    exit_code = proc.returncode
    finished = _utc_now()
    outputs = task.get("outputs", [])
    ok_outputs = outputs_exist(out_root, outputs)

    write_task_meta(task_dir, task, cmd, started, finished, exit_code)
    if ok_outputs:
        extract_summary_from_outputs(out_root, outputs, task_dir)

    if exit_code == 0 and ok_outputs:
        state["status"] = "done"
        state["finished_at"] = finished
        state["exit_code"] = 0
        state["outputs"] = outputs
        state.pop("progress", None)
        print(f"[runner] DONE {tid}")
        return True

    state["status"] = "failed"
    state["finished_at"] = finished
    state["exit_code"] = exit_code
    state["outputs_missing"] = [rel for rel in outputs if not (out_root / rel).exists()]
    print(f"[runner] FAILED {tid} exit={exit_code} missing={state.get('outputs_missing')}")
    return False


def filter_tasks(manifest: dict[str, Any], track: str | None, only: set[str] | None) -> list[dict[str, Any]]:
    tasks = manifest.get("tasks", [])
    out: list[dict[str, Any]] = []
    for t in tasks:
        if track and t.get("track") != track:
            continue
        if only and t["id"] not in only:
            continue
        out.append(t)
    return out


def run_figures(out_root: Path) -> int:
    script = _REPO / "scripts" / "build_ablation_figures.py"
    if not script.exists():
        print("[runner] build_ablation_figures.py not found, skip")
        return 1
    py = str(_CONDA_PYTHON) if _CONDA_PYTHON.exists() else sys.executable
    proc = subprocess.run(
        [py, str(script), "--out-root", str(out_root)],
        cwd=str(_REPO),
        check=False,
    )
    return proc.returncode


def generate_master_ablation(out_root: Path, ckpt: dict[str, Any], manifest: dict[str, Any]) -> None:
    lines = [
        "# MASTER_ABLATION",
        "",
        f"- run_id: `{ckpt.get('run_id')}`",
        f"- updated: {ckpt.get('updated_at')}",
        f"- slots_provisional: `{json.dumps(ckpt.get('slots_provisional'), ensure_ascii=False)}`",
        f"- slots_final: `{json.dumps(ckpt.get('slots_final'), ensure_ascii=False)}`",
        "",
        "## Task checklist",
        "",
        "| task | track | status |",
        "|------|-------|--------|",
    ]
    task_by_id = {t["id"]: t for t in manifest.get("tasks", [])}
    for tid, st in sorted(ckpt.get("tasks", {}).items()):
        tr = task_by_id.get(tid, {}).get("track", "?")
        lines.append(f"| {tid} | {tr} | {st.get('status', '?')} |")

    lines.extend(["", "## RQ summary (from task summaries)", ""])
    for task_dir in sorted((out_root / "tasks").glob("*/summary.json")) if (out_root / "tasks").exists() else []:
        try:
            summary = json.loads(task_dir.read_text(encoding="utf-8"))
            overall = summary.get("overall") or summary
            strict = overall.get("strict_acc") or overall.get("strict_rate")
            lines.append(f"- **{task_dir.parent.name}**: strict={strict}")
        except Exception:
            pass

    for extra in ("fix_rate_vs_k.json", "fix_rate_theory_vs_actual.json", "rq3_zeroshot_vs_finetuned.json"):
        p = out_root / extra
        if p.exists():
            lines.append(f"- `{extra}` present")

    lines.extend(["", "## Figures", ""])
    fig_dir = out_root / "figures"
    if fig_dir.exists():
        for png in sorted(fig_dir.glob("*.png")):
            lines.append(f"- figures/{png.name}")

    failed = [tid for tid, st in ckpt.get("tasks", {}).items() if st.get("status") == "failed"]
    if failed:
        lines.extend(["", "## Failed tasks", "", "Re-run with `--retry-failed`:", ""])
        for tid in failed:
            lines.append(f"- {tid}")

    (out_root / "MASTER_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="VisualFix ablation runner")
    p.add_argument("--manifest", default=str(_DEFAULT_MANIFEST))
    p.add_argument("--out-root", default=str(_DEFAULT_OUT))
    p.add_argument("--resume", action="store_true", help="Load checkpoint and skip done tasks")
    p.add_argument("--track", choices=["A", "B", "C"], help="Run only one track")
    p.add_argument("--only", help="Comma-separated task ids")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--figures-only", action="store_true")
    p.add_argument("--bundle", action="store_true")
    p.add_argument("--mark-slots-final", action="store_true", help="Unlock Track C tasks")
    p.add_argument("--no-wait-train", action="store_true", help="Do not pause when training is active")
    args = p.parse_args()

    manifest_path = Path(args.manifest)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path)
    if manifest.get("out_root"):
        out_root = Path(manifest["out_root"])

    ckpt = load_or_init_checkpoint(manifest, manifest_path, out_root, resume=args.resume or args.mark_slots_final)

    if args.mark_slots_final:
        ckpt["slots_final"] = dict(ckpt.get("slots_provisional", {}))
        ckpt["updated_at"] = _utc_now()
        atomic_write_json(out_root / "run_checkpoint.json", ckpt)
        print(f"[runner] slots_final marked: {ckpt['slots_final']}")

    if args.figures_only:
        run_figures(out_root)
        generate_master_ablation(out_root, ckpt, manifest)
        return 0

    if args.bundle:
        bundle_script = _REPO / "scripts" / "ablation_bundle.sh"
        if bundle_script.exists():
            subprocess.run(["bash", str(bundle_script), str(out_root)], check=False)
        generate_master_ablation(out_root, ckpt, manifest)
        return 0

    only_set = set(args.only.split(",")) if args.only else None
    tasks = filter_tasks(manifest, args.track, only_set)

    any_failed = False
    for task in tasks:
        if not deps_satisfied(task, ckpt):
            print(f"[runner] SKIP {task['id']} (deps not satisfied)")
            continue

        if task.get("gpu") and not args.no_wait_train:
            while train_running():
                print(f"[runner] training active, wait 120s ({task['id']})")
                time.sleep(120)

        ok = run_task(task, manifest, out_root, ckpt, args.retry_failed)
        ckpt["updated_at"] = _utc_now()
        atomic_write_json(out_root / "run_checkpoint.json", ckpt)
        if not ok:
            any_failed = True

    # per-track figures
    if args.track in (None, "A", "B", "C"):
        run_figures(out_root)
    generate_master_ablation(out_root, ckpt, manifest)

    if args.track == "C" and not any_failed:
        bundle_script = _REPO / "scripts" / "ablation_bundle.sh"
        if bundle_script.exists():
            subprocess.run(["bash", str(bundle_script), str(out_root)], check=False)

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
