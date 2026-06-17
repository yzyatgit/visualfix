from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from .paths import ori_model_dir, output_root, run_output_dir


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        if value == "@ORI_MODEL":
            return str(ori_model_dir())
        if value == "@OUTPUT_ROOT":
            return str(output_root())
        if value.startswith("@OUTPUT_ROOT/"):
            rel = value.removeprefix("@OUTPUT_ROOT/").lstrip("/")
            return str(output_root() / rel)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_run_config(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a JSON object")
    cfg = deepcopy(raw)
    cfg = _expand(cfg)

    run_name = cfg.get("run_name")
    if not run_name:
        raise ValueError("Config must include string field 'run_name'")

    out = cfg.get("output_dir")
    if not out:
        cfg["output_dir"] = str(run_output_dir(str(run_name)))
    else:
        Path(out).mkdir(parents=True, exist_ok=True)

    base = cfg.get("base_model_path")
    if not base:
        cfg["base_model_path"] = str(ori_model_dir())
    return cfg


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}
