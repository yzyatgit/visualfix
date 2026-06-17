from __future__ import annotations

import os
from pathlib import Path

# 基模：与此前下载目录一致（可为符号链接到数据盘）
DEFAULT_ORI_MODEL = Path("/root/yzy/ori_model").resolve()

# 输出统一放数据盘，避免占满 30G 系统盘
DEFAULT_OUTPUT_ROOT = Path("/root/autodl-tmp/yzy/outputs").resolve()


def ori_model_dir() -> Path:
    return Path(os.environ.get("YZY_ORI_MODEL", DEFAULT_ORI_MODEL)).resolve()


def output_root() -> Path:
    return Path(os.environ.get("YZY_OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)).resolve()


def run_output_dir(run_name: str) -> Path:
    d = output_root() / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d
