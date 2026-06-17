#!/usr/bin/env python3
"""方案 B 模块 3 v2：new_value 字段加权 loss 短跑。"""

from __future__ import annotations

import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from yzy.training.run_train import main as train_main

    cfg = Path(__file__).resolve().parent / "config.json"
    argv = ["--config", str(cfg)] + sys.argv[1:]
    return int(train_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
