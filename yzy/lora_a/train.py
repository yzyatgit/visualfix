#!/usr/bin/env python3
"""lora_a 微调入口：GPU 就绪后在本目录执行 `python train.py` 或 `bash run.sh`。"""

from __future__ import annotations

import sys
from pathlib import Path


def _repo_root() -> Path:
    # /root/yzy/lora_a/train.py -> /root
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
