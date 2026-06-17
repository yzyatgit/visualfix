from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap_sys_path() -> None:
    # 使 `import yzy...` 可用：仓库根目录为 /root（包含 yzy/ 包）
    root = Path(__file__).resolve().parent.parent
    rs = str(root)
    if rs not in sys.path:
        sys.path.insert(0, rs)


_bootstrap_sys_path()

from yzy.training.run_train import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
