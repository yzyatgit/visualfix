from __future__ import annotations

import importlib
import sys
from pathlib import Path


def _root() -> Path:
    # .../yzy/scripts/verify_env.py -> 仓库根 /root
    return Path(__file__).resolve().parents[2]


def main() -> int:
    sys.path.insert(0, str(_root()))
    mods = [
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "datasets",
        "trl",
    ]
    ok = True
    for m in mods:
        try:
            mod = importlib.import_module(m)
            ver = getattr(mod, "__version__", "?")
            print(f"OK  {m:16s} {ver}")
        except Exception as e:  # pragma: no cover
            ok = False
            print(f"MISS {m:16s} ({e})")

    try:
        import torch

        print("torch.cuda.is_available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0))
    except Exception as e:  # pragma: no cover
        ok = False
        print("torch cuda probe failed:", e)

    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
