#!/usr/bin/env python3
"""汇总 RQ3：零样本 vs 微调 strict。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    args = p.parse_args()
    root = Path(args.out_root)

    entries = []
    mapping = {
        "A4_zeroshot_b2_vlm": ("B2", "zeroshot_vlm"),
        "A4_zeroshot_b3_vlm": ("B3", "zeroshot_vlm"),
        "A5_b3_text_zeroshot_50": ("B3", "zeroshot_text_n50"),
        "A5_b3_text_zeroshot_200": ("B3", "zeroshot_text"),
        "B1_b2_stratified": ("B2", "finetuned_test"),
        "B2_b3_stratified": ("B3", "finetuned_test"),
        "B1b_b2_validation": ("B2", "finetuned_val"),
        "B2b_b3_validation": ("B3", "finetuned_val"),
        "B3_prompt_with_type": ("B3", "finetuned_with_type_n50"),
        "B3_prompt_with_type_200": ("B3", "finetuned_with_type"),
        "B3_A3_prompt_candidates": ("B3", "finetuned_with_candidates"),
        "B3_A4_no_constrain_property": ("B3", "finetuned_no_constrain"),
        "D1_api_vlm_b2": ("B2", "api_vlm_large"),
        "D2_api_vlm_b3": ("B3", "api_vlm_large"),
        "D3_api_36_b2": ("B2", "api_qwen36_plus"),
        "D3_api_36_b3": ("B3", "api_qwen36_plus"),
    }
    for task_id, (module, group) in mapping.items():
        summary = _load_summary(root / "tasks" / task_id / "summary.json")
        if summary is None:
            summary = _load_summary(root / f"tasks/{task_id}".replace("A5", "tasks/A5_b3_text_zeroshot_50") / "summary.json")
        path = root / "tasks" / task_id / "summary.json"
        if not path.exists() and task_id == "A5_b3_text_zeroshot_50":
            path = root / "b3_text_zeroshot_50" / "summary.json"
        summary = _load_summary(path)
        if not summary:
            continue
        overall = summary.get("overall", {})
        entries.append({
            "task_id": task_id,
            "module": module,
            "group": group,
            "strict_acc": overall.get("strict_acc"),
            "n": overall.get("n"),
            "zeroshot": summary.get("zeroshot", group.startswith("zeroshot")),
            "provider": summary.get("provider"),
            "api_model": summary.get("api_model"),
        })

    out = root / "rq3_zeroshot_vs_finetuned.json"
    out.write_text(json.dumps({"entries": entries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"written {out} ({len(entries)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
