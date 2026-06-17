"""按 eval 指标保留 Top-K checkpoint（防后期过拟合后丢失最优权重）。"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

logger = logging.getLogger(__name__)


class SaveTopKEvalCheckpoints(TrainerCallback):
    """每次 eval 后，将 eval 最优的 K 个权重拷到固定目录。

    输出（在 output_dir 下）：
      - checkpoint-eval-top1  （eval 最优）
      - checkpoint-eval-top2  （次优，K>=2 时）
      - eval_topk.json        （排名清单）
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        k: int = 2,
        metric: str = "eval_loss",
        greater_is_better: bool = False,
        processor: Any = None,
    ) -> None:
        if k < 1:
            raise ValueError("save_top_k_eval 至少为 1")
        self.output_dir = Path(output_dir)
        self.k = int(k)
        self.metric = str(metric)
        self.greater_is_better = bool(greater_is_better)
        self.processor = processor
        self.records: list[dict[str, Any]] = []
        self._trainer: Any = None

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        tr = kwargs.get("trainer")
        if tr is not None:
            self._trainer = tr

    def _get_trainer(self, **kwargs) -> Any:
        tr = kwargs.get("trainer") or self._trainer
        if tr is None:
            logger.warning("SaveTopKEvalCheckpoints: 无 trainer，跳过 Top-K 保存")
        return tr

    def _rank_key(self, value: float) -> float:
        return value if self.greater_is_better else -value

    def _canonical_names(self) -> list[str]:
        return [f"checkpoint-eval-top{i + 1}" for i in range(self.k)]

    def _write_manifest(self) -> None:
        manifest = {
            "metric": self.metric,
            "greater_is_better": self.greater_is_better,
            "topk": [
                {
                    "rank": i + 1,
                    "step": int(r["step"]),
                    self.metric: float(r["value"]),
                    "dir": self._canonical_names()[i],
                }
                for i, r in enumerate(self.records)
            ],
        }
        (self.output_dir / "eval_topk.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def on_evaluate(self, args, state, control, metrics=None, **kwargs) -> None:
        if not metrics or self.metric not in metrics:
            return
        trainer = self._get_trainer(**kwargs)
        if trainer is None:
            return

        value = float(metrics[self.metric])
        step = int(state.global_step)
        staging = self.output_dir / f"_eval_staging_step{step}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)

        trainer.save_model(staging)
        if self.processor is not None:
            self.processor.save_pretrained(staging)

        self.records.append({"step": step, "value": value, "staging": staging})
        self.records.sort(key=lambda r: self._rank_key(float(r["value"])), reverse=True)
        self.records = self.records[: self.k]

        keep_staging = {r["staging"] for r in self.records}
        for old in self.output_dir.glob("_eval_staging_step*"):
            if old not in keep_staging:
                shutil.rmtree(old, ignore_errors=True)

        for i, rec in enumerate(self.records):
            name = self._canonical_names()[i]
            dest = self.output_dir / name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(rec["staging"], dest)
            meta = {
                "rank": i + 1,
                "step": int(rec["step"]),
                self.metric: float(rec["value"]),
            }
            (dest / "eval_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info(
                "eval Top-%s: step=%s %s=%.4f -> %s",
                i + 1,
                rec["step"],
                self.metric,
                rec["value"],
                dest,
            )

        self._write_manifest()
