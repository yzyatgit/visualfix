"""方案 B 模块 3：最小化修复 eval 后生成式字段评测。"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import TrainerCallback

from ..data.parquet_b3_repair import aggregate_b3_metrics, compare_repair
from .b3_property_constrained_generate import generate_b3_repair
from .chunked_weighted_ce import hf_forward_for_generation
from .line_fix_metrics import assistant_text_from_messages
from .qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

logger = logging.getLogger(__name__)


class B3RepairEvalCallback(TrainerCallback):
    def __init__(
        self,
        *,
        max_samples: int = 200,
        max_new_tokens: int = 192,
        image_max_pixels: int | None = 262144,
        constrain_property: bool = False,
    ) -> None:
        self.max_samples = max(1, int(max_samples))
        self.max_new_tokens = int(max_new_tokens)
        self.image_max_pixels = image_max_pixels
        self.constrain_property = bool(constrain_property)
        self._trainer: Any = None

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        tr = kwargs.get("trainer")
        if tr is not None:
            self._trainer = tr

    @torch.inference_mode()
    def _run_eval(self, trainer: Any) -> dict[str, float]:
        model = trainer.model
        processor = trainer.processing_class
        eval_ds = trainer.eval_dataset
        if eval_ds is None:
            return {}

        if getattr(processor, "image_processor", None) is not None and self.image_max_pixels:
            processor.image_processor.max_pixels = self.image_max_pixels

        was_training = model.training
        gc_was_on = bool(getattr(model, "is_gradient_checkpointing", False))
        if gc_was_on:
            model.gradient_checkpointing_disable()
        model.eval()
        per_sample: list[dict[str, bool]] = []

        try:
            with hf_forward_for_generation(model):
                for idx, sample in enumerate(eval_ds):
                    if idx >= self.max_samples:
                        break
                    messages = sample.get("messages")
                    if not messages:
                        continue
                    gold = assistant_text_from_messages(messages)
                    prompt_msgs = messages[:-1] if messages[-1].get("role") == "assistant" else messages
                    prompt_msgs = resolve_message_images_inplace(list(prompt_msgs))

                    text = processor.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )
                    images: list[Any] = []
                    for turn in prompt_msgs:
                        for block in turn.get("content", []):
                            if block.get("type") == "image":
                                images.append(block["image"])

                    inputs = processor(
                        text=[text],
                        images=images or None,
                        return_tensors="pt",
                        padding=True,
                    )
                    inputs = {
                        k: v.to(model.device) if hasattr(v, "to") else v
                        for k, v in filter_generate_inputs(inputs).items()
                    }
                    meta = sample.get("meta") or {}
                    out = generate_b3_repair(
                        model,
                        inputs=inputs,
                        processor=processor,
                        max_new_tokens=self.max_new_tokens,
                        candidates=meta.get("candidates"),
                        constrain_property=self.constrain_property,
                    )
                    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
                    pred = processor.batch_decode(
                        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                    per_sample.append(compare_repair(gold, pred))
        finally:
            if gc_was_on:
                model.gradient_checkpointing_enable()
            if was_training:
                model.train()

        metrics = aggregate_b3_metrics(per_sample)
        suffix = ", property-constrained" if self.constrain_property else ""
        logger.info(
            "b3 repair eval (n=%s%s): strict=%.4f parse=%.4f property=%.4f old=%.4f new=%.4f",
            int(metrics.get("eval_b3_samples", 0)),
            suffix,
            metrics.get("eval_b3_strict_acc", 0.0),
            metrics.get("eval_b3_parse_rate", 0.0),
            metrics.get("eval_b3_property_acc", 0.0),
            metrics.get("eval_b3_old_value_acc", 0.0),
            metrics.get("eval_b3_new_value_acc", 0.0),
        )
        return metrics

    def on_evaluate(self, args, state, control, metrics=None, **kwargs) -> None:
        trainer = kwargs.get("trainer") or self._trainer
        if trainer is None:
            logger.warning("B3RepairEvalCallback: 无 trainer，跳过")
            return
        if not getattr(trainer, "is_world_process_zero", lambda: True)():
            return
        try:
            extra = self._run_eval(trainer)
        except Exception:
            logger.exception("b3 repair eval 失败")
            if metrics is not None:
                metrics.setdefault("eval_b3_strict_acc", 0.0)
                metrics.setdefault("eval_b3_samples", 0.0)
            return
        if metrics is not None and extra:
            metrics.update(extra)
