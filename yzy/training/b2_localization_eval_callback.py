"""方案 B 分层定位：eval 后生成式字段评测。"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import TrainerCallback

from ..data.parquet_b2_localization import (
    aggregate_b2_metrics,
    b2_omit_defect_type,
    compare_localization,
)
from .b2_colour_constrained_generate import generate_b2_localization
from .chunked_weighted_ce import hf_forward_for_generation
from .line_fix_metrics import assistant_text_from_messages
from .qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

logger = logging.getLogger(__name__)


class B2LocalizationEvalCallback(TrainerCallback):
    def __init__(
        self,
        *,
        max_samples: int = 200,
        max_new_tokens: int = 256,
        image_max_pixels: int | None = 196608,
        include_defect_type: bool = True,
        constrain_target_colour: bool = False,
    ) -> None:
        self.max_samples = max(1, int(max_samples))
        self.max_new_tokens = int(max_new_tokens)
        self.image_max_pixels = image_max_pixels
        self.include_defect_type = bool(include_defect_type)
        self.constrain_target_colour = bool(constrain_target_colour)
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
                    out = generate_b2_localization(
                        model,
                        inputs=inputs,
                        processor=processor,
                        max_new_tokens=self.max_new_tokens,
                        colour_map=meta.get("colour_map"),
                        constrain_target_colour=self.constrain_target_colour,
                    )
                    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
                    pred = processor.batch_decode(
                        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )[0]
                    per_sample.append(
                        compare_localization(
                            gold,
                            pred,
                            include_defect_type=self.include_defect_type,
                        )
                    )
        finally:
            if gc_was_on:
                model.gradient_checkpointing_enable()
            if was_training:
                model.train()

        metrics = aggregate_b2_metrics(
            per_sample,
            include_defect_type=self.include_defect_type,
        )
        if self.include_defect_type:
            logger.info(
                "b2 localization eval (n=%s): strict=%.4f parse=%.4f colour=%.4f drill=%.4f type=%.4f",
                int(metrics.get("eval_b2_samples", 0)),
                metrics.get("eval_b2_strict_acc", 0.0),
                metrics.get("eval_b2_parse_rate", 0.0),
                metrics.get("eval_b2_target_colour_acc", 0.0),
                metrics.get("eval_b2_drill_acc", 0.0),
                metrics.get("eval_b2_defect_type_acc", 0.0),
            )
        else:
            suffix = ", colour-constrained" if self.constrain_target_colour else ""
            logger.info(
                "b2 localization eval (n=%s, no defect-type%s): strict=%.4f parse=%.4f colour=%.4f drill=%.4f",
                int(metrics.get("eval_b2_samples", 0)),
                suffix,
                metrics.get("eval_b2_strict_acc", 0.0),
                metrics.get("eval_b2_parse_rate", 0.0),
                metrics.get("eval_b2_target_colour_acc", 0.0),
                metrics.get("eval_b2_drill_acc", 0.0),
            )
        return metrics

    def on_evaluate(self, args, state, control, metrics=None, **kwargs) -> None:
        trainer = kwargs.get("trainer") or self._trainer
        if trainer is None:
            logger.warning("B2LocalizationEvalCallback: 无 trainer，跳过")
            return
        if not getattr(trainer, "is_world_process_zero", lambda: True)():
            return
        try:
            extra = self._run_eval(trainer)
        except Exception:
            logger.exception("b2 localization eval 失败")
            if metrics is not None:
                metrics.setdefault("eval_b2_strict_acc", 0.0)
                metrics.setdefault("eval_b2_samples", 0.0)
            return
        if metrics is not None and extra:
            metrics.update(extra)
