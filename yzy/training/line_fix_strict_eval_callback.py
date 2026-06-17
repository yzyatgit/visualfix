"""eval 阶段对 line_fix 任务做生成式 strict 评测。"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import TrainerCallback

from .chunked_weighted_ce import hf_forward_for_generation
from .line_fix_metrics import aggregate_strict_metrics, assistant_text_from_messages, compare_fix_plan_text
from .qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

logger = logging.getLogger(__name__)


class LineFixStrictEvalCallback(TrainerCallback):
    """在每次 Trainer.evaluate 之后，额外跑一小批生成并计算 strict_acc。"""

    def __init__(
        self,
        *,
        max_samples: int = 100,
        max_new_tokens: int = 512,
        image_max_pixels: int | None = 196608,
    ) -> None:
        self.max_samples = max(1, int(max_samples))
        self.max_new_tokens = int(max_new_tokens)
        self.image_max_pixels = image_max_pixels
        self._trainer: Any = None

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        tr = kwargs.get("trainer")
        if tr is not None:
            self._trainer = tr

    def _get_trainer(self, **kwargs) -> Any:
        return kwargs.get("trainer") or self._trainer

    @torch.inference_mode()
    def _run_strict_eval(self, trainer: Any) -> dict[str, float]:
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
                self._strict_eval_loop(model, processor, eval_ds, per_sample)
        finally:
            if gc_was_on:
                model.gradient_checkpointing_enable()
            if was_training:
                model.train()

        metrics = aggregate_strict_metrics(per_sample)
        logger.info(
            "line_fix strict eval (n=%s): strict_acc=%.4f parse_rate=%.4f "
            "type=%.4f line_num=%.4f line_fix=%.4f",
            int(metrics.get("eval_strict_samples", 0)),
            metrics.get("eval_strict_acc", 0.0),
            metrics.get("eval_parse_rate", 0.0),
            metrics.get("eval_type_acc", 0.0),
            metrics.get("eval_line_num_acc", 0.0),
            metrics.get("eval_line_fix_acc", 0.0),
        )
        return metrics

    def _strict_eval_loop(
        self,
        model: Any,
        processor: Any,
        eval_ds: Any,
        per_sample: list[dict[str, bool]],
    ) -> None:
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

            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
            pred = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            per_sample.append(compare_fix_plan_text(pred, gold))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs) -> None:
        trainer = self._get_trainer(**kwargs)
        if trainer is None:
            logger.warning("LineFixStrictEvalCallback: 无 trainer，跳过 strict eval")
            return
        if not getattr(trainer, "is_world_process_zero", lambda: True)():
            return
        try:
            extra = self._run_strict_eval(trainer)
        except Exception:
            logger.exception("line_fix strict eval 失败")
            if metrics is not None:
                metrics.setdefault("eval_strict_acc", 0.0)
                metrics.setdefault("eval_strict_samples", 0.0)
            return
        if metrics is not None and extra:
            metrics.update(extra)
