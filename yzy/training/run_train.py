from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
from peft import get_peft_model
from transformers import AutoProcessor, EarlyStoppingCallback, Qwen2_5_VLForConditionalGeneration

from ..common.config_loader import env_flag, load_run_config
from ..data.jsonl_dataset import load_chat_jsonl
from ..data.parquet_b2_localization import (
    b2_omit_defect_type,
    build_b2_iterable_dataset,
    count_b2_rows_weighted,
    default_format_doc_for_mode,
    iter_b2_parquet_rows,
    row_to_messages_b2_localization,
)
from ..data.parquet_b3_repair import (
    build_b3_iterable_dataset,
    default_format_doc_for_mode as default_b3_format_doc_for_mode,
    iter_b3_parquet_rows,
    row_to_messages_b3_repair,
)
from ..data.parquet_html_repair import (
    DEFAULT_USER_PROMPT,
    DEFAULT_USER_PROMPT_LINE_FIX,
    FIX_PLAN_FORMAT_DOC,
    build_iterable_dataset,
    compute_max_steps,
    count_parquet_rows,
    discover_parquet_files,
    format_fix_plan,
    iter_parquet_rows,
    row_to_messages,
    row_to_messages_line_fix,
)
from .b2_localization_eval_callback import B2LocalizationEvalCallback
from .b3_repair_eval_callback import B3RepairEvalCallback
from .eval_checkpoint_callback import SaveTopKEvalCheckpoints
from .line_fix_strict_eval_callback import LineFixStrictEvalCallback
from .lora_defaults import build_lora_config
from .qwen25_vl_collate import _extract_pil_list, make_qwen25_vl_collate_fn
from .qwen_vl_messages import inject_images_into_messages, resolve_message_images_inplace

logger = logging.getLogger(__name__)


def _require_trl():
    try:
        from trl import SFTConfig, SFTTrainer  # noqa: WPS433
    except ImportError as e:  # pragma: no cover
        msg = (
            "缺少依赖 `trl`。请在 yzy_lora 环境中执行：\n"
            "  pip install trl accelerate transformers peft datasets sentencepiece pillow\n"
        )
        raise RuntimeError(msg) from e
    return SFTConfig, SFTTrainer


def _world_size() -> int:
    return max(1, int(os.environ.get("WORLD_SIZE", "1")))


def _normalize_report_to(cfg: dict) -> list[str] | str:
    rep = cfg.get("report_to", "none")
    if isinstance(rep, list):
        return [str(x).strip().lower() for x in rep if str(x).strip()]
    if isinstance(rep, str):
        r = rep.strip().lower()
        if r == "all":
            return ["tensorboard", "wandb"]
        if r in {"wandb", "tensorboard"}:
            return [r]
        return r
    return "none"


def _uses_wandb(rep: list[str] | str) -> bool:
    if isinstance(rep, list):
        return any(x == "wandb" for x in rep)
    return isinstance(rep, str) and rep.strip().lower() == "wandb"


def _apply_wandb_env(cfg: dict) -> None:
    """在创建 Trainer 前设置 WANDB_*，便于 HF 集成上报。"""
    rep = _normalize_report_to(cfg)
    if not _uses_wandb(rep):
        return
    proj = cfg.get("wandb_project") or cfg.get("run_name") or "yzy-lora"
    os.environ.setdefault("WANDB_PROJECT", str(proj))
    ent = cfg.get("wandb_entity") or cfg.get("wandb_team")
    if ent:
        os.environ.setdefault("WANDB_ENTITY", str(ent))
    group = cfg.get("wandb_group")
    if group:
        os.environ.setdefault("WANDB_RUN_GROUP", str(group))
    tags = cfg.get("wandb_tags")
    if isinstance(tags, list) and tags:
        os.environ.setdefault("WANDB_TAGS", ",".join(str(t) for t in tags))
    run_name = cfg.get("wandb_run_name") or cfg.get("run_name")
    if run_name:
        os.environ.setdefault("WANDB_NAME", str(run_name))
    mode = str(cfg.get("wandb_mode", "online")).strip().lower()
    if mode in {"online", "offline", "disabled"}:
        os.environ.setdefault("WANDB_MODE", mode)
    if not os.environ.get("WANDB_API_KEY"):
        logger.warning(
            "已启用 wandb，但未检测到 WANDB_API_KEY；请先在该环境执行一次 `wandb login`，"
            "或导出密钥：export WANDB_API_KEY=... 。"
        )


def _prepare_messages_for_template(sample: dict) -> list:
    paths = sample.get("images") or []
    msgs = sample["messages"]
    if paths:
        return inject_images_into_messages(msgs, [str(p) for p in paths])
    return resolve_message_images_inplace(msgs)


def _optional_int_cfg(cfg: dict, key: str) -> int | None:
    v = cfg.get(key)
    if v is None or str(v).strip() == "":
        return None
    return int(v)


def _is_b2_format(cfg: dict) -> bool:
    fmt = str(cfg.get("data_format", "jsonl")).lower()
    return fmt in {"parquet_b2_localization", "b2_localization", "parquet_b2", "b2"}


def _is_b3_format(cfg: dict) -> bool:
    fmt = str(cfg.get("data_format", "jsonl")).lower()
    return fmt in {"parquet_b3_repair", "b3_repair", "parquet_b3", "b3"}


def _parquet_task(cfg: dict) -> str:
    fmt = str(cfg.get("data_format", "jsonl")).lower()
    if _is_b2_format(cfg):
        return "b2_localization"
    if _is_b3_format(cfg):
        return "b3_repair"
    if fmt in {"parquet_line_fix", "line_fix", "parquet_fix_plan"}:
        return "line_fix"
    if fmt in {"parquet_html_repair", "parquet", "full_html"}:
        return "full_html"
    return "full_html"


def _b2_prompt_mode(cfg: dict) -> str:
    mode = str(cfg.get("b2_prompt_mode", "vision_only")).strip().lower()
    if mode not in {"vision_only", "full", "vision_only_no_type"}:
        raise ValueError(
            f"b2_prompt_mode 须为 vision_only、vision_only_no_type 或 full，当前: {mode!r}"
        )
    return mode


def _b3_prompt_mode(cfg: dict) -> str:
    mode = str(cfg.get("b3_prompt_mode", "vision_only")).strip().lower()
    if mode not in {"vision_only", "with_type", "full"}:
        raise ValueError(
            f"b3_prompt_mode 须为 vision_only、with_type 或 full，当前: {mode!r}"
        )
    return mode


def _parquet_truncation_kwargs(cfg: dict, task: str) -> dict[str, int | None]:
    """用户侧 HTML 截断；line_fix 任务默认不截 html_bug（避免行号错位）。"""
    tu = _optional_int_cfg(cfg, "truncate_user_html_chars")
    ta = _optional_int_cfg(cfg, "truncate_assistant_html_chars")
    if task == "line_fix":
        if ta is not None:
            logger.warning("line_fix 任务忽略 truncate_assistant_html_chars（标签为短修复方案）")
        return {"truncate_html_chars": tu, "truncate_assistant_html_chars": None}
    if ta is None:
        ta = tu if tu is not None else 6000
    return {"truncate_html_chars": tu, "truncate_assistant_html_chars": ta}


def _parquet_user_prompt(cfg: dict, task: str) -> str:
    if task == "line_fix":
        custom = cfg.get("user_prompt_template")
        if custom and str(custom).strip():
            return str(custom)
        return DEFAULT_USER_PROMPT_LINE_FIX
    return str(cfg.get("user_prompt_template", DEFAULT_USER_PROMPT))


def _load_train_dataset(cfg: dict):
    fmt = str(cfg.get("data_format", "jsonl")).lower()
    if _is_b2_format(cfg):
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("b2 任务须配置 parquet_train_glob")
        mode = _b2_prompt_mode(cfg)
        custom = cfg.get("user_prompt_template")
        custom = str(custom).strip() if custom else None
        doc = cfg.get("b2_format_doc") or cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        oversample = cfg.get("b2_oversample")
        oversample = oversample if isinstance(oversample, dict) and oversample else None
        ds, files = build_b2_iterable_dataset(
            glob_pat,
            prompt_mode=mode,  # type: ignore[arg-type]
            user_prompt_template=custom,
            format_doc=doc or default_format_doc_for_mode(mode),
            b2_oversample=oversample,
        )
        if oversample:
            total = count_b2_rows_weighted(files, oversample)
            logger.info(
                "b2_localization 训练集: %s 文件, 原始 %s 行, 过采样后约 %s 行, prompt_mode=%s",
                len(files),
                count_parquet_rows(files),
                total,
                mode,
            )
        else:
            total = count_parquet_rows(files)
            logger.info("b2_localization 训练集: %s 文件, %s 行, prompt_mode=%s", len(files), total, mode)
        return ds, {"kind": "iterable", "total_rows": total, "files": files}
    if _is_b3_format(cfg):
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("b3 任务须配置 parquet_train_glob")
        mode = _b3_prompt_mode(cfg)
        custom = cfg.get("user_prompt_template")
        custom = str(custom).strip() if custom else None
        doc = cfg.get("b3_format_doc") or cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        ds, files = build_b3_iterable_dataset(
            glob_pat,
            prompt_mode=mode,  # type: ignore[arg-type]
            user_prompt_template=custom,
            format_doc=doc or default_b3_format_doc_for_mode(mode),
        )
        total = count_parquet_rows(files)
        logger.info("b3_repair 训练集: %s 文件, %s 行, prompt_mode=%s", len(files), total, mode)
        return ds, {"kind": "iterable", "total_rows": total, "files": files}
    if fmt in {"parquet_html_repair", "parquet", "parquet_line_fix", "line_fix", "parquet_fix_plan"}:
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("data_format 为 parquet 时必须配置 parquet_train_glob（glob 指向 train 下 parquet）。")
        task = _parquet_task(cfg)
        tmpl = _parquet_user_prompt(cfg, task)
        kw = _parquet_truncation_kwargs(cfg, task)
        doc = cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        skip_overlong = bool(cfg.get("skip_overlong_samples", False))
        max_seq = int(cfg["max_seq_length"]) if cfg.get("max_seq_length") is not None else None
        img_px = int(cfg["image_max_pixels"]) if cfg.get("image_max_pixels") is not None else None
        ds, files = build_iterable_dataset(
            glob_pat,
            user_prompt_template=tmpl,
            truncate_html_chars=kw["truncate_html_chars"],
            truncate_assistant_html_chars=kw["truncate_assistant_html_chars"],
            task=task,  # type: ignore[arg-type]
            fix_plan_format_doc=doc or FIX_PLAN_FORMAT_DOC,
            max_seq_length=max_seq,
            skip_overlong_samples=skip_overlong,
            image_max_pixels=img_px,
        )
        total = count_parquet_rows(files)
        return ds, {"kind": "iterable", "total_rows": total, "files": files}
    data_path = Path(cfg["data_path"])
    if not data_path.is_file():
        raise FileNotFoundError(f"data_path 不是文件: {data_path}")
    ds = load_chat_jsonl(data_path)
    return ds, {"kind": "map", "total_rows": len(ds)}


def _apply_processor_memory_limits(processor, cfg: dict) -> None:
    """降低视觉 token / 分辨率，缓解 24G 显存上的 OOM。"""
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    size = getattr(ip, "size", None)
    if size is None:
        return
    # transformers 新版里 Qwen2-VL 的 size 多为 SizeDict，不是 dict；原先 isinstance(dict) 会直接跳过导致配置永不生效。
    mx = cfg.get("image_max_pixels")
    if mx is not None:
        mx = int(mx)
        if isinstance(size, dict):
            size["longest_edge"] = mx
        elif hasattr(size, "longest_edge"):
            setattr(size, "longest_edge", mx)
        else:
            logger.warning("image_processor.size 类型未识别，跳过 image_max_pixels: %s", type(size))
            return
        logger.info("image_processor: max_pixels(longest_edge)=%s", mx)
    mn = cfg.get("image_min_pixels")
    if mn is not None:
        mn = int(mn)
        if isinstance(size, dict):
            size["shortest_edge"] = mn
        elif hasattr(size, "shortest_edge"):
            setattr(size, "shortest_edge", mn)
        else:
            logger.warning("image_processor.size 类型未识别，跳过 image_min_pixels")
            return
        logger.info("image_processor: min_pixels(shortest_edge)=%s", mn)


def _check_cuda_for_training() -> None:
    """5090 (sm_120) 需要较新 PyTorch；旧 cu124 会在 QLoRA/GPU 算子上直接失败。"""
    if not torch.cuda.is_available():
        return
    try:
        cap = torch.cuda.get_device_capability(0)
        major = cap[0] if cap else 0
    except Exception:
        return
    if major < 12:
        return
    tv = torch.__version__
    cuda_built = getattr(torch.version, "cuda", None) or ""
    if "2.5" in tv.split("+")[0] or (cuda_built and cuda_built.startswith("12.4")):
        raise RuntimeError(
            f"检测到 GPU 计算能力 sm_{major}{cap[1]}（如 RTX 5090），但当前 PyTorch={tv} "
            f"(CUDA build {cuda_built}) 不支持该显卡。\n"
            "请先升级 PyTorch，再开训：\n"
            "  cd ~/yzy/lora_a && bash install_pytorch_5090.sh\n"
            "或手动：\n"
            "  pip install -U torch==2.7.1 torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu128\n"
            "升级后若 QLoRA 仍失败，可在 config.json 设 use_qlora=false（5090 32GB 可试 bf16 LoRA）。"
        )


def _load_qwen25_vl_model(model_path: str, cfg: dict, dtype: torch.dtype):
    """全精度 bf16 或 QLoRA 4bit 基座。"""
    attn = str(cfg.get("attn_implementation", "sdpa"))
    if bool(cfg.get("use_qlora", False)):
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as e:
            raise RuntimeError("use_qlora=true 时需要: pip install bitsandbytes") from e
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=bool(cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_quant_type=str(cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=compute_dtype,
        )
        gckw = cfg.get("gradient_checkpointing_kwargs")
        if not isinstance(gckw, dict):
            gckw = {"use_reentrant": False}
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map={"": 0},
            trust_remote_code=True,
            attn_implementation=attn,
            low_cpu_mem_usage=True,
        )
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs=gckw,
        )
        logger.info("QLoRA：4bit 基座 + kbit 训练准备已完成（device_map=GPU0）")
        return model

    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        attn_implementation=attn,
        low_cpu_mem_usage=True,
    )


def _load_eval_dataset(cfg: dict):
    fmt = str(cfg.get("data_format", "jsonl")).lower()
    if _is_b2_format(cfg):
        glob_pat = cfg.get("parquet_eval_glob")
        if not glob_pat:
            return None
        mode = _b2_prompt_mode(cfg)
        custom = cfg.get("user_prompt_template")
        custom = str(custom).strip() if custom else None
        doc = cfg.get("b2_format_doc") or cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        ds, _files = build_b2_iterable_dataset(
            glob_pat,
            prompt_mode=mode,  # type: ignore[arg-type]
            user_prompt_template=custom,
            format_doc=doc or default_format_doc_for_mode(mode),
        )
        max_eval = cfg.get("max_eval_samples")
        if max_eval is not None:
            ds = ds.take(int(max_eval))
        return ds
    if _is_b3_format(cfg):
        glob_pat = cfg.get("parquet_eval_glob")
        if not glob_pat:
            return None
        mode = _b3_prompt_mode(cfg)
        custom = cfg.get("user_prompt_template")
        custom = str(custom).strip() if custom else None
        doc = cfg.get("b3_format_doc") or cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        ds, _files = build_b3_iterable_dataset(
            glob_pat,
            prompt_mode=mode,  # type: ignore[arg-type]
            user_prompt_template=custom,
            format_doc=doc or default_b3_format_doc_for_mode(mode),
        )
        max_eval = cfg.get("max_eval_samples")
        if max_eval is not None:
            ds = ds.take(int(max_eval))
        return ds
    if fmt in {"parquet_html_repair", "parquet", "parquet_line_fix", "line_fix", "parquet_fix_plan"}:
        glob_pat = cfg.get("parquet_eval_glob")
        if not glob_pat:
            return None
        task = _parquet_task(cfg)
        tmpl = _parquet_user_prompt(cfg, task)
        kw = _parquet_truncation_kwargs(cfg, task)
        doc = cfg.get("fix_plan_format_doc")
        doc = str(doc).strip() if doc else None
        skip_overlong = bool(cfg.get("skip_overlong_samples", False))
        max_seq = int(cfg["max_seq_length"]) if cfg.get("max_seq_length") is not None else None
        img_px = int(cfg["image_max_pixels"]) if cfg.get("image_max_pixels") is not None else None
        ds, _files = build_iterable_dataset(
            glob_pat,
            user_prompt_template=tmpl,
            truncate_html_chars=kw["truncate_html_chars"],
            truncate_assistant_html_chars=kw["truncate_assistant_html_chars"],
            task=task,  # type: ignore[arg-type]
            fix_plan_format_doc=doc or FIX_PLAN_FORMAT_DOC,
            max_seq_length=max_seq,
            skip_overlong_samples=skip_overlong,
            image_max_pixels=img_px,
        )
        max_eval = cfg.get("max_eval_samples")
        if max_eval is not None:
            ds = ds.take(int(max_eval))
        return ds
    ep = cfg.get("eval_data_path")
    if ep and Path(ep).is_file():
        return load_chat_jsonl(ep)
    return None


def run_training(cfg: dict) -> None:
    SFTConfig, SFTTrainer = _require_trl()

    rep_norm = _normalize_report_to(cfg)
    _apply_wandb_env(cfg)

    model_path = cfg["base_model_path"]
    train_ds, meta = _load_train_dataset(cfg)
    if meta["kind"] == "map" and meta["total_rows"] == 0:
        raise ValueError("训练集为空，请检查 JSONL。")

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        tok.padding_side = "right"
    _apply_processor_memory_limits(processor, cfg)

    dtype = torch.bfloat16 if bool(cfg.get("bf16", True)) else torch.float32
    _check_cuda_for_training()
    model = _load_qwen25_vl_model(model_path, cfg, dtype)

    if bool(cfg.get("gradient_checkpointing", True)) and not bool(cfg.get("use_qlora", False)):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    init_lora = cfg.get("lora_adapter_init_path")
    if init_lora is not None and str(init_lora).strip():
        from peft import PeftModel

        ap = Path(str(init_lora).strip())
        if not ap.is_dir():
            raise FileNotFoundError(f"lora_adapter_init_path 目录不存在: {ap}")
        model = PeftModel.from_pretrained(model, str(ap.resolve()))
        logger.info("已从已有 LoRA 权重初始化: %s", ap)
    else:
        model = get_peft_model(model, build_lora_config(cfg))

    out_dir = cfg["output_dir"]
    use_line_fix_weighted = _parquet_task(cfg) == "line_fix" and bool(
        cfg.get("enable_line_fix_weighted_loss", False)
    )
    use_b2_weighted = _parquet_task(cfg) == "b2_localization" and bool(
        cfg.get("enable_b2_weighted_loss", False)
    )
    use_b3_weighted = _parquet_task(cfg) == "b3_repair" and bool(
        cfg.get("enable_b3_weighted_loss", False)
    )
    collate_fn = make_qwen25_vl_collate_fn(
        processor,
        loss_mode=str(cfg.get("loss_mode", "assistant_only")),
        max_seq_length=int(cfg["max_seq_length"]) if cfg.get("max_seq_length") is not None else None,
        line_fix_weighted_loss=use_line_fix_weighted,
        line_fix_loss_weights=cfg.get("line_fix_loss_weights"),
        b2_weighted_loss=use_b2_weighted,
        b2_loss_weights=cfg.get("b2_loss_weights"),
        b3_weighted_loss=use_b3_weighted,
        b3_loss_weights=cfg.get("b3_loss_weights"),
    )

    num_epochs = float(cfg.get("num_train_epochs", 3))
    bsz = int(cfg.get("per_device_train_batch_size", 1))
    gas = int(cfg.get("gradient_accumulation_steps", 8))
    ws = _world_size()

    # chunked_nll：TRL 对基座 forward 打补丁，按 token 块算 CE，避免 transformers 里
    # ForCausalLMLoss 的 logits.float() 在长序列上再占一份 fp32 显存（24G 卡上常见 OOM 点）。
    loss_type = str(cfg.get("loss_type", "chunked_nll")).strip().lower()
    if (use_line_fix_weighted or use_b2_weighted or use_b3_weighted) and loss_type != "chunked_nll":
        logger.warning("加权 loss 需要 loss_type=chunked_nll，已自动使用 chunked_nll")
        loss_type = "chunked_nll"
    if loss_type not in {"nll", "chunked_nll", "dft"}:
        raise ValueError(f"不支持的 loss_type: {loss_type}（支持 nll / chunked_nll / dft）")

    sft_kw: dict = dict(
        output_dir=out_dir,
        per_device_train_batch_size=bsz,
        gradient_accumulation_steps=gas,
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 200)),
        save_total_limit=int(cfg.get("save_total_limit", 3)),
        bf16=bool(cfg.get("bf16", True)),
        fp16=bool(cfg.get("fp16", False)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        max_length=int(cfg.get("max_seq_length", 2048)),
        report_to=rep_norm if isinstance(rep_norm, list) else rep_norm,
        run_name=str(cfg.get("run_name", "run")),
        seed=int(cfg.get("seed", 42)),
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        loss_type=loss_type,
    )
    log_dir = cfg.get("logging_dir")
    if log_dir:
        sft_kw["logging_dir"] = str(Path(log_dir))

    if meta["kind"] == "iterable":
        total = int(meta["total_rows"])
        max_steps = compute_max_steps(
            total_rows=total,
            num_epochs=num_epochs,
            per_device_train_batch_size=bsz,
            gradient_accumulation_steps=gas,
            world_size=ws,
        )
        sft_kw["max_steps"] = int(cfg.get("max_steps_override") or max_steps)
        sft_kw["num_train_epochs"] = 1.0
        logger.info("IterableDataset：total_rows=%s max_steps=%s world_size=%s", total, sft_kw["max_steps"], ws)
    else:
        sft_kw["num_train_epochs"] = num_epochs

    eval_ds = _load_eval_dataset(cfg)
    callbacks: list = []
    if eval_ds is not None:
        sft_kw["eval_strategy"] = str(cfg.get("eval_strategy", "steps"))
        sft_kw["eval_steps"] = int(cfg.get("eval_steps", 500))
        sft_kw["per_device_eval_batch_size"] = int(cfg.get("per_device_eval_batch_size", 1))
        metric = str(cfg.get("metric_for_best_model", "eval_loss"))
        sft_kw["metric_for_best_model"] = metric
        sft_kw["greater_is_better"] = bool(cfg.get("greater_is_better", False))
        sft_kw["load_best_model_at_end"] = bool(cfg.get("load_best_model_at_end", True))
        if _parquet_task(cfg) == "b2_localization" and bool(cfg.get("enable_b2_localization_eval", True)):
            b2_n = int(cfg.get("max_b2_eval_samples", 200))
            include_defect_type = not b2_omit_defect_type(_b2_prompt_mode(cfg))
            colour_constraint = bool(cfg.get("b2_constrain_target_colour", False))
            callbacks.append(
                B2LocalizationEvalCallback(
                    max_samples=b2_n,
                    max_new_tokens=int(cfg.get("b2_eval_max_new_tokens", 256)),
                    image_max_pixels=_optional_int_cfg(cfg, "image_max_pixels"),
                    include_defect_type=include_defect_type,
                    constrain_target_colour=colour_constraint,
                )
            )
            logger.info(
                "已启用 b2 localization eval（max_samples=%s%s）",
                b2_n,
                "，target-colour 词表约束" if colour_constraint else "",
            )
        if _parquet_task(cfg) == "b3_repair" and bool(cfg.get("enable_b3_repair_eval", True)):
            b3_n = int(cfg.get("max_b3_eval_samples", 200))
            prop_constraint = bool(cfg.get("b3_constrain_property", False))
            callbacks.append(
                B3RepairEvalCallback(
                    max_samples=b3_n,
                    max_new_tokens=int(cfg.get("b3_eval_max_new_tokens", 192)),
                    image_max_pixels=_optional_int_cfg(cfg, "image_max_pixels"),
                    constrain_property=prop_constraint,
                )
            )
            logger.info(
                "已启用 b3 repair eval（max_samples=%s%s）",
                b3_n,
                "，property 词表约束" if prop_constraint else "",
            )
        # strict 必须先于 Top-K / 早停，否则 metrics 里还没有 eval_strict_acc
        if _parquet_task(cfg) == "line_fix" and bool(cfg.get("enable_line_fix_strict_eval", True)):
            strict_n = int(cfg.get("max_strict_eval_samples", 100))
            callbacks.append(
                LineFixStrictEvalCallback(
                    max_samples=strict_n,
                    max_new_tokens=int(cfg.get("strict_eval_max_new_tokens", 512)),
                    image_max_pixels=_optional_int_cfg(cfg, "image_max_pixels"),
                )
            )
            logger.info("已启用 line_fix strict eval（max_samples=%s）", strict_n)
        patience = cfg.get("early_stopping_patience")
        if patience is not None and int(patience) > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=int(patience),
                    early_stopping_threshold=float(cfg.get("early_stopping_threshold", 0.0)),
                )
            )
            logger.info(
                "已启用早停：patience=%s threshold=%s（metric=%s）",
                patience,
                cfg.get("early_stopping_threshold", 0.0),
                metric,
            )
        top_k = int(cfg.get("save_top_k_eval", 2))
        if top_k > 0:
            callbacks.append(
                SaveTopKEvalCheckpoints(
                    out_dir,
                    k=top_k,
                    metric=metric,
                    greater_is_better=bool(cfg.get("greater_is_better", False)),
                    processor=processor,
                )
            )
            logger.info("已启用 eval Top-%s 留存（metric=%s）", top_k, metric)

    sft_args = SFTConfig(**sft_kw)

    trainer_kw: dict = dict(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        processing_class=processor,
        data_collator=collate_fn,
        callbacks=callbacks,
    )
    if eval_ds is not None:
        trainer_kw["eval_dataset"] = eval_ds

    trainer = SFTTrainer(**trainer_kw)
    if use_line_fix_weighted or use_b2_weighted:
        from .chunked_weighted_ce import apply_weighted_chunked_ce_patch

        apply_weighted_chunked_ce_patch(trainer.model, is_vlm=True)
        if use_line_fix_weighted:
            logger.info(
                "已启用 line_fix 加权训练 loss（weights=%s）",
                cfg.get("line_fix_loss_weights") or "default",
            )
        if use_b2_weighted:
            logger.info(
                "已启用 b2 加权训练 loss（weights=%s）",
                cfg.get("b2_loss_weights") or "default",
            )
    for cb in callbacks:
        if hasattr(cb, "_trainer"):
            cb._trainer = trainer
    resume = cfg.get("resume_from_checkpoint")
    resume_path: str | None = None
    if resume is not None and str(resume).strip():
        rp = Path(str(resume).strip())
        if not rp.is_absolute():
            rp = Path(out_dir) / rp
        if not rp.is_dir():
            raise FileNotFoundError(f"resume_from_checkpoint 目录不存在: {rp}")
        resume_path = str(rp)
        logger.info("从 checkpoint 续训: %s", resume_path)
    trainer.train(resume_from_checkpoint=resume_path)
    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir)


def dry_run(cfg: dict) -> None:
    model_path = cfg["base_model_path"]
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    fmt = str(cfg.get("data_format", "jsonl")).lower()

    parquet_msgs: list | None = None
    label_preview = ""
    task = ""
    files: list[Path] = []

    if _is_b2_format(cfg):
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("b2 模式需要 parquet_train_glob")
        files = discover_parquet_files(glob_pat)
        row = next(iter(iter_b2_parquet_rows(files[:1])))
        mode = _b2_prompt_mode(cfg)
        parquet_msgs = row_to_messages_b2_localization(
            image_refer_png=row["image_refer"],
            image_outline_png=row["image_outline"],
            gt_xml=row["gt_xml"],
            prompt_mode=mode,  # type: ignore[arg-type]
            depth=row.get("depth"),
            parent_selector=row.get("parent_selector"),
            colour_map=row.get("colour_map"),
        )
        label_preview = parquet_msgs[-1]["content"]
        task = "b2_localization"
    elif _is_b3_format(cfg):
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("b3 模式需要 parquet_train_glob")
        files = discover_parquet_files(glob_pat)
        row = next(iter(iter_b3_parquet_rows(files[:1])))
        mode = _b3_prompt_mode(cfg)
        parquet_msgs = row_to_messages_b3_repair(
            image_bug_png=row["image_bug"],
            image_fine_png=row["image_fine"],
            gt_repair_xml=row["gt_repair_xml"],
            prompt_mode=mode,  # type: ignore[arg-type]
            css_snippet=row.get("css_snippet", ""),
            defect_type=row.get("defect_type") if mode in {"with_type", "full"} else None,
            selector=row.get("selector") if mode == "full" else None,
            propagation=row.get("propagation") if mode == "full" else None,
        )
        label_preview = parquet_msgs[-1]["content"]
        task = "b3_repair"
    elif fmt in {"parquet_html_repair", "parquet", "parquet_line_fix", "line_fix", "parquet_fix_plan"}:
        glob_pat = cfg.get("parquet_train_glob")
        if not glob_pat:
            raise ValueError("parquet 模式需要 parquet_train_glob")
        task = _parquet_task(cfg)
        files = discover_parquet_files(glob_pat)
        tmpl = _parquet_user_prompt(cfg, task)
        kw = _parquet_truncation_kwargs(cfg, task)
        row = next(iter(iter_parquet_rows(files[:1], task=task)))  # type: ignore[arg-type]
        if task == "line_fix":
            parquet_msgs = row_to_messages_line_fix(
                html_bug=row["html_bug"],
                image_bug_png=row["image_bug"],
                image_fine_png=row["image_fine"],
                line_num=row["line_num"],
                line_fix=row["line_fix"],
                type_=row["type"],
                user_prompt_template=tmpl,
                truncate_html_chars=kw["truncate_html_chars"],
            )
            label_preview = format_fix_plan(
                type_=row["type"], line_num=row["line_num"], line_fix=row["line_fix"]
            )
        else:
            parquet_msgs = row_to_messages(
                html_bug=row["html_bug"],
                html_fine=row["html_fine"],
                image_bug_png=row["image_bug"],
                image_fine_png=row["image_fine"],
                user_prompt_template=tmpl,
                truncate_html_chars=kw["truncate_html_chars"],
                truncate_assistant_html_chars=kw["truncate_assistant_html_chars"],
            )
            label_preview = parquet_msgs[-1]["content"]

    if parquet_msgs is not None:
        msgs2 = resolve_message_images_inplace(parquet_msgs)
        text = processor.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=False)
        _apply_processor_memory_limits(processor, cfg)
        pils = _extract_pil_list(msgs2)
        enc = processor(
            text=[str(text).strip()],
            images=[pils],
            return_tensors="pt",
            padding=True,
        )
        tok_len = int(enc["input_ids"].shape[1])
        total = count_parquet_rows(files)
        print(f"dry_run OK (parquet task={task}，流式、不另存图)")
        print("  parquet files:", len(files), "total_rows:", total)
        print("  loss_mode:", str(cfg.get("loss_mode", "assistant_only")))
        print("  first chat_template_len_chars:", len(str(text)))
        print("  first_assistant_label_preview:")
        print(label_preview[:500] + ("..." if len(str(label_preview)) > 500 else ""))
        print("  image_processor.size (after limits):", getattr(processor.image_processor, "size", None))
        print("  first_sample_processor_input_ids_len:", tok_len, "(compare to max_seq_length in config)")
        if task == "b2_localization":
            print("  b2_prompt_mode:", _b2_prompt_mode(cfg))
        if task == "b3_repair":
            print("  b3_prompt_mode:", _b3_prompt_mode(cfg))
            print("  b3_constrain_property:", bool(cfg.get("b3_constrain_property", False)))
        print("  lora:", build_lora_config(cfg))
        return

    data_path = Path(cfg.get("data_path", ""))
    if not data_path.is_file():
        raise FileNotFoundError(f"data_path 不是文件: {data_path}")
    ds = load_chat_jsonl(data_path)
    sample = ds[0]
    msgs2 = _prepare_messages_for_template(sample)
    text = processor.apply_chat_template(
        msgs2,
        tokenize=False,
        add_generation_prompt=False,
    )
    print("dry_run OK (jsonl)")
    print("  loss_mode:", str(cfg.get("loss_mode", "assistant_only")))
    print("  base_model_path:", model_path)
    print("  data_path:", str(data_path))
    print("  num_rows:", len(ds))
    print("  first_prompt_len_chars:", len(str(text)))
    print("  lora:", build_lora_config(cfg))


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="YZY LoRA training (Qwen2.5-VL + TRL SFT)")
    parser.add_argument("--config", type=str, required=True, help="JSON 配置文件路径")
    parser.add_argument("--dry_run", action="store_true", help="只校验配置/数据/模板，不加载大模型权重")
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="checkpoint 目录名或绝对路径（相对 output_dir），从该点续训",
    )
    args = parser.parse_args(argv)

    cfg = load_run_config(args.config)
    if args.resume_from_checkpoint:
        cfg["resume_from_checkpoint"] = args.resume_from_checkpoint
    if args.dry_run or env_flag("YZY_DRY_RUN"):
        dry_run(cfg)
        return 0

    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
