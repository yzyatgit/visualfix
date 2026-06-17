# yx_ablation — L2 Pipeline 消融专用副本

由 `/root/yx` 复制而来，**不修改** 5090 上的原始 `/root/yx`。

## 与原版差异

- `scripts/batch_pipeline_eval.py`：`FinetunedAdapter`（修复 import）
- `backend/.env`：`PYTHON_BIN` 指向 `yzy_lora` conda python
- `finetuned_adapter._build_css_snippet_from_cache`：B3 snippet **不按 defect_type 过滤**，输出目标元素全部 CSS 属性（对齐 L1 B3 输入）

## 运行

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate yzy_lora
cd /root/yx_ablation

# Mock 冒烟
python scripts/batch_pipeline_eval.py --mock --n 3 --k 1 \
  --cases /root/yx/cases/pipeline_eval.jsonl

# C2 Fix Rate@K
python scripts/batch_pipeline_eval.py --n 200 --k 1,5,10 \
  --cases /root/yx/cases/pipeline_eval.jsonl \
  --out-dir /root/autodl-tmp/yzy/outputs/ablation_study
```

完整队列：`bash /root/yzy/scripts/queue_yx_ablation_pipeline.sh`

## 报告对照基准

- **K=1 对照**：L1 联合 strict **19.5%**
- **K≥2**：以实测 Fix Rate@K 曲线为准；\(1-(1-p)^K\) 假定各轮 i.i.d.，Pipeline 中**常不成立**
- **勿作主对照**：独立乘积 \(0.45 \times 0.57\) 及由此外推的 @5≈77%

详见 `docs/PIPELINE.md` §6.1、`/root/yzy/docs/ABLATION_RESULTS.md` §3.3。批跑输出 `fix_rate_theory_vs_actual.json` 含两条曲线。
