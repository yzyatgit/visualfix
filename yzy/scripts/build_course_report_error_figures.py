#!/usr/bin/env python3
"""为课程报告生成 B2/B3 错例配图（双图并排 + 简要标注）。"""

from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import iter_b3_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def _font(size: int = 18):
    for name in (
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_png(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _row_b3(files, idx: int) -> dict:
    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if i == idx:
            return row
    raise IndexError(idx)


def _save_b3_pair(row: dict, out: Path, title: str, subtitle: str) -> None:
    bug = Image.open(BytesIO(row["image_bug"])).convert("RGB")
    fine = Image.open(BytesIO(row["image_fine"])).convert("RGB")
    _save_pair(bug, fine, out, title, subtitle, ("缺陷页 $I_{bug}$", "参考页 $I_{fine}$"))


def _save_pair(
    left: Image.Image,
    right: Image.Image,
    out: Path,
    title: str,
    subtitle: str,
    labels: tuple[str, str],
) -> None:
    target_h = 420
    panels: list[Image.Image] = []
    for img in (left, right):
        w, h = img.size
        scale = target_h / h
        nw = max(1, int(w * scale))
        panels.append(img.resize((nw, target_h), Image.Resampling.LANCZOS))

    gap = 12
    header = 88
    canvas_w = panels[0].width + panels[1].width + gap
    canvas_h = target_h + header
    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font_t = _font(20)
    font_s = _font(15)
    font_l = _font(14)

    draw.text((8, 6), title, fill=(20, 20, 20), font=font_t)
    draw.text((8, 32), subtitle, fill=(60, 60, 60), font=font_s)

    x = 0
    for panel, label in zip(panels, labels):
        canvas.paste(panel, (x, header))
        draw.text((x + 4, header + target_h + 2), label, fill=(80, 80, 80), font=font_l)
        x += panel.width + gap

    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    print("wrote", out)


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else _REPO / "docs/course_report/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    b2_root = Path("/root/autodl-tmp/yzy/outputs/lora_b2_no_type/preview_pack/error_images")
    b2_meta = {
        "sample_00002": (
            "模块2错例：多候选颜色 + 保守 abort",
            "金标 target-colour=blue, drill=child | 预测 none + abort（n_colours=2, propagation=self）",
        ),
        "sample_00012": (
            "模块2错例：双色视觉消歧失败",
            "金标 blue + container | 预测 red + child（色相混淆，n_colours=2）",
        ),
    }
    for folder, (title, sub) in b2_meta.items():
        d = b2_root / folder
        outline = _load_png(d / "outline_raw.png")
        refer = _load_png(d / "refer_raw.png")
        _save_pair(
            outline,
            refer,
            out_dir / f"b2_{folder}.png",
            title,
            sub,
            ("带框层 $I_{outline}$", "参考层 $I_{refer}$"),
        )

    b3_glob = "/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet"
    files = discover_parquet_files(b3_glob)
    rec_path = Path("/root/autodl-tmp/yzy/outputs/lora_b3/error_analysis/step300/records.jsonl")
    by_idx = {json.loads(l)["sample_idx"]: json.loads(l) for l in rec_path.read_text().splitlines()}

    r4 = by_idx[4]
    row4 = _row_b3(files, 4)
    _save_b3_pair(
        row4,
        out_dir / "b3_sample_00004.png",
        "模块3错例：属性对但 new_value 错（old_and_new）",
        f"金标 {r4['gold_property']}: {r4['gold_old_value']} -> {r4['gold_new_value']} | "
        f"预测 new={r4['pred_new_value']}",
    )

    r5 = by_idx[5]
    row5 = _row_b3(files, 5)
    _save_b3_pair(
        row5,
        out_dir / "b3_sample_00005.png",
        "模块3错例：property 混淆",
        f"金标 property={r5['gold_property']} | 预测 {r5['pred_property']}",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
