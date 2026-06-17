#!/usr/bin/env bash
# VisualFix 期末报告编译脚本（需 XeLaTeX + BibTeX）
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v xelatex >/dev/null 2>&1; then
  echo "错误: 未找到 xelatex。请先安装 TeX，或改在本地 Windows/Mac 编译。"
  echo "  服务器安装示例: apt update && apt install -y texlive-xetex texlive-lang-chinese texlive-bibtex-extra fonts-noto-cjk"
  exit 1
fi

echo "[1/4] xelatex (pass 1)"
xelatex -interaction=nonstopmode main.tex

echo "[2/4] bibtex"
bibtex main || true

echo "[3/4] xelatex (pass 2)"
xelatex -interaction=nonstopmode main.tex

echo "[4/4] xelatex (pass 3)"
xelatex -interaction=nonstopmode main.tex

if [[ -f main.pdf ]]; then
  echo "完成: $(pwd)/main.pdf"
  ls -lh main.pdf
else
  echo "未生成 main.pdf，请查看 main.log"
  exit 1
fi
