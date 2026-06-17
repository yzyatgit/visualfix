#!/usr/bin/env bash
# 在服务器上打包 course_report，便于 scp 到本地 Windows
set -euo pipefail
cd "$(dirname "$0")"

echo "[pack] compiling..."
bash compile.sh

OUT="/root/yzy/docs/course_report_release.zip"
rm -f "$OUT"

zip -r "$OUT" \
  main.tex SYSUReport.cls reference.bib compile.bat compile.sh README.md SYNC_TO_LOCAL.md \
  main.pdf main.bbl \
  figures/

echo "[pack] done: $OUT"
ls -lh "$OUT"
echo "本地下载示例:"
echo "  scp -P PORT root@HOST:$OUT C:\\Users\\YZY\\Desktop\\"
