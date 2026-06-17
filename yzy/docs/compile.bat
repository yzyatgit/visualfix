@echo off
REM VisualFix 课程报告 — Windows 本地编译（XeLaTeX + BibTeX，共 4 步）
cd /d "%~dp0"

where xelatex >nul 2>&1 || (
  echo [错误] 未找到 xelatex。请安装 TeX Live（含 XeLaTeX 与中文 ctex）。
  exit /b 1
)

findstr /C:"\\begin{subfigure}" main.tex >nul 2>&1 && (
  echo [错误] main.tex 仍是旧版（含 subfigure）。
  echo 请从服务器重新下载整份 course_report，见 SYNC_TO_LOCAL.md
  exit /b 1
)

echo [1/4] xelatex pass 1
xelatex -interaction=nonstopmode main.tex || goto fail
echo [2/4] bibtex
bibtex main || goto fail
echo [3/4] xelatex pass 2
xelatex -interaction=nonstopmode main.tex || goto fail
echo [4/4] xelatex pass 3
xelatex -interaction=nonstopmode main.tex || goto fail

if exist main.pdf (
  echo.
  echo 完成: %cd%\main.pdf
  exit /b 0
)

:fail
echo.
echo 编译未成功，请打开 main.log 查看最后几行错误。
exit /b 1
