# VisualFix 课程期末报告（LaTeX）

路径：`/root/yzy/docs/course_report/`（主文件 `main.tex`）

## 编译器要求

本模板使用 **XeLaTeX**（`%!TeX program = xelatex`）+ **BibTeX**，需要中文支持（`ctex` / `SYSUReport.cls`）。

---

## 方案一：本地编译（推荐）

AutoDL 默认**没有**安装 TeX。你本机已有 XeLaTeX 时，用本地编译最省事。

### 1. 把目录同步到本机

任选一种：

```powershell
# 从 bj-B2（4090D，端口以控制台为准）拉回整份报告目录
scp -P 29593 -r root@connect.bjb2.seetacloud.com:/root/yzy/docs/course_report D:\人工神经网络大作业\VisualFix_report
```

或在 Cursor 里打开远程 `docs/course_report`，保存后本地已有副本。

### 2. 在本机 PowerShell / CMD 编译

```powershell
cd D:\人工神经网络大作业\VisualFix_report
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

产物：`main.pdf`。改 `.tex` 后重复上述四步即可。

### 3. 可选：把 PDF 传回服务器

```powershell
scp -P 29593 main.pdf root@connect.bjb2.seetacloud.com:/root/yzy/docs/course_report/
```

---

## 方案二：在 AutoDL 服务器上安装 TeX 后编译

当前两台实例上 **`xelatex` 均未预装**。若坚持在服务器出 PDF，需先装套件（约 **1–3 GB** 磁盘，首次 `apt install` 数分钟）。

SSH 登录后执行（**系统盘** `/` 空间要够，数据盘 `/root/autodl-tmp` 放不动 apt 包）：

```bash
apt update
apt install -y \
  texlive-xetex \
  texlive-lang-chinese \
  texlive-bibtex-extra \
  texlive-fonts-recommended \
  fonts-noto-cjk

cd /root/yzy/docs/course_report
chmod +x compile.sh
./compile.sh
```

或手动：

```bash
cd /root/yzy/docs/course_report
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

**注意：**

- 5090（bjb1）与 4090D（bjb2）是**不同机器**，在哪台装了 TeX 就在哪台编译；另一台要编译需再装一遍，或只在一台装、用 `scp` 传 `main.pdf`。
- 关机不保存系统盘时，重装实例后 TeX 可能消失，需重装或继续用本地编译。

---

## 方案三：在线编译（无需服务器 TeX）

把 `course_report` 文件夹（含 `main.tex`、`SYSUReport.cls`、`reference.bib`、`figures/`）上传到：

- [TeXPage](https://www.texpage.com/)（模板同源，国内较快）
- [Overleaf](https://www.overleaf.com/)

编译器选 **XeLaTeX**，主文件 `main.tex`。

---

## 对比小结

| 方式 | 优点 | 缺点 |
|------|------|------|
| **本地 XeLaTeX** | 已具备环境、改完即编 | 需 scp 同步 tex |
| **服务器 apt 安装** | 与代码同机编辑 | 占磁盘、实例重建可能丢失 |
| **TeXPage / Overleaf** | 免安装 | 需上传、注意中文字体 |

**建议**：正文在 Cursor/服务器上改 `main.tex`，**PDF 用本机 `xelatex` 生成**；提交课程只要最终 `main.pdf`。

---

## 与开题的关系

| 项 | 说明 |
|----|------|
| 版式 | `SYSUReport.cls`，勿用开题 `style/ch_xelatex.tex` |
| 架构图 | 拷入 `figures/` 后在 `main.tex` 中 `\includegraphics` |
| 参考文献 | `reference.bib`（可与开题 `references.bib` 合并） |

## 待补（终稿前）

- [ ] `figures/architecture_a.pdf`、`architecture_b.pdf`
- [ ] GitHub 链接、Demo 视频链接
- [ ] 方案 B 定量结果
