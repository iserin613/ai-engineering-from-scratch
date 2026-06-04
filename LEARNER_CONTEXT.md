# Learner Context — AI Engineering from Scratch

> 本文件记录学习者的环境配置和学习进度，供后续 AI agent 快速理解上下文。

---

## 环境配置

### 系统环境
- **操作系统：** Windows 11 + WSL2（Ubuntu）
- **WSL2 用户：** `jordison`
- **工作目录（WSL2）：** `/mnt/e/gitcl/ai-engineering-from-scratch`
- **工作目录（Windows）：** `E:\gitcl\ai-engineering-from-scratch`
- **编辑器：** Cursor（VS Code fork）

### Python 环境
- **虚拟环境路径：** `~/venvs/ai-course`（在 Linux 文件系统，不在 /mnt/e/）
- **Python 版本：** 3.12.13
- **包管理器：** `uv`（不用 `pip`，用 `uv pip install`）
- **激活命令：** `source ~/venvs/ai-course/bin/activate`
- **已安装包：** numpy, matplotlib, jupyter, scikit-learn, pandas, torch (CUDA), datasets, huggingface_hub, openai, tensorboard, tensorboardX, setuptools

### GPU 配置
- **显卡：** NVIDIA GeForce RTX 4060 Laptop GPU
- **显存：** 8.6 GB
- **CUDA 版本：** 12.4
- **PyTorch CUDA 可用：** True

### Git 配置
- **学习分支：** `my-progress`
- **远端：** 需从 PowerShell 操作（WSL2 对 /mnt/e/ 上的 .git 有 chmod 限制）
- **git 操作建议：** 在 Windows PowerShell 里执行，避免 NTFS 权限问题

### 重要注意事项
- **venv 必须建在 Linux 文件系统**（`~/venvs/`），不能建在 `/mnt/e/`，否则 uv 无法硬链接缓存，会重复下载
- **uv 缓存：** `~/.cache/uv/`（在 C 盘 WSL2 虚拟磁盘）
- **Docker 镜像：** 空间占用大（CUDA 基础镜像 4GB+），慎重 build
- **MKL 问题：** 从 `/mnt/e/` 启动 Python 可能报 MKL 错误，已添加 `export MKL_THREADING_LAYER=GNU` 到 `~/.bashrc`
- **Shell 脚本 CRLF：** 课程脚本可能有 Windows 换行符，用 `sed -i 's/\r//' script.sh` 修复
- **HF 数据集名称：** 新版 huggingface_hub 要求 `namespace/name` 格式（如 `stanfordnlp/imdb`，不能只写 `imdb`）
- **Jupyter Kernel：** notebook 需连接 WSL2 Jupyter Server（`jupyter notebook --no-browser --port=8888`），不能用 Windows 侧 Python
- **TensorBoard：** 系统自带版本有 `pkg_resources` 问题，用 `tensorboardX` 替代，或 `python -m ensurepip && python -m pip install setuptools` 修复

---

## 学习进度

### Phase 0 — Setup & Tooling（已完成）

| # | 课程 | 状态 | 备注 |
|---|------|------|------|
| 01 | Dev Environment | ✅ | verify.py 通过 7/7，GPU PASS |
| 02 | Git & Collaboration | ✅ | my-progress 分支已建，概念掌握 |
| 03 | GPU Setup & Cloud | ✅ | CPU 0.684s vs GPU 0.257s，加速 3x |
| 04 | APIs & Keys | ✅ | 概念掌握，OpenAI 账户额度不足 |
| 05 | Jupyter Notebooks | ✅ | test.ipynb 创建，练习完成 |
| 06 | Python Environments | ✅ | venv 隔离理解，pyproject.toml 结构掌握 |
| 07 | Docker for AI | ✅ | Dockerfile 结构理解，未实际 build（磁盘空间考虑） |
| 08 | Editor Setup | ✅ | settings.json 配置，Pylance 内置于 Cursor |
| 09 | Data Management | ✅ | HF 数据集名称需 namespace/name 格式，streaming 练习完成 |
| 10 | Terminal & Shell | ✅ | tmux、alias（CRLF 修复）、管道日志练习完成 |
| 11 | Linux for AI | ✅ | htop 解读、文件权限、apt、tmux 练习完成 |
| 12 | Debugging & Profiling | ✅ | cProfile 分析、过拟合检测（train_acc=1.0 vs val_acc=0.5）、TensorBoard（tensorboardX 替代） |

### 后续阶段（按测评结果）
- **入口：Phase 3 — Deep Learning Core**（测评得分 5/10）
- Phase 1（Math Foundations）：Skip
- Phase 2（ML Fundamentals）：Review（经典 ML 1/2，需复习超参数概念）
- Phase 3 及以后：Do

---

## 常用命令速查

```bash
# 激活课程环境
source ~/venvs/ai-course/bin/activate

# 进入课程目录（WSL2）
cd /mnt/e/gitcl/ai-engineering-from-scratch

# 运行 Python 脚本
python phases/XX-phase/YY-lesson/code/main.py

# 安装包
uv pip install <package>

# Jupyter Server（供 Cursor notebook 连接）
jupyter notebook --no-browser --port=8888

# git 操作（在 PowerShell 里）
cd E:\gitcl\ai-engineering-from-scratch
git add .
git commit -m "feat(phase-00/XX): ..."
git push origin my-progress
```

---

## Cursor settings.json 位置
`C:\Users\14851\AppData\Roaming\Cursor\User\settings.json`

---

*最后更新：2026-06-04，Phase 0 全部完成，准备进入 Phase 3*
