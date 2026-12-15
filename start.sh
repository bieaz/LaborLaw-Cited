#!/usr/bin/env bash
# 劳动法 RAG 问答助手 · 一键启动脚本（Git Bash / macOS / Linux）
#
# 用法：
#   ./start.sh
#   ./start.sh --server.port 8502
#
# 说明：脚本只负责用项目 .venv 的 Python 启动 Streamlit，等价于 README 里的
# 手动命令；不自动建环境、不装依赖，方便复现。首次使用请先按 README 建好 .venv。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
  PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  PY="$(command -v python || true)"
fi

if [ -z "${PY:-}" ] || [ ! -x "$PY" ]; then
  echo "[错误] 找不到 Python。请先按 README 创建虚拟环境并安装依赖。"
  exit 1
fi

case "$PY" in
  "$ROOT"/.venv/*) ;;
  *)
    echo "[提示] 未检测到项目 .venv，使用的 Python：$PY"
    echo "       若依赖缺失，请按 README 创建 .venv 并 pip install -r requirements.txt"
    ;;
esac

if [ ! -f "$ROOT/.env" ]; then
  echo "[提示] 未找到 .env：请复制 .env.example 为 .env 并填入 DASHSCOPE_API_KEY。"
fi

if ! "$PY" -c "import streamlit" >/dev/null 2>&1; then
  echo "[错误] 当前 Python 没有安装 streamlit：$PY"
  echo "       请执行：$PY -m pip install -r requirements.txt"
  exit 1
fi

echo "启动劳动法问答助手（Ctrl+C 停止）..."
exec "$PY" -m streamlit run "$ROOT/app.py" "$@"
