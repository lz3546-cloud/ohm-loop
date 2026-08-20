#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "╔══════════════════════════════════════════════╗"
echo "║     Power Research Agent v0.2.0              ║"
echo "║     端到端电力科研 Agent                      ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# 尝试从 .env 加载
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# 检查 API Key
if [ -z "$LLM_API_KEY" ]; then
    echo "⚠️  未设置 LLM_API_KEY！"
    echo ""
    echo "   DeepSeek (推荐，便宜): 创建 .env 文件，内容如下："
    echo "     LLM_API_KEY=sk-xxxxxxxx"
    echo "     LLM_BASE_URL=https://opencode.ai/zen/go/v1"
    echo "     LLM_MODEL=deepseek-v4-flash"
    echo "     LLM_FALLBACK_MODELS=qwen3.7-max,qwen3.7-plus,kimi-k2.7-code,minimax-m3"
    echo ""
    echo "   OpenAI: LLM_API_KEY=sk-xxx  LLM_MODEL=gpt-4o"
    exit 1
fi

echo "✅ LLM: ${LLM_MODEL:-deepseek-v4-flash} @ ${LLM_BASE_URL:-OpenAI}"

# 检查 Docker 沙箱（S11）
if command -v colima &>/dev/null; then
    if ! colima status 2>/dev/null | grep -q "running"; then
        echo "🐳 启动 Docker 沙箱（Colima）..."
        colima start
    else
        echo "🔒 Docker 沙箱已就绪（Colima running）"
    fi
else
    echo "⚠️  未检测到 colima，sandbox_exec 将降级为子进程模式（无容器隔离）"
fi
echo ""

# 检查依赖
if ! python3 -c "import fastapi" 2>/dev/null; then
    echo "📦 安装依赖..."
    pip3 install -r requirements.txt -q
fi
if ! python3 -c "import openai" 2>/dev/null; then
    echo "📦 安装 openai + pandapower..."
    pip3 install openai pandapower requests -q
fi

# 创建 workspace
mkdir -p workspace/research_wiki/failed_experiments
mkdir -p workspace/research_wiki/confirmed_findings
touch workspace/checkpoints.jsonl
touch workspace/run_registry.json

# 启动服务器
echo "🚀 启动服务器..."
echo ""
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

# 尝试打开浏览器
if command -v open &>/dev/null; then
    (sleep 2 && open http://localhost:5056) &
elif command -v xdg-open &>/dev/null; then
    (sleep 2 && xdg-open http://localhost:5056) &
fi

echo "  后端: http://localhost:5056"
echo "  前端: http://localhost:5056 (自动打开)"
echo "  API文档: http://localhost:5056/docs"
echo ""
echo "  按 Ctrl+C 停止服务器"
echo "═══════════════════════════════════════════════"
echo ""

python3 -m power_research_agent
