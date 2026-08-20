"""Power Research Agent — 端到端电力科研 Agent。

七阶段 HITL 流水线：文献 → 理论 → 模型 → 实验 → 验证 → 写作 → 投稿。

启动方式:
    cd porcelain && ./start.sh
    python3 -m power_research_agent
"""

from .server import create_app

__all__ = ["create_app"]
