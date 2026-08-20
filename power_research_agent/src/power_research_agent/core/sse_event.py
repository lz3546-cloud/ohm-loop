"""SSE 事件模型 —— 映射前端设计中定义的四类事件。

事件类型（见 HTML 设计文档 §03 SSE 与中断机制）：
  - decision   决策点：AI 在多个方向中做了选择
  - discovery  重要发现：高被引论文、创新性重叠、physics check FAIL
  - task_done  子任务完成：一路搜索完毕、一篇摘要写完、一次仿真成功
  - anomaly    意外事件：搜索返回0结果、引用无法验证、参数越界
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SSEEventType(str, Enum):
    DECISION = "decision"
    DISCOVERY = "discovery"
    TASK_DONE = "task_done"
    ANOMALY = "anomaly"


class SSEEvent(BaseModel):
    """SSE 事件 —— 推送到前端直播流的消息单元。"""
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    type: SSEEventType
    stage: str = ""          # e.g. "stage1", "stage4"
    substep: str = ""         # e.g. "method_agent_search"
    message: str              # 人类可读的描述
    data: dict[str, Any] = Field(default_factory=dict)  # 附加结构化数据
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # 分类样式标识（前端用颜色编码）
    dot_style: str = ""  # "on" | "ok" | "wn" | "fl" (teal/faint/amber/coral)

    def model_post_init(self, __context: Any) -> None:
        if not self.dot_style:
            self.dot_style = {
                SSEEventType.DECISION: "ok",
                SSEEventType.DISCOVERY: "on",
                SSEEventType.TASK_DONE: "ok",
                SSEEventType.ANOMALY: "wn",
            }.get(self.type, "ok")

    @classmethod
    def decision(cls, stage: str, message: str, **data: Any) -> "SSEEvent":
        return cls(type=SSEEventType.DECISION, stage=stage, message=message, data=data)

    @classmethod
    def discovery(cls, stage: str, message: str, **data: Any) -> "SSEEvent":
        return cls(type=SSEEventType.DISCOVERY, stage=stage, message=message, data=data)

    @classmethod
    def task_done(cls, stage: str, message: str, **data: Any) -> "SSEEvent":
        return cls(type=SSEEventType.TASK_DONE, stage=stage, message=message, data=data)

    @classmethod
    def anomaly(cls, stage: str, message: str, **data: Any) -> "SSEEvent":
        return cls(type=SSEEventType.ANOMALY, stage=stage, message=message, data=data)
