"""六跨阶段核心机制的数据模型。

对应 HTML 设计 §09 六大机制：
  - FailureRatchet  失败黑名单
  - RunRegistry     数值溯源
  - checkpoints     审计追踪
  - SSE             实时推送
  - physics_check   物理验证
  - research_wiki   跨 session 记忆
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


# ── Interaction Mode ────────────────────────────────────────────────

class InteractionMode(str, Enum):
    MACRO = "macroscopic"   # 全自动
    MESO = "mesoscopic"     # 阶段级 checkpoint
    MICRO = "microscopic"   # 子步骤级 checkpoint

    @classmethod
    def parse(cls, value: "str | InteractionMode") -> "InteractionMode":
        if isinstance(value, cls):
            return value
        v = str(value).strip().lower()
        for m in cls:
            if v in (m.value, m.name.lower(), m.value[:5]):
                return m
        return cls.MESO


# ── Checkpoint ──────────────────────────────────────────────────────

class CheckpointKind(str, Enum):
    SPEC = "spec"    # brainstorm→Spec 确认
    ENTRY = "entry"   # stage 开始
    EXIT = "exit"     # stage 结束
    PAUSE = "pause"   # 中断
    RESUME = "resume" # 恢复


class CheckpointState(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REVISED = "revised"
    ABORTED = "aborted"


class Checkpoint(BaseModel):
    stage: str
    kind: CheckpointKind
    level: str = "stage"  # "stage" | "substep"
    title: str
    body: str
    forced: bool = False
    state: CheckpointState = CheckpointState.PENDING
    feedback: str | None = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── RunRecord ───────────────────────────────────────────────────────

class PhysicsStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    PENDING = "PENDING"


class RunRecord(BaseModel):
    """一次仿真运行的溯源记录。"""
    run_id: str
    tool: str                    # 调用的 MCP 工具名
    args: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    physics_status: PhysicsStatus = PhysicsStatus.PENDING
    violations: list[str] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── FailureRecord ───────────────────────────────────────────────────

class FailureRecord(BaseModel):
    """失败记录 —— 写入 FailureRatchet。"""
    idea: str
    reason: str
    physics_check: dict[str, Any] | None = None
    slug: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ── Pipeline State ──────────────────────────────────────────────────

class StageState(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class StageInfo(BaseModel):
    """单个阶段的运行时状态。"""
    stage_id: str  # "stage1" ~ "stage7"
    name: str
    state: StageState = StageState.PENDING
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)  # 产出文件路径
    started_at: str | None = None
    completed_at: str | None = None


class PipelineState(BaseModel):
    """全局流水线状态。"""
    mode: InteractionMode = InteractionMode.MESO
    current_stage: str = "stage1"
    stages: dict[str, StageInfo] = Field(default_factory=dict)
    workspace_root: str = ""
    checkpoints_path: str = "checkpoints.jsonl"
    registry_path: str = "run_registry.json"
    research_wiki: str = "research_wiki"
    paused: bool = False
    pending_redirect: str | None = None
    topic: str = ""
    directions: str = ""  # 用户输入的研究方向提示
    seed_papers: list[str] = Field(default_factory=list)  # S8-L2 种子论文入口
    resume_without_budget_reset: bool = False  # 浏览器/网络中断后恢复后台任务时保留预算账本
