"""SSE 调试与事件回放路由。"""

from __future__ import annotations

from fastapi import APIRouter

from ...core.state import emit, get_sse_queue
from ...core.sse_event import SSEEvent, SSEEventType

router = APIRouter()


@router.post("/emit")
async def emit_test_event(stage: str = "test", message: str = "测试事件", type: str = "decision"):
    """向 SSE 队列推送一个测试事件。"""
    event_type = SSEEventType(type)
    event = SSEEvent(type=event_type, stage=stage, message=message)
    await emit(event)
    return {"ok": True, "event_id": event.id}


@router.get("/queue-size")
async def queue_status():
    """查看 SSE 队列状态。"""
    q = get_sse_queue()
    return {"size": q.qsize(), "maxsize": q.maxsize}
