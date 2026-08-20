"""全局运行时状态 —— 每次服务器重启都是全新状态。"""
import asyncio
from pathlib import Path
from .mechanisms import PipelineState, InteractionMode
from .sse_event import SSEEvent

_sse_queue: asyncio.Queue[SSEEvent] = asyncio.Queue(maxsize=1000)
_pipeline_state = PipelineState(mode=InteractionMode.MESO, current_stage="stage1", workspace_root="workspace")

def get_sse_queue(): return _sse_queue
def get_pipeline_state(): return _pipeline_state

def get_workspace_root() -> Path:
    root = _pipeline_state.workspace_root
    return Path(root) if root else Path("workspace")

async def emit(event: SSEEvent): await _sse_queue.put(event)

def full_reset():
    """重置 pipeline 内存状态（保留 workspace/runs/ 历史文件不删除）"""
    global _pipeline_state
    _pipeline_state = PipelineState(mode=InteractionMode.MESO, current_stage="stage1", workspace_root="workspace")
    # 清空 SSE 队列
    while not _sse_queue.empty():
        try: _sse_queue.get_nowait()
        except: break
