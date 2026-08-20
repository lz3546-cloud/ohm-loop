"""Power Research Agent — FastAPI 服务器（API + 前端一体）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

# 加载项目根目录的 .env（若已通过环境变量设置则不覆盖）
from dotenv import load_dotenv as _load_dotenv
_load_dotenv(Path(__file__).parents[2] / ".env", override=False)

from fastapi import FastAPI, Request  # noqa: F401
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse

from .api.routers import pipeline, workspace, sse as sse_router
from .core.state import get_sse_queue, _pipeline_state
from .core.sse_event import SSEEvent, SSEEventType

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 初始化 workspace
    work_dir = Path(_pipeline_state.workspace_root)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "checkpoints.jsonl").touch(exist_ok=True)
    (work_dir / "run_registry.json").touch(exist_ok=True)

    # 启动 SSE 事件消费者（必须在 lifespan 里，on_event 在有 lifespan 时不触发）
    queue = get_sse_queue()
    _event_log: list[dict] = []
    app.state.event_log = _event_log
    app.state.event_seq = 0

    async def _consume():
        import json as _json
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=5.0)
                app.state.event_seq += 1
                entry = {
                    "seq": app.state.event_seq,
                    "dot": event.dot_style,
                    "stage": event.stage,
                    "msg": event.message,
                    "ts": event.timestamp,
                }
                _event_log.append(entry)
                if len(_event_log) > 500:
                    _event_log.pop(0)
                # Q3：持久化写入当前 run 目录的 events.jsonl（永不丢失）
                try:
                    ws = Path(_pipeline_state.workspace_root)
                    if ws.exists():
                        with open(ws / "events.jsonl", "a", encoding="utf-8") as _f:
                            _f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
                except Exception:
                    pass
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass  # 不 break，保持消费者存活

    consumer_task = asyncio.create_task(_consume())
    yield
    consumer_task.cancel()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Power Research Agent",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )

    app.include_router(pipeline.router, prefix="/api/pipeline", tags=["pipeline"])
    app.include_router(workspace.router, prefix="/api/workspace", tags=["workspace"])
    app.include_router(sse_router.router, prefix="/api/sse", tags=["sse"])

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return (STATIC_DIR / "dashboard.html").read_text(encoding="utf-8")

    @app.get("/static/{path:path}")
    async def static_files(path: str):
        return FileResponse(STATIC_DIR / path)

    @app.get("/api/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/api/events")
    async def poll_events(request: Request, since: int = 0):
        """轮询事件：返回 since 之后的新事件。

        `event_log` is a rolling window, so `since` must be compared against a
        monotonic sequence number rather than the current list length. Otherwise
        long runs lose Stage5/6 updates after Stage1-4 fill the 500-event window.
        """
        log: list[dict] = request.app.state.event_log
        current = int(getattr(request.app.state, "event_seq", len(log)))
        events = [e for e in log if int(e.get("seq", 0)) > since]
        return {"events": events, "total": current, "cursor": current}

    @app.get("/api/events/stage/{stage_id}")
    async def stage_events(stage_id: str):
        """Q3：返回指定 stage 的全部历史事件（从 events.jsonl 读取，不受500条限制）。"""
        import json as _json
        ws = Path(_pipeline_state.workspace_root)
        log_file = ws / "events.jsonl"
        if not log_file.exists():
            return {"stage": stage_id, "events": [], "source": "no_log"}
        events = []
        with open(log_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = _json.loads(line)
                    if stage_id == "all" or entry.get("stage") == stage_id:
                        events.append(entry)
                except Exception:
                    pass
        return {"stage": stage_id, "events": events, "total": len(events), "source": "events.jsonl"}

    return app
