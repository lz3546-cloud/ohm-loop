"""Workspace 路由 —— 文件检视、artifact 管理、历史研究记录。"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ...core.state import get_workspace_root

router = APIRouter()

WORKSPACE_BASE = Path("workspace")


def _current_ws() -> Path:
    return get_workspace_root()


def _registered_artifact_paths(root: Path) -> set[str]:
    registry_path = root / "artifact_registry.json"
    if not registry_path.exists():
        return set()
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8") or "{}")
    except Exception:
        return set()
    paths: set[str] = set()
    for item in data.get("artifacts", []):
        subpath = str(item.get("subpath") or "")
        if subpath:
            paths.add(subpath)
    return paths


@router.get("/files")
async def list_workspace(subpath: str = "", mode: str = "lite"):
    """递归列出当前研究 workspace 中文件。
    mode=lite  显示可读交付物 + artifact_registry 中登记的关键 .md/.json 产物
    mode=full  显示全部文件，含 .md .json .py（实验代码、产物链、中间文件）
    """
    _LITE_EXTS = {".html", ".tex", ".pdf"}
    root = _current_ws()
    registered_paths = _registered_artifact_paths(root)
    target = root if not subpath else root / subpath
    if not target.exists():
        return {"path": str(target), "entries": [], "exists": False, "mode": mode}
    entries = []
    for p in sorted(target.rglob("*")):
        if p.name.startswith(".") or p.name == "__pycache__":
            continue
        rel_path = str(p.relative_to(root))
        if mode == "lite" and p.is_file() and p.suffix not in _LITE_EXTS and rel_path not in registered_paths:
            continue
        stat = p.stat()
        entries.append({
            "name": p.name,
            "path": rel_path,
            "is_dir": p.is_dir(),
            "size": stat.st_size if p.is_file() else 0,
            "mtime": stat.st_mtime,
            "parent": str(p.parent.relative_to(root)) if p.parent != root else "",
            "ext": p.suffix if p.is_file() else "",
        })
    return {"path": str(root), "entries": entries, "exists": True, "mode": mode}


@router.get("/files-by-run")
async def list_workspace_by_run(run_id: str):
    """列出指定历史研究 run 的文件。"""
    run_dir = WORKSPACE_BASE / "runs" / run_id
    if not run_dir.exists():
        raise HTTPException(404, f"Run not found: {run_id}")
    entries = []
    for p in sorted(run_dir.rglob("*")):
        if p.name.startswith("."):
            continue
        stat = p.stat()
        entries.append({
            "name": p.name,
            "path": str(p.relative_to(run_dir)),
            "is_dir": p.is_dir(),
            "size": stat.st_size if p.is_file() else 0,
            "mtime": stat.st_mtime,
        })
    return {"path": str(run_dir), "entries": entries, "run_id": run_id}


@router.get("/runs")
async def list_runs():
    """列出所有历史研究 run。"""
    history_path = WORKSPACE_BASE / "run_history.json"
    history: dict = {}
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text() or "{}")
        except Exception:
            history = {}
    # 补充目录真实文件数量
    runs_dir = WORKSPACE_BASE / "runs"
    result = []
    for run_id, info in reversed(list(history.items())):
        run_dir = Path(info.get("dir", ""))
        file_count = len(list(run_dir.rglob("*"))) if run_dir.exists() else 0
        result.append({
            "run_id": run_id,
            "topic": info.get("topic", ""),
            "started_at": info.get("started_at", ""),
            "dir": str(run_dir),
            "file_count": file_count,
        })
    return {"runs": result}


@router.get("/download")
async def download_file(subpath: str, run_id: str = ""):
    """下载文件（从当前 run 或指定历史 run）。"""
    if run_id:
        file_path = WORKSPACE_BASE / "runs" / run_id / subpath
    else:
        file_path = _current_ws() / subpath
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {subpath}")
    return FileResponse(
        path=str(file_path),
        filename=file_path.name,
        media_type="application/octet-stream",
    )


@router.get("/open")
async def open_in_app(subpath: str, run_id: str = ""):
    """用 macOS 默认程序打开文件。"""
    if run_id:
        file_path = (WORKSPACE_BASE / "runs" / run_id / subpath).resolve()
    else:
        file_path = (_current_ws() / subpath).resolve()
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {subpath}")
    subprocess.Popen(["open", str(file_path)])
    return {"status": "opened", "path": str(file_path)}


@router.get("/open-folder")
async def open_workspace_folder(run_id: str = ""):
    """在 Finder 中打开 workspace 目录（当前 run 或指定历史 run）。"""
    if run_id:
        folder = (WORKSPACE_BASE / "runs" / run_id).resolve()
    else:
        folder = _current_ws().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["open", str(folder)])
    return {"status": "opened", "path": str(folder)}


@router.get("/read")
async def read_file(subpath: str, lines: int = 0, run_id: str = ""):
    """读取 workspace 中某个文件的内容。"""
    if run_id:
        file_path = WORKSPACE_BASE / "runs" / run_id / subpath
    else:
        file_path = _current_ws() / subpath
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {subpath}")
    content = file_path.read_text(encoding="utf-8", errors="replace")
    if lines > 0:
        content = "\n".join(content.split("\n")[:lines])
    return {
        "path": subpath,
        "content": content,
        "size": file_path.stat().st_size,
    }


@router.get("/registry")
async def read_registry(run_id: str = ""):
    """读取 RunRegistry 内容（当前 run 或指定历史 run）。"""
    if run_id:
        registry_path = WORKSPACE_BASE / "runs" / run_id / "run_registry.json"
    else:
        registry_path = _current_ws() / "run_registry.json"
    if not registry_path.exists():
        return {"runs": {}}
    return {"runs": json.loads(registry_path.read_text() or "{}")}


@router.get("/checkpoints")
async def read_checkpoints(run_id: str = ""):
    """读取 checkpoints.jsonl 内容（当前 run 或指定历史 run）。"""
    if run_id:
        cp_path = WORKSPACE_BASE / "runs" / run_id / "checkpoints.jsonl"
    else:
        cp_path = _current_ws() / "checkpoints.jsonl"
    if not cp_path.exists():
        return {"checkpoints": []}
    lines = cp_path.read_text().strip().split("\n") if cp_path.exists() else []
    return {
        "checkpoints": [json.loads(line) for line in lines if line.strip()]
    }


@router.delete("/runs/{run_id}")
async def delete_run(run_id: str):
    """删除指定历史研究 run 的文件夹，并从 run_history.json 移除记录。"""
    run_dir = WORKSPACE_BASE / "runs" / run_id
    if not run_dir.exists():
        raise HTTPException(404, f"Run not found: {run_id}")
    shutil.rmtree(run_dir, ignore_errors=True)
    # 从历史索引中移除
    history_path = WORKSPACE_BASE / "run_history.json"
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text() or "{}")
            history.pop(run_id, None)
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2))
        except Exception:
            pass
    return {"status": "deleted", "run_id": run_id}


from pydantic import BaseModel as _PydanticBase

class CompilePdfReq(_PydanticBase):
    subpath: str
    run_id: str = ""

@router.post("/compile-pdf")
async def compile_pdf_endpoint(req: CompilePdfReq):
    """手动触发将指定 .tex 或 .md 文件编译为 PDF。"""
    from ...core.tools import compile_pdf_from_md
    from ...core.state import get_workspace_root
    import asyncio

    if req.run_id:
        # 临时切换 workspace root 指向该 run 目录
        from ...core import state as _state
        orig = _state._pipeline_state.workspace_root
        _state._pipeline_state.workspace_root = str(WORKSPACE_BASE / "runs" / req.run_id)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, compile_pdf_from_md, req.subpath)
        _state._pipeline_state.workspace_root = orig
    else:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, compile_pdf_from_md, req.subpath)
    return {"result": result}


@router.get("/wiki")
async def read_wiki(run_id: str = ""):
    """读取 research_wiki/query_pack.md。"""
    if run_id:
        qp_path = WORKSPACE_BASE / "runs" / run_id / "research_wiki" / "query_pack.md"
    else:
        qp_path = _current_ws() / "research_wiki" / "query_pack.md"
    if not qp_path.exists():
        return {"content": ""}
    return {"content": qp_path.read_text(encoding="utf-8")}
