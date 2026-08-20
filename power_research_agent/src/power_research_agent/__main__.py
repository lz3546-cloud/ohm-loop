"""python3 -m power_research_agent 入口"""
import uvicorn
from .server import create_app

app = create_app()
uvicorn.run(app, host="0.0.0.0", port=5056, log_level="info")
