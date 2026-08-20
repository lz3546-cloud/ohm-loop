# Power Research Agent

端到端电力科研 Agent —— 七阶段 HITL 流水线。

## 快速启动

```bash
cd power_research_agent
./start.sh
```

浏览器自动打开 `http://localhost:5056`

## 手动启动

```bash
pip install -r requirements.txt
python3 -m power_research_agent
```

## 功能

- **七阶段自动化科研流水线**：文献搜索 → 理论梳理 → 模型设计 → 实验执行 → 结果验证 → 论文写作 → 导出投稿
- **SSE 实时事件流**：前端实时展示 Agent 执行进度
- **人在环中断控制**：随时暂停 → 输入重定向指令 → 恢复
- **数值溯源 (RunRegistry)**：所有实验数字可追溯
- **失败棘轮 (FailureRatchet)**：失败实验永久记录，跨 session 记忆
- **物理学约束检查 (physics_check)**：仿真结果 PASS/FAIL

## 目录结构

```
power_research_agent/
├── src/power_research_agent/   # Python 包
│   ├── server.py               # FastAPI 服务器
│   ├── core/                   # 核心领域模型 + Agent 循环
│   ├── api/routers/            # REST API 路由
│   └── static/                 # 前端 Dashboard
├── pyproject.toml
├── requirements.txt
├── start.sh                    # 一键启动
└── README.md
```

## 交给他人使用

将整个 `power_research_agent/` 文件夹打包发送。接收方只需：
1. `cd power_research_agent && pip install -r requirements.txt`
2. `./start.sh`
