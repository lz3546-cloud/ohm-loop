# ohm-loop

Power Research Agent prototype for electric-power research workflows.

## Contents

- `power_research_agent/src/power_research_agent/`: FastAPI service, agent loop, tool layer, API routes, and dashboard.
- `power_research_agent/pyproject.toml`: Python package metadata.
- `power_research_agent/requirements.txt`: Runtime dependencies.
- `power_research_agent/start.sh`: Local startup helper.

## Run Locally

```bash
cd power_research_agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m power_research_agent
```

Then open `http://localhost:5056`.
