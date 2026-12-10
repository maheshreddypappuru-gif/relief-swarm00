# AegisSwarm — Autonomous Emergency Response & Supply Chain Logistics Swarm

Built for the **PromptWars Hackathon (NIAT Annamacharya)** — Problem Statement #2.

AegisSwarm is an autonomous, multi-agent disaster relief and logistics coordination platform powered by **Google Gemini (`gemini-3.5-flash-lite`)** via the official **`google-genai` Python SDK**, **FastAPI**, and **Google Cloud Run**.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["Accessible Command UI (Tailwind CDN)"] --> API["FastAPI Orchestrator (main.py)"]
    API -->|"asyncio.gather()"| W["1. Weather Intelligence Agent"]
    API -->|"asyncio.gather()"| I["2. Inventory Allocation Agent"]
    W -->|"Blocked Roads & Severity"| R["3. Safe Routing Agent (Dijkstra)"]
    I -->|"Primary Depot & Cargo"| R
    R -->|"Safe Corridor & ETA"| D["4. Autonomous Dispatch Agent"]
    W & I & R & D -.->|"gemini-3.5-flash-lite + Fallback"| G["Google GenAI SDK"]
```

### The 4 Collaborating AI Agents (`agents/`)
1. **Weather Intelligence Agent (`agents/weather_agent.py`)**: Analyzes wind speed, rainfall intensity, and storm surge telemetry; classifies hazard severity (`LOW` → `CRITICAL`); and closes flood-prone coastal highways.
2. **Inventory Allocation Agent (`agents/inventory_agent.py`)**: Runs concurrently with the Weather Agent via `asyncio.gather()` to match urgent relief requests to available warehouse stock in `data/mock_state.json`, prioritizing single-depot coverage and proximity.
3. **Safe Routing Agent (`agents/routing_agent.py`)**: Computes risk-weighted shortest safe delivery paths using Dijkstra's algorithm while strictly avoiding every road flagged by the Weather Agent.
4. **Autonomous Dispatch Agent (`agents/dispatch_agent.py`)**: Scores and assigns available fleet vehicles by capacity, depot proximity, and terrain suitability, then emits autonomous relief orders and driver alerts.

---

## Google Services Integration
- **Google Gemini (`gemini-3.5-flash-lite`)**: Integrated via the official `google-genai` SDK (`from google import genai`) using async generation (`client.aio.models.generate_content`) and structured JSON output. Includes a deterministic fallback with structured logging if `GEMINI_API_KEY` is absent or an API call fails.
- **Google Cloud Run**: Containerized with a lightweight `python:3.11-slim` `Dockerfile` listening on `0.0.0.0:${PORT:-8080}` for serverless, auto-scaling public deployment.

---

## Local Setup & Testing

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"   # Optional: deterministic fallback activates if omitted

# Run automated pytest suite
pytest -v

# Launch local server
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

Open `http://localhost:8080` and click **Simulate Cyclone Relief** to watch all four agents collaborate live.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Accessible Tailwind CDN command dashboard |
| `GET` | `/health` | Service health and Gemini configuration status |
| `GET` | `/api/state` | Regional corridor nodes, roads, depots, and fleet |
| `POST` | `/api/dispatch` | Validate request (Pydantic v2) and run 4-agent swarm |
| `POST` | `/api/simulate/cyclone` | One-click Cyclone Vayu-IV 4-agent relief simulation |

---

## Project Structure

```text
├── agents/
│   ├── __init__.py          # Shared resilient Gemini JSON helper & exports
│   ├── weather_agent.py     # Weather telemetry analysis & road closures
│   ├── inventory_agent.py   # Concurrent warehouse stock matching
│   ├── routing_agent.py     # Dijkstra safe corridor pathfinding
│   └── dispatch_agent.py    # Vehicle assignment, relief orders & alerts
├── data/
│   └── mock_state.json      # Regional network, depots, vehicles & telemetry
├── static/
│   └── index.html           # Semantic HTML5 + Tailwind CDN accessible UI
├── tests/
│   └── test_swarm.py        # Pytest suite (validation, routing, mocks, fallbacks)
├── config.py                # Constants, Pydantic v2 schemas & LRU-cached loaders
├── main.py                  # FastAPI app, security headers & async orchestrator
├── Dockerfile               # Lightweight python:3.11-slim Cloud Run container
├── requirements.txt         # Minimal pinned dependencies
├── .gitignore
├── .dockerignore
└── README.md
```
