"""FastAPI entrypoint and 4-agent swarm orchestrator for AegisSwarm.

Exposes health, regional state, custom dispatch, and one-click cyclone
simulation endpoints, runs Weather and Inventory agents concurrently via
``asyncio.gather()``, chains Safe Routing and Autonomous Dispatch agents,
and enforces HTTP security headers on all responses.
"""

from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timezone
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse

from agents import (
    analyze_weather,
    compute_safe_route,
    generate_dispatch_plan,
    match_inventory,
)
from config import (
    APP_DESCRIPTION,
    APP_TITLE,
    APP_VERSION,
    CYCLONE_SIMULATION_PRESET,
    GEMINI_MODEL,
    SECURITY_HEADERS,
    STATIC_DIR,
    AgentLogEntry,
    HealthResponse,
    ReliefRequest,
    SwarmResponse,
    configure_logging,
    load_mock_state,
)

configure_logging()

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Response:
    """Attach mandatory HTTP security headers to every HTTP response."""
    response: Response = await call_next(request)
    for header_name, header_value in SECURITY_HEADERS.items():
        response.headers[header_name] = header_value
    return response


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """Serve the single-file accessible command center UI."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Return service liveness status and Gemini configuration state."""
    gemini_configured = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    return HealthResponse(
        status="healthy",
        service=APP_TITLE,
        version=APP_VERSION,
        model=GEMINI_MODEL,
        gemini_configured=gemini_configured,
    )


@app.get("/api/state", tags=["Logistics"])
async def get_regional_state() -> dict[str, Any]:
    """Return the cached regional logistics network, depots, and fleet state."""
    state = load_mock_state()
    return {
        "region": state.get("region", ""),
        "nodes": state.get("nodes", []),
        "roads": state.get("roads", []),
        "warehouses": state.get("warehouses", []),
        "vehicles": state.get("vehicles", []),
        "cyclone_preset": CYCLONE_SIMULATION_PRESET,
    }


async def run_swarm_orchestration(relief_request: ReliefRequest) -> SwarmResponse:
    """Execute the 4-agent disaster logistics swarm for a validated request.

    Runs the Weather Intelligence Agent and Inventory Allocation Agent
    concurrently using ``asyncio.gather()``, then sequentially executes the
    Safe Routing Agent and Autonomous Dispatch Agent.

    Args:
        relief_request: Pydantic-validated relief request payload.

    Returns:
        Complete ``SwarmResponse`` containing all four agent outputs, structured
        execution logs, timing telemetry, and overall AI mode.
    """
    started = time.perf_counter()
    state = load_mock_state()

    weather_report, inventory_plan = await asyncio.gather(
        analyze_weather(relief_request, state),
        match_inventory(relief_request, state),
    )

    route_plan = await compute_safe_route(
        relief_request,
        weather_report,
        inventory_plan,
        state,
    )

    dispatch_order = await generate_dispatch_plan(
        relief_request,
        weather_report,
        inventory_plan,
        route_plan,
        state,
    )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    agent_logs = [
        AgentLogEntry(
            timestamp_utc=now_iso,
            agent=weather_report.agent_name,
            stage="1A-PARALLEL",
            status="COMPLETED" if weather_report.ai_mode == "gemini-live" else "FALLBACK",
            ai_mode=weather_report.ai_mode,
            message=(
                f"Severity={weather_report.severity.value}; blocked roads="
                f"{', '.join(weather_report.blocked_roads) or 'none'}. "
                f"{weather_report.hazard_summary}"
            ),
        ),
        AgentLogEntry(
            timestamp_utc=now_iso,
            agent=inventory_plan.agent_name,
            stage="1B-PARALLEL",
            status="COMPLETED" if inventory_plan.ai_mode == "gemini-live" else "FALLBACK",
            ai_mode=inventory_plan.ai_mode,
            message=(
                f"Allocated {inventory_plan.total_allocated:,}/{inventory_plan.requested_quantity:,} "
                f"{inventory_plan.supply_category.value} from primary hub {inventory_plan.primary_warehouse_id}. "
                f"{inventory_plan.allocation_rationale}"
            ),
        ),
        AgentLogEntry(
            timestamp_utc=now_iso,
            agent=route_plan.agent_name,
            stage="2-ROUTING",
            status=(
                "WARNING"
                if route_plan.route_status == "NO_SAFE_PATH"
                else ("COMPLETED" if route_plan.ai_mode == "gemini-live" else "FALLBACK")
            ),
            ai_mode=route_plan.ai_mode,
            message=(
                f"Status={route_plan.route_status}; path={' -> '.join(route_plan.route_nodes)}; "
                f"distance={route_plan.total_distance_km} km; ETA={route_plan.estimated_eta_minutes} min. "
                f"{route_plan.route_advisory}"
            ),
        ),
        AgentLogEntry(
            timestamp_utc=now_iso,
            agent=dispatch_order.agent_name,
            stage="3-DISPATCH",
            status=(
                "WARNING"
                if dispatch_order.mission_status == "HOLD_NO_SAFE_ROUTE"
                else ("COMPLETED" if dispatch_order.ai_mode == "gemini-live" else "FALLBACK")
            ),
            ai_mode=dispatch_order.ai_mode,
            message=(
                f"Order {dispatch_order.order_id} ({dispatch_order.mission_status}): "
                f"{len(dispatch_order.assigned_vehicles)} vehicle(s) assigned. "
                f"{dispatch_order.mission_briefing}"
            ),
        ),
    ]

    overall_mode: str = (
        "gemini-live"
        if any(
            mode == "gemini-live"
            for mode in (
                weather_report.ai_mode,
                inventory_plan.ai_mode,
                route_plan.ai_mode,
                dispatch_order.ai_mode,
            )
        )
        else "deterministic-fallback"
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return SwarmResponse(
        request=relief_request,
        weather_report=weather_report,
        inventory_plan=inventory_plan,
        route_plan=route_plan,
        dispatch_order=dispatch_order,
        agent_logs=agent_logs,
        execution_time_ms=elapsed_ms,
        ai_mode=overall_mode,  # type: ignore[arg-type]
    )


@app.post("/api/dispatch", response_model=SwarmResponse, tags=["Swarm"])
async def dispatch_relief_swarm(relief_request: ReliefRequest) -> SwarmResponse:
    """Trigger the 4-agent logistics swarm for a custom validated relief request."""
    return await run_swarm_orchestration(relief_request)


@app.post("/api/simulate/cyclone", response_model=SwarmResponse, tags=["Swarm"])
async def simulate_cyclone_relief() -> SwarmResponse:
    """Execute the one-click Cyclone Relief preset across all four AI agents."""
    preset_request = ReliefRequest(**CYCLONE_SIMULATION_PRESET)
    return await run_swarm_orchestration(preset_request)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
    )
