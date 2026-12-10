"""Automated pytest suite for the AegisSwarm 4-agent disaster logistics API.

Covers health & HTTP security headers, Pydantic v2 input validation,
inventory depot matching, Dijkstra safe routing avoiding blocked roads,
structured-logging fallbacks on Gemini API failure, and end-to-end 4-agent
orchestration with a mocked Google GenAI client.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.inventory_agent import match_inventory
from agents.routing_agent import compute_safe_route
from config import (
    DisasterType,
    InventoryPlan,
    ReliefRequest,
    SeverityLevel,
    SupplyCategory,
    UrgencyLevel,
    WarehouseAllocation,
    WeatherReport,
    get_gemini_client,
    load_mock_state,
)
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_cached_gemini_client() -> Iterator[None]:
    """Clear the LRU-cached Gemini client before and after each test."""
    get_gemini_client.cache_clear()
    yield
    get_gemini_client.cache_clear()


def test_health_endpoint_and_security_headers() -> None:
    """Verify /health returns 200 OK with expected schema and security headers."""
    response = client.get("/health")
    assert response.status_code == 200

    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model"] == "gemini-3.5-flash-lite"
    assert isinstance(payload["gemini_configured"], bool)

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {
            "disaster_type": "CYCLONE",
            "target_lat": 95.0,
            "target_lon": 82.24,
            "supply_category": "WATER_LITERS",
            "quantity": 500,
        },
        {
            "disaster_type": "CYCLONE",
            "target_lat": 16.98,
            "target_lon": -190.0,
            "supply_category": "WATER_LITERS",
            "quantity": 500,
        },
        {
            "disaster_type": "FLOOD",
            "target_lat": 16.98,
            "target_lon": 82.24,
            "supply_category": "WATER_LITERS",
            "quantity": 0,
        },
        {
            "disaster_type": "FLOOD",
            "target_lat": 16.98,
            "target_lon": 82.24,
            "supply_category": "INVALID_SUPPLY",
            "quantity": 100,
        },
    ],
)
def test_pydantic_422_validation_rejects_bad_inputs(invalid_payload: dict[str, Any]) -> None:
    """Verify Pydantic v2 rejects out-of-bounds coordinates, quantities, and enums."""
    response = client.post("/api/dispatch", json=invalid_payload)
    assert response.status_code == 422


def test_inventory_selection_prefers_single_sufficient_depot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Inventory Agent matches 6,000 L water to WH-VJA for full single-depot coverage."""
    monkeypatch.setattr("agents.get_gemini_client", lambda: None)
    state = load_mock_state()
    request = ReliefRequest(
        disaster_type=DisasterType.CYCLONE,
        target_zone_id="ZONE-KKD",
        target_lat=16.9891,
        target_lon=82.2475,
        supply_category=SupplyCategory.WATER_LITERS,
        quantity=6000,
        urgency=UrgencyLevel.CRITICAL,
    )

    plan = asyncio.run(match_inventory(request, state))
    assert plan.total_allocated == 6000
    assert plan.shortfall == 0
    assert plan.primary_warehouse_id == "WH-VJA"
    assert len(plan.allocations) == 1
    assert plan.allocations[0].remaining_after == 6000


def test_safe_routing_avoids_weather_blocked_roads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Safe Routing Agent detours around blocked coastal roads via inland corridor."""
    monkeypatch.setattr("agents.get_gemini_client", lambda: None)
    state = load_mock_state()
    request = ReliefRequest(
        disaster_type=DisasterType.CYCLONE,
        target_zone_id="ZONE-KKD",
        target_lat=16.9891,
        target_lon=82.2475,
        supply_category=SupplyCategory.WATER_LITERS,
        quantity=4000,
        urgency=UrgencyLevel.CRITICAL,
    )
    weather = WeatherReport(
        severity=SeverityLevel.CRITICAL,
        wind_speed_kmh=148.0,
        rainfall_mm_hr=115.0,
        storm_surge_m=3.4,
        visibility_km=1.2,
        blocked_roads=["R-101", "R-104", "R-108"],
        blocked_road_details=[],
        hazard_summary="Coastal roads submerged.",
        ai_mode="deterministic-fallback",
    )
    inventory = InventoryPlan(
        supply_category=SupplyCategory.WATER_LITERS,
        requested_quantity=4000,
        total_allocated=4000,
        shortfall=0,
        primary_warehouse_id="WH-VIZ",
        primary_warehouse_name="Visakhapatnam Port Reserve",
        allocations=[
            WarehouseAllocation(
                warehouse_id="WH-VIZ",
                warehouse_name="Visakhapatnam Port Reserve",
                node_id="WH-VIZ",
                allocated_quantity=4000,
                available_before=5000,
                remaining_after=1000,
                distance_to_target_km=129.4,
            )
        ],
        allocation_rationale="Allocated from WH-VIZ.",
        ai_mode="deterministic-fallback",
    )

    route = asyncio.run(compute_safe_route(request, weather, inventory, state))
    assert route.route_status == "SAFE_PATH_FOUND"
    assert set(route.route_road_ids).isdisjoint({"R-101", "R-104", "R-108"})
    assert route.route_nodes == ["WH-VIZ", "JCT-RJY", "ZONE-KKD"]
    assert route.route_road_ids == ["R-102", "R-103"]
    assert route.detour_overhead_km > 0


def test_gemini_api_failure_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify Gemini SDK errors trigger structured logging and deterministic fallback."""

    class FailingModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            raise RuntimeError("Simulated Gemini 503 outage")

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FailingModels()))
    monkeypatch.setattr("agents.get_gemini_client", lambda: fake_client)

    with caplog.at_level(logging.WARNING):
        response = client.post("/api/simulate/cyclone")

    assert response.status_code == 200
    data = response.json()
    assert data["ai_mode"] == "deterministic-fallback"
    assert data["weather_report"]["severity"] == "CRITICAL"
    assert data["route_plan"]["route_status"] == "SAFE_PATH_FOUND"
    assert data["dispatch_order"]["mission_status"] == "DISPATCHED"
    assert "activating deterministic fallback" in caplog.text


def test_end_to_end_four_agent_orchestration_with_mocked_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full 4-agent orchestration succeeds end-to-end with mocked Gemini."""

    class MockModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            system_instruction = str(kwargs["config"].system_instruction)
            if "Weather Intelligence Agent" in system_instruction:
                payload = {
                    "hazard_summary": "Category-4 cyclone surge closing coastal NH-16 and NH-216.",
                    "recommended_caution": "SEVERE",
                }
            elif "Inventory Allocation Agent" in system_instruction:
                payload = {
                    "allocation_rationale": "Dispatched from nearest sufficient coastal depot WH-VIZ.",
                }
            elif "Safe Routing Agent" in system_instruction:
                payload = {
                    "route_advisory": "Use inland bypass NH-16 -> SH-40 to avoid storm surge.",
                }
            else:
                payload = {
                    "mission_briefing": "Autonomous relief convoy dispatched for Cyclone Vayu-IV.",
                    "driver_alert_message": "Proceed via Rajahmundry inland bypass; avoid R-101.",
                }
            return SimpleNamespace(text=json.dumps(payload))

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=MockModels()))
    monkeypatch.setattr("agents.get_gemini_client", lambda: fake_client)

    request_body = {
        "disaster_type": "CYCLONE",
        "target_zone_id": "ZONE-KKD",
        "target_lat": 16.9891,
        "target_lon": 82.2475,
        "supply_category": "WATER_LITERS",
        "quantity": 4000,
        "urgency": "CRITICAL",
    }
    response = client.post("/api/dispatch", json=request_body)
    assert response.status_code == 200

    data = response.json()
    assert data["ai_mode"] == "gemini-live"
    assert len(data["agent_logs"]) == 4
    assert all(entry["ai_mode"] == "gemini-live" for entry in data["agent_logs"])

    blocked = set(data["weather_report"]["blocked_roads"])
    chosen_roads = set(data["route_plan"]["route_road_ids"])
    assert blocked
    assert chosen_roads.isdisjoint(blocked)
    assert data["dispatch_order"]["mission_status"] == "DISPATCHED"
    assert len(data["dispatch_order"]["driver_alerts"]) >= 1


def test_regional_state_and_missing_key_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/state works and missing GEMINI_API_KEY stays operational."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_gemini_client.cache_clear()

    state_res = client.get("/api/state")
    assert state_res.status_code == 200
    state_json = state_res.json()
    assert len(state_json["warehouses"]) >= 3
    assert len(state_json["vehicles"]) >= 4

    sim_res = client.post("/api/simulate/cyclone")
    assert sim_res.status_code == 200
    assert sim_res.json()["ai_mode"] == "deterministic-fallback"
