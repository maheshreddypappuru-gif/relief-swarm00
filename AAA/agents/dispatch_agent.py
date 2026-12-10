"""Autonomous Dispatch Agent.

Selects optimal available fleet vehicles based on depot proximity, cargo
capacity, and disaster terrain suitability, then generates autonomous relief
orders and actionable driver alerts.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from agents import call_gemini_json
from config import (
    AssignedVehicle,
    DispatchOrder,
    DriverAlert,
    InventoryPlan,
    ReliefRequest,
    RoutePlan,
    SeverityLevel,
    SupplyCategory,
    VehicleStatus,
    WeatherReport,
    haversine_km,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are the Autonomous Dispatch Agent in an emergency logistics swarm. "
    "Generate a concise command briefing and a clear driver dispatch alert message "
    "referencing cargo, safe route checkpoints, and avoided hazards. Respond strictly "
    "as JSON with keys: 'mission_briefing' and 'driver_alert_message'."
)


def _score_vehicle(
    vehicle: dict[str, Any],
    origin_lat: float,
    origin_lon: float,
    needed_units: int,
    severity: SeverityLevel,
    supply_category: SupplyCategory,
) -> tuple[int, float, int]:
    """Rank available vehicles by capacity sufficiency, proximity, and mission fit."""
    capacity = int(vehicle.get("capacity_units", 0))
    distance_to_depot = haversine_km(
        float(vehicle["lat"]),
        float(vehicle["lon"]),
        origin_lat,
        origin_lon,
    )
    vehicle_type = str(vehicle.get("type", "")).upper()

    capacity_penalty = 0 if capacity >= needed_units else 1
    affinity_bonus = 0
    if severity in (SeverityLevel.CRITICAL, SeverityLevel.HIGH) and vehicle_type in (
        "AMPHIBIOUS",
        "4X4_CARGO",
    ):
        affinity_bonus -= 2
    if supply_category == SupplyCategory.MEDICAL_KITS and vehicle_type == "AMBULANCE_VAN":
        affinity_bonus -= 2
    if supply_category == SupplyCategory.WATER_LITERS and vehicle_type in ("TRUCK", "TANKER"):
        affinity_bonus -= 1

    return (capacity_penalty, round(distance_to_depot, 2), affinity_bonus)


async def generate_dispatch_plan(
    request: ReliefRequest,
    weather_report: WeatherReport,
    inventory_plan: InventoryPlan,
    route_plan: RoutePlan,
    state: dict[str, Any],
) -> DispatchOrder:
    """Assign fleet vehicles and generate autonomous relief orders and alerts.

    Args:
        request: Validated incoming disaster relief request.
        weather_report: Output from the Weather Intelligence Agent.
        inventory_plan: Output from the Inventory Allocation Agent.
        route_plan: Output from the Safe Routing Agent.
        state: Regional network, warehouse, and telemetry snapshot.

    Returns:
        Structured ``DispatchOrder`` with assigned vehicles, driver alerts,
        and command mission briefing.
    """
    order_id = f"REL-{uuid.uuid4().hex[:8].upper()}"

    if route_plan.route_status == "NO_SAFE_PATH" or inventory_plan.total_allocated <= 0:
        logger.warning(
            "Dispatch placed on hold | order_id=%s route_status=%s allocated=%d",
            order_id,
            route_plan.route_status,
            inventory_plan.total_allocated,
        )
        return DispatchOrder(
            order_id=order_id,
            mission_status="HOLD_NO_SAFE_ROUTE",
            assigned_vehicles=[],
            driver_alerts=[],
            mission_briefing=(
                f"Order {order_id} placed on HOLD: route_status={route_plan.route_status}, "
                f"allocated={inventory_plan.total_allocated}."
            ),
            ai_mode="deterministic-fallback",
        )

    nodes_by_id = {str(node["id"]): node for node in state.get("nodes", [])}
    origin_info = nodes_by_id.get(route_plan.origin_node, {"lat": 16.5, "lon": 80.6})
    origin_lat = float(origin_info["lat"])
    origin_lon = float(origin_info["lon"])

    available_vehicles = [
        veh
        for veh in state.get("vehicles", [])
        if str(veh.get("status", "")).upper() == VehicleStatus.AVAILABLE.value
    ]

    ranked_vehicles = sorted(
        available_vehicles,
        key=lambda veh: _score_vehicle(
            vehicle=veh,
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            needed_units=inventory_plan.total_allocated,
            severity=weather_report.severity,
            supply_category=request.supply_category,
        ),
    )

    assigned: list[AssignedVehicle] = []
    remaining_cargo = inventory_plan.total_allocated
    for veh in ranked_vehicles:
        if remaining_cargo <= 0 and assigned:
            break
        assigned.append(
            AssignedVehicle(
                vehicle_id=str(veh["vehicle_id"]),
                vehicle_name=str(veh["name"]),
                vehicle_type=str(veh["type"]),
                capacity_units=int(veh["capacity_units"]),
                driver_name=str(veh["driver_name"]),
                driver_contact=str(veh["driver_contact"]),
                starting_node=str(veh["current_node"]),
            )
        )
        remaining_cargo -= int(veh["capacity_units"])

    mission_status: str = (
        "DISPATCHED"
        if inventory_plan.shortfall == 0 and remaining_cargo <= 0
        else "PARTIAL_DISPATCH"
    )

    checkpoints = [wp.name for wp in route_plan.waypoints]
    avoided_text = (
        ", ".join(route_plan.avoided_blocked_roads)
        if route_plan.avoided_blocked_roads
        else "none"
    )
    corridor_text = (
        " -> ".join(route_plan.route_road_names)
        if route_plan.route_road_names
        else route_plan.origin_node
    )

    deterministic_briefing = (
        f"Autonomous Order {order_id} ({mission_status}): Dispatching {len(assigned)} vehicle(s) "
        f"carrying {inventory_plan.total_allocated:,} {request.supply_category.value} from "
        f"{inventory_plan.primary_warehouse_name} to {route_plan.destination_node} "
        f"(ETA {route_plan.estimated_eta_minutes} min, {route_plan.total_distance_km:.1f} km)."
    )
    deterministic_alert = (
        f"PRIORITY {request.urgency.value} | Order {order_id}: Load {inventory_plan.total_allocated:,} "
        f"{request.supply_category.value} at {inventory_plan.primary_warehouse_name}. "
        f"Follow safe corridor ({corridor_text}). AVOID blocked roads: {avoided_text}."
    )

    prompt = json.dumps(
        {
            "order_id": order_id,
            "mission_status": mission_status,
            "urgency": request.urgency.value,
            "weather_severity": weather_report.severity.value,
            "cargo": {
                "category": request.supply_category.value,
                "allocated": inventory_plan.total_allocated,
                "origin": inventory_plan.primary_warehouse_name,
            },
            "route": {
                "destination": route_plan.destination_node,
                "corridor": route_plan.route_road_names,
                "distance_km": route_plan.total_distance_km,
                "eta_minutes": route_plan.estimated_eta_minutes,
                "avoided_blocked_roads": route_plan.avoided_blocked_roads,
            },
            "assigned_vehicles": [veh.model_dump() for veh in assigned],
        }
    )

    gemini_result = await call_gemini_json(
        agent_name="dispatch_agent",
        system_instruction=_SYSTEM_INSTRUCTION,
        prompt=prompt,
    )

    ai_mode: str = "deterministic-fallback"
    briefing = deterministic_briefing
    alert_message = deterministic_alert

    if gemini_result:
        cand_brief = gemini_result.get("mission_briefing")
        cand_alert = gemini_result.get("driver_alert_message")
        if isinstance(cand_brief, str) and cand_brief.strip():
            briefing = cand_brief.strip()
            ai_mode = "gemini-live"
        if isinstance(cand_alert, str) and cand_alert.strip():
            alert_message = cand_alert.strip()
            ai_mode = "gemini-live"
    else:
        logger.info(
            "Dispatch agent completed using deterministic fleet assignment | order_id=%s vehicles=%d",
            order_id,
            len(assigned),
        )

    driver_alerts = [
        DriverAlert(
            vehicle_id=veh.vehicle_id,
            driver_name=veh.driver_name,
            driver_contact=veh.driver_contact,
            priority=request.urgency,
            message=alert_message,
            checkpoints=checkpoints,
        )
        for veh in assigned
    ]

    return DispatchOrder(
        order_id=order_id,
        mission_status=mission_status,  # type: ignore[arg-type]
        assigned_vehicles=assigned,
        driver_alerts=driver_alerts,
        mission_briefing=briefing,
        ai_mode=ai_mode,  # type: ignore[arg-type]
    )
