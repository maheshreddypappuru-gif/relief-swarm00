"""Safe Routing Agent.

Computes shortest risk-weighted delivery paths across the regional road network
using Dijkstra's algorithm while strictly excluding roads flagged as blocked by
the Weather Intelligence Agent.
"""

from __future__ import annotations

import heapq
import json
import logging
from typing import Any

from agents import call_gemini_json
from config import (
    MODERATE_FLOOD_PENALTY,
    InventoryPlan,
    ReliefRequest,
    RoutePlan,
    Waypoint,
    WeatherReport,
    haversine_km,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are the Safe Routing Agent in an autonomous emergency logistics swarm. "
    "Review the computed safe delivery route, avoided blocked roads, and weather severity, "
    "then respond strictly as JSON with key: 'route_advisory' (concise tactical driving "
    "guidance for the relief convoy)."
)


def _resolve_destination_node(request: ReliefRequest, nodes: list[dict[str, Any]]) -> str:
    """Resolve the target graph node from explicit zone ID or nearest coordinates."""
    node_ids = {str(node["id"]) for node in nodes}
    if request.target_zone_id and request.target_zone_id in node_ids:
        return request.target_zone_id

    nearest = min(
        nodes,
        key=lambda node: haversine_km(
            request.target_lat,
            request.target_lon,
            float(node["lat"]),
            float(node["lon"]),
        ),
    )
    return str(nearest["id"])


def _dijkstra_path(
    origin: str,
    destination: str,
    roads: list[dict[str, Any]],
    blocked_roads: set[str],
) -> tuple[list[str], list[dict[str, Any]], float, int] | None:
    """Find the lowest-cost safe path avoiding blocked road IDs via Dijkstra."""
    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for road in roads:
        if str(road["road_id"]) in blocked_roads:
            continue
        src = str(road["from_node"])
        dst = str(road["to_node"])
        adjacency.setdefault(src, []).append((dst, road))
        adjacency.setdefault(dst, []).append((src, road))

    if origin == destination:
        return [origin], [], 0.0, 0

    pq: list[tuple[float, str]] = [(0.0, origin)]
    best_cost: dict[str, float] = {origin: 0.0}
    parent_edge: dict[str, tuple[str, dict[str, Any]]] = {}

    while pq:
        current_cost, current_node = heapq.heappop(pq)
        if current_node == destination:
            break
        if current_cost > best_cost.get(current_node, float("inf")):
            continue

        for neighbor, road in adjacency.get(current_node, []):
            base_time = float(road["travel_time_min"])
            flood_risk = str(road.get("flood_risk", "LOW")).upper()
            penalty = MODERATE_FLOOD_PENALTY if flood_risk == "MODERATE" else 1.0
            new_cost = current_cost + (base_time * penalty)
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                parent_edge[neighbor] = (current_node, road)
                heapq.heappush(pq, (new_cost, neighbor))

    if destination not in parent_edge:
        return None

    nodes_path: list[str] = [destination]
    edges_path: list[dict[str, Any]] = []
    cursor = destination
    while cursor != origin:
        prev_node, road = parent_edge[cursor]
        nodes_path.append(prev_node)
        edges_path.append(road)
        cursor = prev_node

    nodes_path.reverse()
    edges_path.reverse()

    total_distance = round(sum(float(edge["distance_km"]) for edge in edges_path), 2)
    total_eta = int(sum(int(edge["travel_time_min"]) for edge in edges_path))
    return nodes_path, edges_path, total_distance, total_eta


async def compute_safe_route(
    request: ReliefRequest,
    weather_report: WeatherReport,
    inventory_plan: InventoryPlan,
    state: dict[str, Any],
) -> RoutePlan:
    """Compute a safe delivery route avoiding weather-blocked roads.

    Args:
        request: Validated incoming disaster relief request.
        weather_report: Output from the Weather Intelligence Agent.
        inventory_plan: Output from the Inventory Allocation Agent.
        state: Regional network, warehouse, and telemetry snapshot.

    Returns:
        Structured ``RoutePlan`` with safe node sequence, road IDs, waypoints,
        detour overhead, and tactical route advisory.
    """
    nodes = state.get("nodes", [])
    roads = state.get("roads", [])
    node_lookup = {str(node["id"]): node for node in nodes}

    origin_node = (
        inventory_plan.allocations[0].node_id
        if inventory_plan.allocations
        else inventory_plan.primary_warehouse_id
    )
    if origin_node not in node_lookup and nodes:
        origin_node = str(nodes[0]["id"])

    destination_node = _resolve_destination_node(request, nodes) if nodes else origin_node
    blocked_set = set(weather_report.blocked_roads)

    safe_result = _dijkstra_path(origin_node, destination_node, roads, blocked_set)
    baseline_result = _dijkstra_path(origin_node, destination_node, roads, set())

    if safe_result is None:
        origin_data = node_lookup.get(origin_node, {"name": origin_node, "lat": 0.0, "lon": 0.0, "type": "WAREHOUSE"})
        deterministic_advisory = (
            f"HOLD CONVOY: No passable route from {origin_node} to {destination_node} "
            f"with {len(blocked_set)} blocked road(s). Escalate for airlift."
        )
        return RoutePlan(
            origin_node=origin_node,
            destination_node=destination_node,
            route_status="NO_SAFE_PATH",
            route_nodes=[origin_node],
            route_road_ids=[],
            route_road_names=[],
            waypoints=[
                Waypoint(
                    node_id=origin_node,
                    name=str(origin_data["name"]),
                    lat=float(origin_data["lat"]),
                    lon=float(origin_data["lon"]),
                    node_type=str(origin_data["type"]),
                )
            ],
            total_distance_km=0.0,
            estimated_eta_minutes=0,
            avoided_blocked_roads=sorted(blocked_set),
            detour_overhead_km=0.0,
            route_advisory=deterministic_advisory,
            ai_mode="deterministic-fallback",
        )

    route_nodes, route_edges, total_distance_km, eta_minutes = safe_result
    route_road_ids = [str(edge["road_id"]) for edge in route_edges]
    route_road_names = [str(edge["name"]) for edge in route_edges]

    baseline_distance = baseline_result[2] if baseline_result is not None else total_distance_km
    detour_overhead_km = max(0.0, round(total_distance_km - baseline_distance, 2))

    waypoints = [
        Waypoint(
            node_id=node_id,
            name=str(node_lookup[node_id]["name"]),
            lat=float(node_lookup[node_id]["lat"]),
            lon=float(node_lookup[node_id]["lon"]),
            node_type=str(node_lookup[node_id]["type"]),
        )
        for node_id in route_nodes
        if node_id in node_lookup
    ]

    avoided_roads = sorted(blocked_set)
    deterministic_advisory = (
        f"Safe inland corridor selected via {' -> '.join(route_nodes)} "
        f"({total_distance_km:.1f} km, ETA {eta_minutes} min). "
        f"Strictly avoids {len(avoided_roads)} blocked road(s): "
        f"{', '.join(avoided_roads) if avoided_roads else 'none'}."
    )

    prompt = json.dumps(
        {
            "origin_node": origin_node,
            "destination_node": destination_node,
            "weather_severity": weather_report.severity.value,
            "route_nodes": route_nodes,
            "route_road_names": route_road_names,
            "total_distance_km": total_distance_km,
            "estimated_eta_minutes": eta_minutes,
            "avoided_blocked_roads": avoided_roads,
            "detour_overhead_km": detour_overhead_km,
        }
    )

    gemini_result = await call_gemini_json(
        agent_name="routing_agent",
        system_instruction=_SYSTEM_INSTRUCTION,
        prompt=prompt,
    )

    ai_mode: str = "deterministic-fallback"
    advisory = deterministic_advisory

    if gemini_result and isinstance(gemini_result.get("route_advisory"), str):
        candidate = gemini_result["route_advisory"].strip()
        if candidate:
            advisory = candidate
            ai_mode = "gemini-live"
    else:
        logger.info(
            "Routing agent completed via Dijkstra | origin=%s dest=%s distance_km=%.2f",
            origin_node,
            destination_node,
            total_distance_km,
        )

    return RoutePlan(
        origin_node=origin_node,
        destination_node=destination_node,
        route_status="SAFE_PATH_FOUND",
        route_nodes=route_nodes,
        route_road_ids=route_road_ids,
        route_road_names=route_road_names,
        waypoints=waypoints,
        total_distance_km=total_distance_km,
        estimated_eta_minutes=eta_minutes,
        avoided_blocked_roads=avoided_roads,
        detour_overhead_km=detour_overhead_km,
        route_advisory=advisory,
        ai_mode=ai_mode,  # type: ignore[arg-type]
    )
