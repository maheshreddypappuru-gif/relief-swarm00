"""Inventory Allocation Agent.

Matches urgent relief supply requests against regional warehouse inventories
in ``data/mock_state.json``, prioritizing single-depot fulfillment and proximity
to the target disaster zone.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents import call_gemini_json
from config import (
    InventoryPlan,
    ReliefRequest,
    WarehouseAllocation,
    haversine_km,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are the Inventory Allocation Agent in an autonomous emergency logistics swarm. "
    "Evaluate warehouse stock allocations and explain why the selected depot(s) maximize "
    "speed and supply sufficiency. Respond strictly as JSON with key: 'allocation_rationale'."
)


async def match_inventory(
    request: ReliefRequest,
    state: dict[str, Any],
) -> InventoryPlan:
    """Match an urgent supply request to available regional warehouse stock.

    Args:
        request: Validated incoming disaster relief request.
        state: Regional network, warehouse, and telemetry snapshot.

    Returns:
        Structured ``InventoryPlan`` detailing depot allocations, shortfalls,
        and an AI or deterministic allocation rationale.
    """
    warehouses = state.get("warehouses", [])
    category_key = request.supply_category.value

    ranked_candidates: list[tuple[int, float, int, dict[str, Any]]] = []
    for depot in warehouses:
        available = int(depot.get("stock", {}).get(category_key, 0))
        distance_km = haversine_km(
            float(depot["lat"]),
            float(depot["lon"]),
            request.target_lat,
            request.target_lon,
        )
        can_fully_cover = 0 if available >= request.quantity else 1
        ranked_candidates.append((can_fully_cover, distance_km, -available, depot))

    ranked_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    remaining_needed = request.quantity
    allocations: list[WarehouseAllocation] = []

    for _, distance_km, _, depot in ranked_candidates:
        if remaining_needed <= 0:
            break
        available = int(depot.get("stock", {}).get(category_key, 0))
        if available <= 0:
            continue

        take = min(remaining_needed, available)
        allocations.append(
            WarehouseAllocation(
                warehouse_id=str(depot["warehouse_id"]),
                warehouse_name=str(depot["name"]),
                node_id=str(depot["node_id"]),
                allocated_quantity=take,
                available_before=available,
                remaining_after=available - take,
                distance_to_target_km=distance_km,
            )
        )
        remaining_needed -= take

    total_allocated = request.quantity - remaining_needed
    shortfall = max(0, remaining_needed)

    if allocations:
        primary_id = allocations[0].warehouse_id
        primary_name = allocations[0].warehouse_name
    elif warehouses:
        nearest = min(
            warehouses,
            key=lambda depot: haversine_km(
                float(depot["lat"]),
                float(depot["lon"]),
                request.target_lat,
                request.target_lon,
            ),
        )
        primary_id = str(nearest["warehouse_id"])
        primary_name = str(nearest["name"])
    else:
        primary_id = "NONE"
        primary_name = "No Depot Available"

    deterministic_rationale = (
        f"Allocated {total_allocated:,} units of {category_key} from "
        f"{len(allocations)} depot(s); primary hub {primary_name} ({primary_id}) "
        f"selected for optimal stock coverage and proximity."
    )
    if shortfall > 0:
        deterministic_rationale += f" Remaining shortfall: {shortfall:,} units."

    prompt = json.dumps(
        {
            "supply_category": category_key,
            "requested_quantity": request.quantity,
            "urgency": request.urgency.value,
            "total_allocated": total_allocated,
            "shortfall": shortfall,
            "allocations": [item.model_dump() for item in allocations],
        }
    )

    gemini_result = await call_gemini_json(
        agent_name="inventory_agent",
        system_instruction=_SYSTEM_INSTRUCTION,
        prompt=prompt,
    )

    ai_mode: str = "deterministic-fallback"
    rationale = deterministic_rationale

    if gemini_result and isinstance(gemini_result.get("allocation_rationale"), str):
        candidate = gemini_result["allocation_rationale"].strip()
        if candidate:
            rationale = candidate
            ai_mode = "gemini-live"
    else:
        logger.info(
            "Inventory agent completed using deterministic ranking | primary=%s allocated=%d",
            primary_id,
            total_allocated,
        )

    return InventoryPlan(
        supply_category=request.supply_category,
        requested_quantity=request.quantity,
        total_allocated=total_allocated,
        shortfall=shortfall,
        primary_warehouse_id=primary_id,
        primary_warehouse_name=primary_name,
        allocations=allocations,
        allocation_rationale=rationale,
        ai_mode=ai_mode,  # type: ignore[arg-type]
    )
