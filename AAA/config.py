"""Centralized configuration, Pydantic v2 schemas, and cached resource loaders.

This module defines application-wide constants, security headers, domain enums,
validated Pydantic v2 request/response models, shared geospatial utilities, and
LRU-cached loaders for the Google GenAI client and static network state.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from google import genai
from pydantic import BaseModel, Field

APP_TITLE: str = "AegisSwarm — Autonomous Disaster Logistics Swarm"
APP_DESCRIPTION: str = (
    "Multi-agent emergency response and supply chain logistics platform "
    "powered by Google Gemini and FastAPI."
)
APP_VERSION: str = "1.0.0"

GEMINI_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_TEMPERATURE: float = 0.2

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_FILE_PATH: Path = BASE_DIR / "data" / "mock_state.json"
STATIC_DIR: Path = BASE_DIR / "static"

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}

CRITICAL_WIND_KMH: float = 120.0
HIGH_WIND_KMH: float = 85.0
MODERATE_WIND_KMH: float = 55.0
CRITICAL_RAIN_MM_HR: float = 100.0
HIGH_RAIN_MM_HR: float = 65.0
MODERATE_RAIN_MM_HR: float = 35.0
EARTH_RADIUS_KM: float = 6371.0
MODERATE_FLOOD_PENALTY: float = 1.25

CYCLONE_SIMULATION_PRESET: dict[str, Any] = {
    "disaster_type": "CYCLONE",
    "target_zone_id": "ZONE-KKD",
    "target_lat": 16.9891,
    "target_lon": 82.2475,
    "supply_category": "WATER_LITERS",
    "quantity": 4000,
    "urgency": "CRITICAL",
    "wind_speed_kmh": 148.0,
    "rainfall_mm_hr": 115.0,
    "notes": "Severe Cyclone Vayu-IV landfall near Kakinada Coastal Shelter.",
}


class DisasterType(str, Enum):
    """Supported disaster event classifications."""

    CYCLONE = "CYCLONE"
    FLOOD = "FLOOD"
    EARTHQUAKE = "EARTHQUAKE"
    HEATWAVE = "HEATWAVE"
    LANDSLIDE = "LANDSLIDE"


class SupplyCategory(str, Enum):
    """Essential relief supply categories tracked across depots."""

    WATER_LITERS = "WATER_LITERS"
    MEDICAL_KITS = "MEDICAL_KITS"
    FOOD_RATIONS = "FOOD_RATIONS"
    SHELTER_TARPS = "SHELTER_TARPS"
    POWER_GENERATORS = "POWER_GENERATORS"


class UrgencyLevel(str, Enum):
    """Mission priority classification for incoming relief requests."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class SeverityLevel(str, Enum):
    """Weather hazard severity levels."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class VehicleStatus(str, Enum):
    """Operational availability states for fleet assets."""

    AVAILABLE = "AVAILABLE"
    EN_ROUTE = "EN_ROUTE"
    MAINTENANCE = "MAINTENANCE"


class ReliefRequest(BaseModel):
    """Validated incoming disaster relief dispatch request."""

    disaster_type: DisasterType = Field(..., description="Type of active disaster event.")
    target_zone_id: str | None = Field(
        default=None,
        max_length=32,
        description="Optional known zone identifier from the regional network.",
    )
    target_lat: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Target delivery latitude in decimal degrees [-90, 90].",
    )
    target_lon: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Target delivery longitude in decimal degrees [-180, 180].",
    )
    supply_category: SupplyCategory = Field(..., description="Essential supply category required.")
    quantity: int = Field(
        ...,
        gt=0,
        le=1_000_000,
        description="Positive unit quantity of relief supplies requested.",
    )
    urgency: UrgencyLevel = Field(
        default=UrgencyLevel.HIGH,
        description="Mission urgency tier.",
    )
    wind_speed_kmh: float | None = Field(
        default=None,
        ge=0.0,
        le=450.0,
        description="Optional observed wind speed telemetry in km/h.",
    )
    rainfall_mm_hr: float | None = Field(
        default=None,
        ge=0.0,
        le=500.0,
        description="Optional observed rainfall intensity in mm/hr.",
    )
    notes: str = Field(
        default="",
        max_length=500,
        description="Optional field commander context or instructions.",
    )


class BlockedRoadInfo(BaseModel):
    """Details of a road segment flagged impassable by the Weather Agent."""

    road_id: str
    road_name: str
    reason: str
    flood_risk: str


class WeatherReport(BaseModel):
    """Output produced by the Weather Intelligence Agent."""

    agent_name: str = "Weather Intelligence Agent"
    severity: SeverityLevel
    wind_speed_kmh: float
    rainfall_mm_hr: float
    storm_surge_m: float
    visibility_km: float
    blocked_roads: list[str]
    blocked_road_details: list[BlockedRoadInfo]
    hazard_summary: str
    ai_mode: Literal["gemini-live", "deterministic-fallback"]


class WarehouseAllocation(BaseModel):
    """Supply reservation from a specific relief depot."""

    warehouse_id: str
    warehouse_name: str
    node_id: str
    allocated_quantity: int
    available_before: int
    remaining_after: int
    distance_to_target_km: float


class InventoryPlan(BaseModel):
    """Output produced by the Inventory Allocation Agent."""

    agent_name: str = "Inventory Allocation Agent"
    supply_category: SupplyCategory
    requested_quantity: int
    total_allocated: int
    shortfall: int
    primary_warehouse_id: str
    primary_warehouse_name: str
    allocations: list[WarehouseAllocation]
    allocation_rationale: str
    ai_mode: Literal["gemini-live", "deterministic-fallback"]


class Waypoint(BaseModel):
    """Geographic coordinate node along a computed delivery route."""

    node_id: str
    name: str
    lat: float
    lon: float
    node_type: str


class RoutePlan(BaseModel):
    """Output produced by the Safe Routing Agent."""

    agent_name: str = "Safe Routing Agent"
    origin_node: str
    destination_node: str
    route_status: Literal["SAFE_PATH_FOUND", "NO_SAFE_PATH"]
    route_nodes: list[str]
    route_road_ids: list[str]
    route_road_names: list[str]
    waypoints: list[Waypoint]
    total_distance_km: float
    estimated_eta_minutes: int
    avoided_blocked_roads: list[str]
    detour_overhead_km: float
    route_advisory: str
    ai_mode: Literal["gemini-live", "deterministic-fallback"]


class AssignedVehicle(BaseModel):
    """Fleet vehicle assigned to execute a relief mission."""

    vehicle_id: str
    vehicle_name: str
    vehicle_type: str
    capacity_units: int
    driver_name: str
    driver_contact: str
    starting_node: str


class DriverAlert(BaseModel):
    """Actionable field alert transmitted to an assigned convoy driver."""

    vehicle_id: str
    driver_name: str
    driver_contact: str
    priority: UrgencyLevel
    message: str
    checkpoints: list[str]


class DispatchOrder(BaseModel):
    """Output produced by the Autonomous Dispatch Agent."""

    agent_name: str = "Autonomous Dispatch Agent"
    order_id: str
    mission_status: Literal["DISPATCHED", "HOLD_NO_SAFE_ROUTE", "PARTIAL_DISPATCH"]
    assigned_vehicles: list[AssignedVehicle]
    driver_alerts: list[DriverAlert]
    mission_briefing: str
    ai_mode: Literal["gemini-live", "deterministic-fallback"]


class AgentLogEntry(BaseModel):
    """Structured timeline event recorded during swarm execution."""

    timestamp_utc: str
    agent: str
    stage: str
    status: Literal["COMPLETED", "WARNING", "FALLBACK"]
    ai_mode: Literal["gemini-live", "deterministic-fallback"]
    message: str


class SwarmResponse(BaseModel):
    """Complete 4-agent orchestration payload returned to the client."""

    request: ReliefRequest
    weather_report: WeatherReport
    inventory_plan: InventoryPlan
    route_plan: RoutePlan
    dispatch_order: DispatchOrder
    agent_logs: list[AgentLogEntry]
    execution_time_ms: float
    ai_mode: Literal["gemini-live", "deterministic-fallback"]


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: Literal["healthy"]
    service: str
    version: str
    model: str
    gemini_configured: bool


def configure_logging() -> None:
    """Configure structured application logging if not already initialized."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometers between two coordinates.

    Args:
        lat1: Origin latitude in decimal degrees.
        lon1: Origin longitude in decimal degrees.
        lat2: Destination latitude in decimal degrees.
        lon2: Destination longitude in decimal degrees.

    Returns:
        Distance in kilometers rounded to two decimal places.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a_val = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c_val = 2.0 * math.atan2(math.sqrt(a_val), math.sqrt(1.0 - a_val))
    return round(EARTH_RADIUS_KM * c_val, 2)


@functools.lru_cache(maxsize=1)
def get_gemini_client() -> genai.Client | None:
    """Initialize and cache the Google GenAI client from environment config.

    Reads ``GEMINI_API_KEY`` strictly from ``os.environ.get("GEMINI_API_KEY")``.

    Returns:
        Cached ``genai.Client`` instance if an API key is configured, else ``None``.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


@functools.lru_cache(maxsize=1)
def load_mock_state() -> dict[str, Any]:
    """Load and cache the regional emergency logistics state from JSON.

    Returns:
        Parsed dictionary containing regional nodes, roads, warehouses,
        vehicles, and baseline weather telemetry.
    """
    with DATA_FILE_PATH.open("r", encoding="utf-8") as state_file:
        data: dict[str, Any] = json.load(state_file)
    return data
