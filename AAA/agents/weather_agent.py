"""Weather Intelligence Agent.

Monitors regional meteorological telemetry, classifies disaster severity,
identifies flood-prone or storm-surge-impacted road segments, and synthesizes
actionable hazard advisories via Google Gemini with deterministic fallback.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents import call_gemini_json
from config import (
    CRITICAL_RAIN_MM_HR,
    CRITICAL_WIND_KMH,
    HIGH_RAIN_MM_HR,
    HIGH_WIND_KMH,
    MODERATE_RAIN_MM_HR,
    MODERATE_WIND_KMH,
    BlockedRoadInfo,
    ReliefRequest,
    SeverityLevel,
    WeatherReport,
)

logger = logging.getLogger(__name__)

_SYSTEM_INSTRUCTION = (
    "You are the Weather Intelligence Agent in an autonomous emergency logistics swarm. "
    "Analyze meteorological telemetry and road flood risks. Respond strictly as JSON with "
    "keys: 'hazard_summary' (concise 1-2 sentence operational brief) and "
    "'recommended_caution' (string)."
)


def _classify_severity(
    wind_speed_kmh: float,
    rainfall_mm_hr: float,
    storm_surge_m: float,
) -> SeverityLevel:
    """Classify overall weather hazard severity from telemetry thresholds."""
    if (
        wind_speed_kmh >= CRITICAL_WIND_KMH
        or rainfall_mm_hr >= CRITICAL_RAIN_MM_HR
        or storm_surge_m >= 2.5
    ):
        return SeverityLevel.CRITICAL
    if (
        wind_speed_kmh >= HIGH_WIND_KMH
        or rainfall_mm_hr >= HIGH_RAIN_MM_HR
        or storm_surge_m >= 1.5
    ):
        return SeverityLevel.HIGH
    if wind_speed_kmh >= MODERATE_WIND_KMH or rainfall_mm_hr >= MODERATE_RAIN_MM_HR:
        return SeverityLevel.MODERATE
    return SeverityLevel.LOW


def _evaluate_blocked_roads(
    roads: list[dict[str, Any]],
    severity: SeverityLevel,
    rainfall_mm_hr: float,
    wind_speed_kmh: float,
) -> tuple[list[str], list[BlockedRoadInfo]]:
    """Flag road segments that must be closed due to flood or storm surge risk."""
    blocked_ids: list[str] = []
    blocked_details: list[BlockedRoadInfo] = []

    high_risk_closed = severity in (SeverityLevel.CRITICAL, SeverityLevel.HIGH) or (
        severity == SeverityLevel.MODERATE and rainfall_mm_hr >= 75.0
    )

    for road in roads:
        flood_risk = str(road.get("flood_risk", "LOW")).upper()
        if high_risk_closed and flood_risk == "HIGH":
            road_id = str(road["road_id"])
            road_name = str(road["name"])
            elevation = road.get("elevation_m", 0)
            reason = (
                f"Coastal inundation & wind hazard ({wind_speed_kmh:.0f} km/h, "
                f"{rainfall_mm_hr:.0f} mm/hr; elevation {elevation}m)"
            )
            blocked_ids.append(road_id)
            blocked_details.append(
                BlockedRoadInfo(
                    road_id=road_id,
                    road_name=road_name,
                    reason=reason,
                    flood_risk=flood_risk,
                )
            )

    return blocked_ids, blocked_details


async def analyze_weather(
    request: ReliefRequest,
    state: dict[str, Any],
) -> WeatherReport:
    """Analyze disaster weather telemetry and flag impassable road segments.

    Args:
        request: Validated incoming disaster relief request.
        state: Regional network, warehouse, and telemetry snapshot.

    Returns:
        Structured ``WeatherReport`` containing severity classification,
        blocked road identifiers, and an AI or deterministic hazard summary.
    """
    telemetry_map = state.get("weather_telemetry", {})
    baseline = telemetry_map.get(
        request.disaster_type.value,
        {
            "wind_speed_kmh": 35.0,
            "rainfall_mm_hr": 20.0,
            "storm_surge_m": 0.0,
            "visibility_km": 6.0,
        },
    )

    wind_speed = (
        request.wind_speed_kmh
        if request.wind_speed_kmh is not None
        else float(baseline["wind_speed_kmh"])
    )
    rainfall = (
        request.rainfall_mm_hr
        if request.rainfall_mm_hr is not None
        else float(baseline["rainfall_mm_hr"])
    )
    storm_surge = float(baseline.get("storm_surge_m", 0.0))
    visibility = float(baseline.get("visibility_km", 5.0))

    severity = _classify_severity(wind_speed, rainfall, storm_surge)
    blocked_ids, blocked_details = _evaluate_blocked_roads(
        roads=state.get("roads", []),
        severity=severity,
        rainfall_mm_hr=rainfall,
        wind_speed_kmh=wind_speed,
    )

    deterministic_summary = (
        f"{severity.value} {request.disaster_type.value} conditions detected "
        f"(winds {wind_speed:.0f} km/h, rainfall {rainfall:.0f} mm/hr, "
        f"storm surge {storm_surge:.1f} m). "
        f"{len(blocked_ids)} high-risk coastal road(s) closed to relief convoys."
    )

    prompt = json.dumps(
        {
            "disaster_type": request.disaster_type.value,
            "target_coordinates": {"lat": request.target_lat, "lon": request.target_lon},
            "severity": severity.value,
            "wind_speed_kmh": wind_speed,
            "rainfall_mm_hr": rainfall,
            "storm_surge_m": storm_surge,
            "visibility_km": visibility,
            "blocked_roads": [detail.model_dump() for detail in blocked_details],
        }
    )

    gemini_result = await call_gemini_json(
        agent_name="weather_agent",
        system_instruction=_SYSTEM_INSTRUCTION,
        prompt=prompt,
    )

    ai_mode: str = "deterministic-fallback"
    hazard_summary = deterministic_summary

    if gemini_result and isinstance(gemini_result.get("hazard_summary"), str):
        candidate = gemini_result["hazard_summary"].strip()
        if candidate:
            hazard_summary = candidate
            ai_mode = "gemini-live"
    else:
        logger.info(
            "Weather agent completed using deterministic rules | severity=%s blocked=%d",
            severity.value,
            len(blocked_ids),
        )

    return WeatherReport(
        severity=severity,
        wind_speed_kmh=round(wind_speed, 1),
        rainfall_mm_hr=round(rainfall, 1),
        storm_surge_m=round(storm_surge, 2),
        visibility_km=round(visibility, 1),
        blocked_roads=blocked_ids,
        blocked_road_details=blocked_details,
        hazard_summary=hazard_summary,
        ai_mode=ai_mode,  # type: ignore[arg-type]
    )
