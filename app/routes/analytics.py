"""
GET /api/v1/analytics/velocity — CapEx & construction velocity time-series.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.schemas.analytics import VelocityPeriod, VelocitySeriesResponse
from app.services.storage import get_velocity_series

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/velocity", response_model=VelocitySeriesResponse)
def get_capex_velocity(
    area_name: str = Query(..., min_length=1, description="Monitored area name"),
    include_geometry: bool = Query(
        default=False,
        description="If True, includes GeoJSON change geometries per period.",
    ),
) -> VelocitySeriesResponse:
    rows = get_velocity_series(area_name=area_name, include_geometry=include_geometry)
    if not rows:
        raise HTTPException(
            status_code=404,
            detail=f"No velocity series records found for area '{area_name}'.",
        )

    periods = [VelocityPeriod(**row) for row in rows]
    latest = periods[-1]

    return VelocitySeriesResponse(
        area_name=area_name,
        period_count=len(periods),
        total_cumulative_ha=latest.cumulative_change_ha,
        latest_momentum_signal=latest.momentum_signal,
        periods=periods,
    )
