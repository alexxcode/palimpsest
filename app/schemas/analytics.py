from typing import Literal

from pydantic import BaseModel

MomentumSignal = Literal["BASELINE", "ACCELERATING", "DECELERATING", "STEADY"]


class VelocityPeriod(BaseModel):
    detection_id: str
    date_before: str
    date_after: str
    period_change_ha: float
    cumulative_change_ha: float
    change_pct: float
    yoy_velocity_pct: float | None = None
    momentum_signal: MomentumSignal
    geojson: dict | None = None


class VelocitySeriesResponse(BaseModel):
    area_name: str
    period_count: int
    total_cumulative_ha: float
    latest_momentum_signal: MomentumSignal
    periods: list[VelocityPeriod]
