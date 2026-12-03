from pydantic import BaseModel, Field

from app.schemas.request import DetectRequest


class TriageRequest(DetectRequest):
    run_ai_analysis: bool = Field(
        default=True,
        description="If True, runs the Gemini analyst agent to contextualise the event.",
    )
    notify_webhook: bool = Field(
        default=False,
        description="If True and SLACK_WEBHOOK_URL is configured, posts a formatted triage alert.",
    )


class ImpactedAsset(BaseModel):
    asset_id: str
    client_name: str
    asset_type: str | None = None
    policy_number: str | None = None
    insured_value_usd: float
    asset_area_m2: float
    impacted_area_m2: float
    impact_pct: float
    estimated_exposure_usd: float
    severity: str


class TriageResponse(BaseModel):
    detection_id: str
    area_name: str | None = None
    date_before_actual: str
    date_after_actual: str
    total_change_area_m2: float
    impacted_asset_count: int
    total_insured_value_at_risk_usd: float
    total_estimated_exposure_usd: float
    impacted_assets: list[ImpactedAsset]
    ai_analysis: dict | None = None
    webhook_sent: bool = False
    processing_time_s: float
