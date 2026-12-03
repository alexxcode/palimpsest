"""
POST /api/v1/triage — Automated claims-triage orchestrator.

Combines:
1. Standard satellite change-detection pipeline (detect).
2. Spatial intersection in BigQuery against monitored_assets.
3. Optional Gemini contextual analysis (ChangeAnalyst).
4. Optional Slack webhook notification (send_triage_alert).
"""
from __future__ import annotations

import logging
import re
import time

from fastapi import APIRouter, HTTPException, Request

from app.schemas.response import DetectResponse
from app.schemas.triage import ImpactedAsset, TriageRequest, TriageResponse
from app.services.analyst import ChangeAnalyst
from app.services.notifier import send_triage_alert
from app.services.storage import evaluate_asset_impact, get_detection_by_id

logger = logging.getLogger(__name__)
router = APIRouter(tags=["triage"])


async def _run_detection(payload: TriageRequest, request: Request) -> DetectResponse:
    from app.routes.detect import detect

    return await detect(payload, request)


@router.post("/triage", response_model=TriageResponse)
async def run_claims_triage(payload: TriageRequest, request: Request) -> TriageResponse:
    t0 = time.perf_counter()

    # 1. Execute standard detection pipeline (demo cache or EE -> Model -> BigQuery)
    detection = await _run_detection(payload, request)

    # 2. Spatial cross-check in BigQuery against monitored_assets
    raw_assets = evaluate_asset_impact(detection.detection_id)
    impacted_assets = [ImpactedAsset(**a) for a in raw_assets]

    total_at_risk = sum(a.insured_value_usd for a in impacted_assets)
    total_exposure = sum(a.estimated_exposure_usd for a in impacted_assets)

    # 3. Optional contextual analysis with Gemini
    ai_result: dict | None = None
    if payload.run_ai_analysis:
        det_row = get_detection_by_id(detection.detection_id)
        if det_row is not None:
            if detection.polygons:
                det_row["polygon_count"] = len(detection.polygons)
            try:
                analyst = ChangeAnalyst()
                ai_result = analyst.analyse(det_row)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("Triage AI analysis failed for detection %s", detection.detection_id)
                safe_msg = re.sub(r"key=[^\s'\"&]+", "key=***", str(exc))
                raise HTTPException(status_code=500, detail=f"Analysis failed: {safe_msg}") from exc

    response = TriageResponse(
        detection_id=detection.detection_id,
        area_name=payload.area_name,
        date_before_actual=detection.date_before_actual.isoformat(),
        date_after_actual=detection.date_after_actual.isoformat(),
        total_change_area_m2=detection.change_area_m2,
        impacted_asset_count=len(impacted_assets),
        total_insured_value_at_risk_usd=round(total_at_risk, 2),
        total_estimated_exposure_usd=round(total_exposure, 2),
        impacted_assets=impacted_assets,
        ai_analysis=ai_result,
        webhook_sent=False,
        processing_time_s=round(time.perf_counter() - t0, 2),
    )

    # 4. Optional Slack webhook notification
    if payload.notify_webhook and impacted_assets:
        response.webhook_sent = send_triage_alert(response)

    return response
