"""
Unit tests for automated claims triage:
- TriageRequest / TriageResponse / ImpactedAsset schema validation
- evaluate_asset_impact() severity classification & exposure math (mocked BigQuery)
- send_triage_alert() webhook formatting & opt-out when SLACK_WEBHOOK_URL is unset
- POST /api/v1/triage orchestration (detect -> spatial join -> optional Gemini -> optional webhook)
"""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import triage as triage_route
from app.schemas.response import DetectResponse
from app.schemas.triage import ImpactedAsset, TriageRequest, TriageResponse
from app.services.notifier import send_triage_alert
from app.services.storage import evaluate_asset_impact


def _sample_detection(detection_id: str = "2f03633f03fb4b8f903886ea3c709fb4") -> DetectResponse:
    return DetectResponse(
        detection_id=detection_id,
        date_before_actual=date(2023, 3, 10),
        date_after_actual=date(2023, 8, 17),
        change_area_m2=17_963_600.0,
        change_pct=25.4,
        polygons=[{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": []}}],
        gcs_uri_mask=f"gs://palimpsest-bucket/results/{detection_id}_mask.tif",
        model_version="changeformer-effb2-oscd-v1",
        processing_time_s=0.15,
    )


def _sample_impacted_rows() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            asset_id="AST-KHK-002",
            client_name="Dnipro AgriCorp",
            asset_type="Agricultural Facility",
            policy_number="POL-2023-9102",
            insured_value_usd=2_800_000.0,
            asset_area_m2=845_000.0,
            impacted_area_m2=662_311.0,
            impact_pct=78.38,
        ),
        SimpleNamespace(
            asset_id="AST-KHK-003",
            client_name="Kherson Energy Grid",
            asset_type="Substation",
            policy_number="POL-2023-7720",
            insured_value_usd=6_800_000.0,
            asset_area_m2=740_000.0,
            impacted_area_m2=90_724.0,
            impact_pct=12.26,
        ),
        SimpleNamespace(
            asset_id="AST-KHK-004",
            client_name="Tavria Cold Storage",
            asset_type="Distribution Hub",
            policy_number="POL-2023-6415",
            insured_value_usd=3_200_000.0,
            asset_area_m2=760_000.0,
            impacted_area_m2=47_044.0,
            impact_pct=6.19,
        ),
    ]


def test_evaluate_asset_impact_severity_and_exposure() -> None:
    mock_client = MagicMock()
    mock_client.query.return_value.result.return_value = _sample_impacted_rows()

    with patch("app.services.storage.bigquery.Client", return_value=mock_client):
        results = evaluate_asset_impact("2f03633f03fb4b8f903886ea3c709fb4")

    assert len(results) == 3
    assert results[0]["severity"] == "CRITICAL"
    assert results[0]["estimated_exposure_usd"] == round(2_800_000.0 * 0.7838, 2)
    assert results[1]["severity"] == "HIGH"
    assert results[1]["estimated_exposure_usd"] == round(6_800_000.0 * 0.1226, 2)
    assert results[2]["severity"] == "MODERATE"
    assert results[2]["estimated_exposure_usd"] == round(3_200_000.0 * 0.0619, 2)


def test_notifier_noop_when_webhook_unset() -> None:
    triage = TriageResponse(
        detection_id="det-1",
        area_name="Kakhovka Flood",
        date_before_actual="2023-03-10",
        date_after_actual="2023-08-17",
        total_change_area_m2=1000.0,
        impacted_asset_count=0,
        total_insured_value_at_risk_usd=0.0,
        total_estimated_exposure_usd=0.0,
        impacted_assets=[],
        ai_analysis=None,
        webhook_sent=False,
        processing_time_s=0.1,
    )
    with patch("app.services.notifier.settings.slack_webhook_url", None):
        assert send_triage_alert(triage) is False


def test_notifier_posts_formatted_payload() -> None:
    asset = ImpactedAsset(
        asset_id="AST-KHK-002",
        client_name="Dnipro AgriCorp",
        asset_type="Agricultural Facility",
        policy_number="POL-2023-9102",
        insured_value_usd=2_800_000.0,
        asset_area_m2=845_000.0,
        impacted_area_m2=662_311.0,
        impact_pct=78.38,
        estimated_exposure_usd=2_194_640.0,
        severity="CRITICAL",
    )
    triage = TriageResponse(
        detection_id="det-1",
        area_name="Kakhovka Flood",
        date_before_actual="2023-03-10",
        date_after_actual="2023-08-17",
        total_change_area_m2=17_963_600.0,
        impacted_asset_count=1,
        total_insured_value_at_risk_usd=2_800_000.0,
        total_estimated_exposure_usd=2_194_640.0,
        impacted_assets=[asset],
        ai_analysis={"confidence": "HIGH", "summary": "Flooding linked to dam breach."},
        webhook_sent=False,
        processing_time_s=0.5,
    )

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None

    with (
        patch("app.services.notifier.settings.slack_webhook_url", "https://hooks.slack.com/services/T/B/X"),
        patch("app.services.notifier.httpx.post", return_value=mock_resp) as mock_post,
    ):
        assert send_triage_alert(triage) is True
        mock_post.assert_called_once()
        sent_text = mock_post.call_args.kwargs["json"]["text"]
        assert "Dnipro AgriCorp" in sent_text
        assert "CRITICAL" in sent_text
        assert "Flooding linked to dam breach." in sent_text


def test_triage_endpoint_orchestration() -> None:
    test_app = FastAPI()
    test_app.include_router(triage_route.router, prefix="/api/v1")

    sample_assets = [
        {
            "asset_id": "AST-KHK-002",
            "client_name": "Dnipro AgriCorp",
            "asset_type": "Agricultural Facility",
            "policy_number": "POL-2023-9102",
            "insured_value_usd": 2_800_000.0,
            "asset_area_m2": 845_000.0,
            "impacted_area_m2": 662_311.0,
            "impact_pct": 78.38,
            "estimated_exposure_usd": 2_194_640.0,
            "severity": "CRITICAL",
        }
    ]
    sample_ai = {
        "detection_id": "2f03633f03fb4b8f903886ea3c709fb4",
        "location": "Kherson Oblast, Ukraine",
        "summary": "Extensive flooding following Kakhovka dam collapse.",
        "analysis": "Detailed analysis.",
        "likely_causes": ["Dam breach flooding"],
        "confidence": "HIGH",
        "context_used": [],
        "generated_at": "2026-12-03T14:00:00Z",
    }

    async def fake_detect(payload, request):
        assert isinstance(payload, TriageRequest)
        return _sample_detection()

    with (
        patch("app.routes.triage._run_detection", side_effect=fake_detect),
        patch("app.routes.triage.evaluate_asset_impact", return_value=sample_assets),
        patch("app.routes.triage.get_detection_by_id", return_value={"detection_id": "2f03633f03fb4b8f903886ea3c709fb4"}),
        patch("app.routes.triage.ChangeAnalyst") as mock_analyst_cls,
        patch("app.routes.triage.send_triage_alert", return_value=True) as mock_notify,
    ):
        mock_analyst_cls.return_value.analyse.return_value = sample_ai
        client = TestClient(test_app)
        resp = client.post(
            "/api/v1/triage",
            json={
                "bbox": [33.46, 47.00, 33.57, 47.08],
                "date_before": "2023-04-01",
                "date_after": "2023-08-01",
                "max_cloud_pct": 30.0,
                "area_name": "Kakhovka Flood",
                "run_ai_analysis": True,
                "notify_webhook": True,
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["detection_id"] == "2f03633f03fb4b8f903886ea3c709fb4"
    assert body["impacted_asset_count"] == 1
    assert body["total_insured_value_at_risk_usd"] == 2_800_000.0
    assert body["total_estimated_exposure_usd"] == 2_194_640.0
    assert body["ai_analysis"]["confidence"] == "HIGH"
    assert body["webhook_sent"] is True
    mock_notify.assert_called_once()
