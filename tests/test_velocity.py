"""
Unit tests for CapEx & Construction Velocity analytics endpoint:
- 200 OK with 3 mocked periods (validates period_count, total_cumulative_ha, latest_momentum_signal)
- 404 Not Found when area has no records
- 422 Unprocessable Entity when area_name query param is missing
"""
from __future__ import annotations

from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import analytics as analytics_route


def _build_client() -> TestClient:
    test_app = FastAPI()
    test_app.include_router(analytics_route.router, prefix="/api/v1")
    return TestClient(test_app)


def test_velocity_200_ok() -> None:
    mocked_periods = [
        {
            "detection_id": "det-2019",
            "date_before": "2018-01-15",
            "date_after": "2019-01-15",
            "period_change_ha": 120.5,
            "cumulative_change_ha": 120.5,
            "change_pct": 3.7,
            "yoy_velocity_pct": None,
            "momentum_signal": "BASELINE",
        },
        {
            "detection_id": "det-2020",
            "date_before": "2019-01-15",
            "date_after": "2020-01-15",
            "period_change_ha": 165.0,
            "cumulative_change_ha": 285.5,
            "change_pct": 5.1,
            "yoy_velocity_pct": 36.9,
            "momentum_signal": "ACCELERATING",
        },
        {
            "detection_id": "det-2021",
            "date_before": "2020-01-15",
            "date_after": "2021-01-15",
            "period_change_ha": 110.25,
            "cumulative_change_ha": 395.75,
            "change_pct": 3.4,
            "yoy_velocity_pct": -33.2,
            "momentum_signal": "DECELERATING",
        },
    ]

    with patch("app.routes.analytics.get_velocity_series", return_value=mocked_periods) as mock_fn:
        client = _build_client()
        resp = client.get(
            "/api/v1/analytics/velocity",
            params={"area_name": "Dubai Creek Harbour", "include_geometry": "false"},
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["area_name"] == "Dubai Creek Harbour"
    assert body["period_count"] == 3
    assert body["total_cumulative_ha"] == 395.75
    assert body["latest_momentum_signal"] == "DECELERATING"
    assert len(body["periods"]) == 3
    assert body["periods"][0]["yoy_velocity_pct"] is None
    mock_fn.assert_called_once_with(area_name="Dubai Creek Harbour", include_geometry=False)


def test_velocity_404_not_found() -> None:
    with patch("app.routes.analytics.get_velocity_series", return_value=[]):
        client = _build_client()
        resp = client.get(
            "/api/v1/analytics/velocity",
            params={"area_name": "Nonexistent Project"},
        )

    assert resp.status_code == 404


def test_velocity_422_missing_area_name() -> None:
    client = _build_client()
    resp = client.get("/api/v1/analytics/velocity")
    assert resp.status_code == 422
