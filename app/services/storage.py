"""
Storage utilities.

  GCS  — load_geotiff_from_gcs(), upload_mask_to_gcs()
  BQ   — save_detection()
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from google.cloud import bigquery, storage

from app.core.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Parse 'gs://bucket/path/blob' → ('bucket', 'path/blob')."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    rest = uri[5:]
    bucket, _, blob = rest.partition("/")
    return bucket, blob


# ---------------------------------------------------------------------------
# GCS — read
# ---------------------------------------------------------------------------

def load_geotiff_from_gcs(gcs_uri: str) -> tuple[np.ndarray, object, object]:
    """
    Download a GeoTIFF from GCS and open it with rasterio.

    Returns
    -------
    data      : (bands, H, W) float32 — all bands in file order.
    transform : affine.Affine — pixel-to-CRS mapping.
    crs       : rasterio.crs.CRS.
    """
    bucket_name, blob_name = _parse_gcs_uri(gcs_uri)

    client = storage.Client(project=settings.gcp_project_id)
    bucket = client.bucket(bucket_name)
    blob   = bucket.blob(blob_name)

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        logger.info("Downloading %s ...", gcs_uri)
        blob.download_to_filename(tmp_path)

        with rasterio.open(tmp_path) as ds:
            data      = ds.read().astype(np.float32)   # (bands, H, W)
            transform = ds.transform
            crs       = ds.crs
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    logger.info("Loaded GeoTIFF: shape=%s  crs=%s", data.shape, crs.to_epsg() if crs else None)
    return data, transform, crs


# ---------------------------------------------------------------------------
# GCS — write
# ---------------------------------------------------------------------------

def upload_mask_to_gcs(
    mask:      np.ndarray,
    transform,
    crs,
    detection_id: str,
) -> str:
    """
    Write a binary change mask (H, W) uint8 as a single-band GeoTIFF to GCS.

    Returns the gs:// URI of the uploaded file.
    """
    blob_name = f"{settings.gcs_results_prefix}{detection_id}_mask.tif"
    uri       = f"gs://{settings.gcs_bucket_name}/{blob_name}"

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with rasterio.open(
            tmp_path, "w",
            driver="GTiff",
            height=mask.shape[0],
            width=mask.shape[1],
            count=1,
            dtype=np.uint8,
            crs=crs,
            transform=transform,
            compress="lzw",
        ) as ds:
            ds.write(mask[np.newaxis, ...])   # (1, H, W)

        client = storage.Client(project=settings.gcp_project_id)
        bucket = client.bucket(settings.gcs_bucket_name)
        blob   = bucket.blob(blob_name)
        blob.upload_from_filename(tmp_path, content_type="image/tiff")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    logger.info("Mask uploaded: %s", uri)
    return uri


# ---------------------------------------------------------------------------
# BigQuery
# ---------------------------------------------------------------------------

def save_detection(detection_id: str, payload: dict) -> None:
    """
    Insert one row into the BigQuery change_detections table.

    Expected payload keys (matching infra/bq_schema.json):
        detection_id, area_name, date_before, date_after,
        change_area_m2, change_pct,
        geometry  (WKT string for GEOGRAPHY column, or None),
        confidence_score, gcs_uri_before, gcs_uri_after,
        gcs_uri_mask, model_version, processed_at (ISO-8601 timestamp).

    Raises RuntimeError if BigQuery reports insertion errors.
    """
    client    = bigquery.Client(project=settings.gcp_project_id)
    table_ref = (
        f"{settings.gcp_project_id}"
        f".{settings.bq_dataset}"
        f".{settings.bq_table}"
    )

    errors = client.insert_rows_json(table_ref, [payload])
    if errors:
        raise RuntimeError(f"BigQuery insert errors for {detection_id}: {errors}")

    logger.info("Detection saved to BigQuery: %s", detection_id)


def get_detection_by_id(detection_id: str) -> dict | None:
    """
    Retrieve a stored detection row from BigQuery.
    Returns the first matching row as a dict, or None if not found.
    """
    client = bigquery.Client(project=settings.gcp_project_id)
    query  = (
        f"SELECT * FROM `{settings.gcp_project_id}"
        f".{settings.bq_dataset}.{settings.bq_table}` "
        f"WHERE detection_id = @detection_id LIMIT 1"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("detection_id", "STRING", detection_id)
        ]
    )
    rows = list(client.query(query, job_config=job_config).result())
    return dict(rows[0]) if rows else None


def evaluate_asset_impact(detection_id: str) -> list[dict]:
    """
    Spatially intersect a stored detection in BigQuery against the
    monitored_assets portfolio table using native GEOGRAPHY functions.
    """
    client = bigquery.Client(project=settings.gcp_project_id)
    detections_tbl = f"`{settings.gcp_project_id}.{settings.bq_dataset}.{settings.bq_table}`"
    assets_tbl = f"`{settings.gcp_project_id}.{settings.bq_dataset}.{settings.bq_assets_table}`"

    query = f"""
    WITH detection AS (
      SELECT detection_id, geometry
      FROM {detections_tbl}
      WHERE detection_id = @detection_id
        AND geometry IS NOT NULL
      LIMIT 1
    )
    SELECT
      a.asset_id,
      a.client_name,
      a.asset_type,
      a.policy_number,
      a.insured_value_usd,
      ROUND(ST_AREA(a.geometry), 2) AS asset_area_m2,
      ROUND(ST_AREA(ST_INTERSECTION(a.geometry, d.geometry)), 2) AS impacted_area_m2,
      ROUND(
        SAFE_DIVIDE(
          ST_AREA(ST_INTERSECTION(a.geometry, d.geometry)),
          ST_AREA(a.geometry)
        ) * 100,
        2
      ) AS impact_pct
    FROM {assets_tbl} a
    JOIN detection d
      ON ST_INTERSECTS(a.geometry, d.geometry)
    ORDER BY impact_pct DESC, a.insured_value_usd DESC
    """

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("detection_id", "STRING", detection_id),
        ]
    )
    rows = client.query(query, job_config=job_config).result()

    results: list[dict] = []
    for row in rows:
        impact_pct = float(row.impact_pct or 0.0)
        insured_val = float(row.insured_value_usd)
        if impact_pct >= 25.0:
            severity = "CRITICAL"
        elif impact_pct >= 10.0:
            severity = "HIGH"
        else:
            severity = "MODERATE"

        results.append({
            "asset_id": row.asset_id,
            "client_name": row.client_name,
            "asset_type": row.asset_type,
            "policy_number": row.policy_number,
            "insured_value_usd": insured_val,
            "asset_area_m2": float(row.asset_area_m2 or 0.0),
            "impacted_area_m2": float(row.impacted_area_m2 or 0.0),
            "impact_pct": impact_pct,
            "estimated_exposure_usd": round(insured_val * (impact_pct / 100.0), 2),
            "severity": severity,
        })
    return results


def get_velocity_series(
    area_name: str,
    include_geometry: bool = False,
) -> list[dict]:
    """
    Query the BigQuery capex_velocity_series view for a given area_name,
    ordered chronologically by date_after ASC.
    """
    import json

    client = bigquery.Client(project=settings.gcp_project_id)
    view_ref = f"`{settings.gcp_project_id}.{settings.bq_dataset}.{settings.bq_velocity_view}`"

    geom_col = ",\n      ST_ASGEOJSON(geometry) AS geojson" if include_geometry else ""
    query = f"""
    SELECT
      detection_id,
      area_name,
      date_before,
      date_after,
      period_change_ha,
      cumulative_change_ha,
      change_pct,
      yoy_velocity_pct,
      momentum_signal{geom_col}
    FROM {view_ref}
    WHERE area_name = @area_name
    ORDER BY date_after ASC
    """

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("area_name", "STRING", area_name),
        ]
    )
    rows = client.query(query, job_config=job_config).result()

    results: list[dict] = []
    for row in rows:
        item: dict = {
            "detection_id": row.detection_id,
            "date_before": row.date_before.isoformat() if hasattr(row.date_before, "isoformat") else str(row.date_before),
            "date_after": row.date_after.isoformat() if hasattr(row.date_after, "isoformat") else str(row.date_after),
            "period_change_ha": float(row.period_change_ha or 0.0),
            "cumulative_change_ha": float(row.cumulative_change_ha or 0.0),
            "change_pct": float(row.change_pct or 0.0),
            "yoy_velocity_pct": float(row.yoy_velocity_pct) if row.yoy_velocity_pct is not None else None,
            "momentum_signal": str(row.momentum_signal),
        }
        if include_geometry:
            raw_geojson = getattr(row, "geojson", None)
            item["geojson"] = json.loads(raw_geojson) if raw_geojson else None
        results.append(item)
    return results


# ---------------------------------------------------------------------------
# GCS — Demo Results Cache
# ---------------------------------------------------------------------------

def slugify_area_name(name: str) -> str:
    """Normalize an area name into a clean alphanumeric slug (e.g. 'Dubai Creek Harbour' -> 'dubai-creek-harbour')."""
    import re
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower())
    return cleaned.strip("-")


def get_cached_demo(slug: str) -> dict | None:
    """
    Fetch a pre-computed demo result from gs://{bucket}/demo_cache/{slug}.json.
    Returns the parsed dict if found, or None if no cache exists.
    """
    import json
    blob_name = f"demo_cache/{slug}.json"
    try:
        client = storage.Client(project=settings.gcp_project_id)
        bucket = client.bucket(settings.gcs_bucket_name)
        blob   = bucket.blob(blob_name)
        if not blob.exists():
            return None

        content = blob.download_as_text()
        return json.loads(content)
    except Exception as exc:
        logger.warning("Failed to fetch demo cache for '%s': %s", slug, exc)
        return None


def save_cached_demo(slug: str, data: dict) -> None:
    """
    Save a demo result dict as JSON into gs://{bucket}/demo_cache/{slug}.json.
    """
    import json
    blob_name = f"demo_cache/{slug}.json"
    try:
        client = storage.Client(project=settings.gcp_project_id)
        bucket = client.bucket(settings.gcs_bucket_name)
        blob   = bucket.blob(blob_name)
        blob.upload_from_string(
            json.dumps(data, default=str),
            content_type="application/json",
        )
        logger.info("Demo cache saved: gs://%s/%s", settings.gcs_bucket_name, blob_name)
    except Exception as exc:
        logger.warning("Failed to save demo cache for '%s': %s", slug, exc)

