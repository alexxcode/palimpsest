"""
Batch E2E runner for Alternative Data — CapEx & Construction Velocity.

Runs 4 consecutive annual Sentinel-2 change-detection windows over
Dubai Creek Harbour using the existing Palimpsest services (Earth Engine,
GCS, ChangeDetector, BigQuery), with idempotency against the
capex_velocity_series view.

Usage:
    python scripts/run_capex_series.py
    python scripts/run_capex_series.py --force
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pyproj
import pyproj.datadir
import shapely.geometry
import shapely.ops

# Override any stale system-wide PROJ_LIB / PROJ_DATA (e.g., old PostGIS proj.db)
# with pyproj's bundled PROJ database before rasterio/GDAL opens GeoTIFFs.
_proj_dir = pyproj.datadir.get_data_dir()
os.environ["PROJ_DATA"] = _proj_dir
os.environ["PROJ_LIB"] = _proj_dir

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.logging import configure_logging
from app.schemas.analytics import VelocityPeriod, VelocitySeriesResponse
from app.services.detector import ChangeDetector
from app.services.earth_engine import _export_to_gcs, _init_ee, get_sentinel2_pair
from app.services.postprocessor import clean_mask, compute_stats, mask_to_polygons
from app.services.preprocessor import apply_cloud_mask, normalize_pair
from app.services.storage import (
    get_velocity_series,
    load_geotiff_from_gcs,
    save_detection,
    upload_mask_to_gcs,
)

configure_logging(settings.log_level)
logger = logging.getLogger("capex_batch")

AREA_NAME = "Dubai Creek Harbour"
# Exact bbox from demo/map/app.js
BBOX = [55.318, 25.178, 55.378, 25.228]
MAX_CLOUD_PCT = 15.0

ANNUAL_WINDOWS: list[tuple[date, date]] = [
    (date(2018, 1, 15), date(2019, 1, 15)),
    (date(2019, 1, 15), date(2020, 1, 15)),
    (date(2020, 1, 15), date(2021, 1, 15)),
    (date(2021, 1, 15), date(2022, 1, 15)),
]

OUTPUT_JSON = Path("eval/results/capex_dubai_creek.json")


def _aoi_area_m2(bbox: list[float]) -> float:
    lon_min, lat_min, lon_max, lat_max = bbox
    lat_c = math.radians((lat_min + lat_max) / 2)
    dy = abs(lat_max - lat_min) * 111_111.0
    dx = abs(lon_max - lon_min) * 111_111.0 * math.cos(lat_c)
    return dx * dy


def _window_exists(
    existing_periods: list[dict],
    target_before: date,
    target_after: date,
    tolerance_days: int = 35,
) -> dict | None:
    """Return matching existing period if actual dates fall within ±tolerance_days."""
    for row in existing_periods:
        d_b = date.fromisoformat(row["date_before"])
        d_a = date.fromisoformat(row["date_after"])
        if (
            abs((d_b - target_before).days) <= tolerance_days
            and abs((d_a - target_after).days) <= tolerance_days
        ):
            return row
    return None


def _mosaic_full_coverage_if_partial(
    raw: np.ndarray,
    transform,
    crs,
    actual_date: date,
    tag: str,
) -> tuple[np.ndarray, object, object, str | None]:
    """
    If a single MGRS tile only partially covers the AOI (>20% SCL==0 nodata,
    e.g. an adjacent tile edge like 40RCP on Dubai Creek Harbour), select the
    alternate Sentinel-2 MGRS tile acquired on the same pass date (preserving
    native UTM CRS and exact pixel alignment) without modifying app/services/.
    """
    scl = raw[4].astype(np.uint8)
    nodata_frac = float((scl == 0).mean())
    if nodata_frac <= 0.20:
        return raw, transform, crs, None

    import ee
    from datetime import timedelta

    logger.warning(
        "Scene %s (%s) has %.1f%% SCL=0 nodata (partial MGRS tile) — "
        "selecting alternate same-day MGRS tile for full UTM-aligned AOI coverage.",
        actual_date, tag, nodata_frac * 100,
    )
    _init_ee()
    geom = ee.Geometry.Rectangle(BBOX)
    start = actual_date.isoformat()
    end = (actual_date + timedelta(days=1)).isoformat()
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(geom)
        .filterDate(start, end)
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    n_imgs = col.size().getInfo()
    if n_imgs < 2:
        logger.warning("No alternate same-day tile available for %s; keeping original.", actual_date)
        return raw, transform, crs, None

    # Index 0 was the partial tile picked by lowest cloud %; try subsequent tiles on the same pass
    img_list = col.toList(n_imgs)
    for idx in range(1, n_imgs):
        alt_img = ee.Image(img_list.get(idx))
        new_uri = _export_to_gcs(alt_img, geom, f"{tag}_fulltile_{uuid.uuid4().hex[:8]}")
        new_raw, new_transform, new_crs = load_geotiff_from_gcs(new_uri)
        new_nodata = float((new_raw[4].astype(np.uint8) == 0).mean())
        logger.info("Alternate same-day tile #%d nodata=%.1f%% crs=%s shape=%s", idx, new_nodata * 100, new_crs.to_epsg(), new_raw.shape)
        if new_nodata <= 0.20:
            return new_raw, new_transform, new_crs, new_uri

    return raw, transform, crs, None


def _run_window(detector: ChangeDetector, target_before: date, target_after: date) -> str:
    t0 = time.time()
    detection_id = uuid.uuid4().hex
    logger.info(
        "Running window %s → %s (detection_id=%s)",
        target_before, target_after, detection_id,
    )

    # 1. Earth Engine Sentinel-2 retrieval (±15 days keeps all annual endpoints cleanly in January)
    pair = get_sentinel2_pair(
        bbox=BBOX,
        date_before=target_before,
        date_after=target_after,
        max_cloud_pct=MAX_CLOUD_PCT,
        search_window_days=15,
    )

    # 2. Load GeoTIFFs from GCS (B2, B3, B4, B8, SCL); mosaic same-day tiles if partial MGRS swath
    before_raw, before_transform, before_crs = load_geotiff_from_gcs(pair.gcs_uri_before)
    before_raw, before_transform, before_crs, alt_b = _mosaic_full_coverage_if_partial(
        before_raw, before_transform, before_crs, pair.date_before_actual, "before"
    )
    if alt_b:
        pair.gcs_uri_before = alt_b

    after_raw, after_transform, after_crs = load_geotiff_from_gcs(pair.gcs_uri_after)
    after_raw, _, _, alt_a = _mosaic_full_coverage_if_partial(
        after_raw, after_transform, after_crs, pair.date_after_actual, "after"
    )
    if alt_a:
        pair.gcs_uri_after = alt_a

    before_spec = before_raw[:4].transpose(1, 2, 0)
    before_scl = before_raw[4].astype(np.uint8)
    after_spec = after_raw[:4].transpose(1, 2, 0)
    after_scl = after_raw[4].astype(np.uint8)

    # 3. Normalise & cloud-mask
    b_norm, a_norm = normalize_pair(
        before_spec.astype(np.uint16),
        after_spec.astype(np.uint16),
    )
    b_masked = apply_cloud_mask(b_norm, before_scl)
    a_masked = apply_cloud_mask(a_norm, after_scl)

    # 4. ChangeFormer inference
    mask, max_proba = detector.predict_large_debug(b_masked, a_masked)
    logger.info(
        "Window %s → %s  max_proba=%.4f  threshold=%.2f  raw_changed_px=%d",
        pair.date_before_actual, pair.date_after_actual,
        max_proba, settings.confidence_threshold, int(mask.sum()),
    )

    # 5. Postprocess & upload mask
    mask_clean = clean_mask(mask, min_area_px=settings.min_change_area_px)
    polygons = mask_to_polygons(mask_clean, before_transform)
    stats = compute_stats(polygons, _aoi_area_m2(BBOX))
    mask_uri = upload_mask_to_gcs(mask_clean, before_transform, before_crs, detection_id)

    # 6. Reproject polygons to WGS-84 WKT for BigQuery GEOGRAPHY
    if polygons:
        shapes = [shapely.geometry.shape(f["geometry"]) for f in polygons]
        union = shapely.ops.unary_union(shapes)
        epsg = before_crs.to_epsg() if hasattr(before_crs, "to_epsg") else None
        src_crs = pyproj.CRS.from_epsg(epsg) if epsg else pyproj.CRS.from_wkt(before_crs.to_wkt())
        wgs84 = pyproj.CRS("EPSG:4326")
        if src_crs != wgs84:
            project = pyproj.Transformer.from_crs(src_crs, wgs84, always_xy=True).transform
            union = shapely.ops.transform(project, union)
        union = shapely.ops.orient(union, sign=1.0)
        wkt = union.wkt
    else:
        wkt = None

    # 7. Persist detection in BigQuery
    save_detection(
        detection_id,
        {
            "detection_id": detection_id,
            "area_name": AREA_NAME,
            "date_before": pair.date_before_actual.isoformat(),
            "date_after": pair.date_after_actual.isoformat(),
            "change_area_m2": stats["change_area_m2"],
            "change_pct": stats["change_pct"],
            "geometry": wkt,
            "confidence_score": None,
            "gcs_uri_before": pair.gcs_uri_before,
            "gcs_uri_after": pair.gcs_uri_after,
            "gcs_uri_mask": mask_uri,
            "model_version": ChangeDetector.MODEL_VERSION,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    elapsed = round(time.time() - t0, 1)
    logger.info(
        "Completed %s → %s in %.1fs  area=%.2f ha  polygons=%d",
        pair.date_before_actual, pair.date_after_actual,
        elapsed, stats["change_area_m2"] / 10_000.0, stats["polygon_count"],
    )
    return detection_id


def _print_summary(response: VelocitySeriesResponse) -> None:
    print(f"\n=== CapEx Velocity Series: {response.area_name} ===")
    print(
        f"{'Window':<25} {'Area (ha)':>10} {'Cumul (ha)':>11} "
        f"{'Change %':>9} {'YoY %':>8} {'Momentum':<14} {'Detection ID'}"
    )
    print("-" * 104)
    for p in response.periods:
        window = f"{p.date_before} -> {p.date_after}"
        yoy = f"{p.yoy_velocity_pct:+.1f}%" if p.yoy_velocity_pct is not None else "—"
        print(
            f"{window:<25} {p.period_change_ha:>10.2f} {p.cumulative_change_ha:>11.2f} "
            f"{p.change_pct:>8.2f}% {yoy:>8} {p.momentum_signal:<14} {p.detection_id}"
        )
    print("-" * 104)
    print(
        f"Periods: {response.period_count} | "
        f"Total cumulative change: {response.total_cumulative_ha:.2f} ha | "
        f"Latest momentum: {response.latest_momentum_signal}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CapEx Velocity batch series for Dubai Creek Harbour")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run all 4 windows even if matching detections already exist in capex_velocity_series.",
    )
    args = parser.parse_args()

    logger.info(
        "Config: checkpoint=%s  threshold=%.2f  patch_size=%d  tta=%s",
        settings.model_checkpoint_path,
        settings.confidence_threshold,
        settings.patch_size,
        settings.tta_enabled,
    )

    existing = [] if args.force else get_velocity_series(AREA_NAME, include_geometry=False)
    pending: list[tuple[date, date]] = []
    for d_before, d_after in ANNUAL_WINDOWS:
        match = _window_exists(existing, d_before, d_after)
        if match and not args.force:
            logger.info(
                "Skipping %s → %s — already exists in BigQuery (detection_id=%s, %s → %s, %.2f ha)",
                d_before, d_after, match["detection_id"],
                match["date_before"], match["date_after"], match["period_change_ha"],
            )
        else:
            pending.append((d_before, d_after))

    if pending:
        logger.info("Loading ChangeDetector once for %d window(s) ...", len(pending))
        detector = ChangeDetector()
        for d_before, d_after in pending:
            _run_window(detector, d_before, d_after)
        # Brief pause so BigQuery streaming buffer is visible to the view query
        time.sleep(2)
    else:
        logger.info("All 4 windows already present in capex_velocity_series (use --force to re-run).")

    rows = get_velocity_series(AREA_NAME, include_geometry=False)
    if not rows:
        raise RuntimeError(f"No rows returned from capex_velocity_series for '{AREA_NAME}'")

    periods = [VelocityPeriod(**r) for r in rows]
    response = VelocitySeriesResponse(
        area_name=AREA_NAME,
        period_count=len(periods),
        total_cumulative_ha=periods[-1].cumulative_change_ha,
        latest_momentum_signal=periods[-1].momentum_signal,
        periods=periods,
    )

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(response.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _print_summary(response)
    print(f"\nSaved JSON to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
