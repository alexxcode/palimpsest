CREATE OR REPLACE VIEW `project-8c7ca821-aa7a-45ea-88b.palimpsest_results.capex_velocity_series` AS
WITH deduplicated AS (
  SELECT
    detection_id,
    area_name,
    date_before,
    date_after,
    change_area_m2,
    change_pct,
    geometry,
    processed_at
  FROM `project-8c7ca821-aa7a-45ea-88b.palimpsest_results.change_detections`
  WHERE area_name IS NOT NULL
    -- Exclude multi-year demo snapshots (e.g. 5-year 2017->2022 preset) so YoY velocity compares comparable annual windows
    AND DATE_DIFF(date_after, date_before, DAY) <= 460
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY area_name, date_before, date_after
    ORDER BY processed_at DESC
  ) = 1
),
with_lags AS (
  SELECT
    *,
    ROUND(change_area_m2 / 10000.0, 2) AS period_change_ha,
    ROUND(
      SUM(change_area_m2 / 10000.0) OVER (
        PARTITION BY area_name
        ORDER BY date_after
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
      ), 2
    ) AS cumulative_change_ha,
    LAG(change_area_m2) OVER (
      PARTITION BY area_name
      ORDER BY date_after
    ) AS prev_change_area_m2
  FROM deduplicated
)
SELECT
  detection_id,
  area_name,
  date_before,
  date_after,
  period_change_ha,
  cumulative_change_ha,
  ROUND(change_pct, 2) AS change_pct,
  ROUND(
    SAFE_DIVIDE(change_area_m2 - prev_change_area_m2, prev_change_area_m2) * 100.0,
    1
  ) AS yoy_velocity_pct,
  CASE
    WHEN prev_change_area_m2 IS NULL THEN 'BASELINE'
    WHEN SAFE_DIVIDE(change_area_m2 - prev_change_area_m2, prev_change_area_m2) >= 0.15 THEN 'ACCELERATING'
    WHEN SAFE_DIVIDE(change_area_m2 - prev_change_area_m2, prev_change_area_m2) <= -0.15 THEN 'DECELERATING'
    ELSE 'STEADY'
  END AS momentum_signal,
  geometry
FROM with_lags
ORDER BY area_name, date_after;
