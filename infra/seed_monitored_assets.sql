-- Synthetic insured asset portfolio for Claims Triage demo (Kakhovka Flood + Beirut Port)
-- 8 assets per zone: 4 overlapping detected change polygons (CRITICAL / HIGH / MODERATE)
-- and 4 non-impacted control assets inside the same bbox to verify spatial filtering.

DELETE FROM `project-8c7ca821-aa7a-45ea-88b.palimpsest_results.monitored_assets`
WHERE TRUE;

INSERT INTO `project-8c7ca821-aa7a-45ea-88b.palimpsest_results.monitored_assets`
  (asset_id, client_name, asset_type, policy_number, insured_value_usd, geometry)
VALUES
  -- ── Kakhovka Flood Zone (bbox: [33.46, 47.00, 33.57, 47.08]) ─────────────
  -- Impacted assets (4)
  (
    'AST-KHK-001',
    'Black Sea Grain Logistics',
    'Warehouse / Silo',
    'POL-2023-8841',
    4500000.0,
    ST_GEOGFROMTEXT('POLYGON((33.490 47.064, 33.504 47.064, 33.504 47.074, 33.490 47.074, 33.490 47.064))')
  ),
  (
    'AST-KHK-002',
    'Dnipro AgriCorp',
    'Agricultural Facility',
    'POL-2023-9102',
    2800000.0,
    ST_GEOGFROMTEXT('POLYGON((33.516 47.056, 33.526 47.056, 33.526 47.066, 33.516 47.066, 33.516 47.056))')
  ),
  (
    'AST-KHK-003',
    'Kherson Energy Grid',
    'Substation',
    'POL-2023-7720',
    6800000.0,
    ST_GEOGFROMTEXT('POLYGON((33.555 47.070, 33.566 47.070, 33.566 47.078, 33.555 47.078, 33.555 47.070))')
  ),
  (
    'AST-KHK-004',
    'Tavria Cold Storage',
    'Distribution Hub',
    'POL-2023-6415',
    3200000.0,
    ST_GEOGFROMTEXT('POLYGON((33.462 47.068, 33.472 47.068, 33.472 47.077, 33.462 47.077, 33.462 47.068))')
  ),
  -- Non-impacted control assets inside bbox (4)
  (
    'AST-KHK-005',
    'Steppe Solar Park',
    'Solar Farm',
    'POL-2023-5012',
    5100000.0,
    ST_GEOGFROMTEXT('POLYGON((33.487 47.003, 33.495 47.003, 33.495 47.009, 33.487 47.009, 33.487 47.003))')
  ),
  (
    'AST-KHK-006',
    'Novokakhovka Textile Mill',
    'Manufacturing Plant',
    'POL-2023-5198',
    1900000.0,
    ST_GEOGFROMTEXT('POLYGON((33.498 47.019, 33.506 47.019, 33.506 47.025, 33.498 47.025, 33.498 47.019))')
  ),
  (
    'AST-KHK-007',
    'Southern Freight Depot',
    'Logistics Yard',
    'POL-2023-5340',
    2400000.0,
    ST_GEOGFROMTEXT('POLYGON((33.509 47.027, 33.517 47.027, 33.517 47.033, 33.509 47.033, 33.509 47.027))')
  ),
  (
    'AST-KHK-008',
    'Beryslav Irrigation Co-op',
    'Pump Station',
    'POL-2023-5511',
    1450000.0,
    ST_GEOGFROMTEXT('POLYGON((33.509 47.051, 33.517 47.051, 33.517 47.057, 33.509 47.057, 33.509 47.051))')
  ),

  -- ── Beirut Port Explosion Zone (bbox: [35.503, 33.888, 35.536, 33.918]) ──
  -- Impacted assets (4)
  (
    'AST-BRT-001',
    'Levant Maritime Terminals',
    'Port Terminal / Silos',
    'POL-2020-3104',
    12500000.0,
    ST_GEOGFROMTEXT('POLYGON((35.512 33.892, 35.518 33.892, 35.518 33.897, 35.512 33.897, 35.512 33.892))')
  ),
  (
    'AST-BRT-002',
    'Phoenicia Cargo Warehousing',
    'Bonded Warehouse',
    'POL-2020-3288',
    8400000.0,
    ST_GEOGFROMTEXT('POLYGON((35.517 33.898, 35.522 33.898, 35.522 33.903, 35.517 33.903, 35.517 33.898))')
  ),
  (
    'AST-BRT-003',
    'Cedar Commercial Plaza',
    'Commercial Building',
    'POL-2020-3419',
    5600000.0,
    ST_GEOGFROMTEXT('POLYGON((35.520 33.889, 35.528 33.889, 35.528 33.895, 35.520 33.895, 35.520 33.889))')
  ),
  (
    'AST-BRT-004',
    'Karantina Container Depot',
    'Container Yard',
    'POL-2020-3602',
    4200000.0,
    ST_GEOGFROMTEXT('POLYGON((35.526 33.903, 35.535 33.903, 35.535 33.910, 35.526 33.910, 35.526 33.903))')
  ),
  -- Non-impacted control assets inside bbox (4)
  (
    'AST-BRT-005',
    'Zaitunay Marine Services',
    'Marina Facility',
    'POL-2020-4110',
    3100000.0,
    ST_GEOGFROMTEXT('POLYGON((35.504 33.8995, 35.5075 33.8995, 35.5075 33.9025, 35.504 33.9025, 35.504 33.8995))')
  ),
  (
    'AST-BRT-006',
    'Mediterranean Offshore Supply',
    'Coastal Depot',
    'POL-2020-4225',
    2750000.0,
    ST_GEOGFROMTEXT('POLYGON((35.504 33.903, 35.5075 33.903, 35.5075 33.906, 35.504 33.906, 35.504 33.903))')
  ),
  (
    'AST-BRT-007',
    'Byblos Coastal Logistics',
    'Storage Yard',
    'POL-2020-4380',
    1850000.0,
    ST_GEOGFROMTEXT('POLYGON((35.508 33.910, 35.5115 33.910, 35.5115 33.913, 35.508 33.913, 35.508 33.910))')
  ),
  (
    'AST-BRT-008',
    'North Basin Navigation HQ',
    'Operations Center',
    'POL-2020-4495',
    2200000.0,
    ST_GEOGFROMTEXT('POLYGON((35.516 33.910, 35.5195 33.910, 35.5195 33.913, 35.516 33.913, 35.516 33.910))')
  );
