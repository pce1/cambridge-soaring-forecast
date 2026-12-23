# Spec: Pytest Suite for `soaring_engine/igc_verifier.py` (`tests/test_igc_verifier.py`)

Emit ONLY ONE file block: `### FILE: tests/test_igc_verifier.py` wrapped in a ```python ... ``` fenced code block.

## Requirements
Write clean, deterministic `pytest` unit tests covering `soaring_engine.igc_verifier`:
1. `test_parse_synthetic_cambridge_igc`:
   - Calls `igc_text = generate_synthetic_cambridge_igc_flight("2026-06-15", 12)`.
   - Parses with `parsed = parse_igc_text(igc_text)`.
   - Asserts `parsed["date"] == "2026-06-15"`, `len(parsed["fixes"]) > 400`, and all latitudes in `[51.8, 52.6]` and longitudes in `[-0.5, 0.6]`.
2. `test_extract_thermals_recovers_climbs_and_drift`:
   - Runs `thermals = extract_thermals(parsed["fixes"])`.
   - Asserts `len(thermals) >= 3` (ideally 4).
   - Asserts every thermal has `avg_climb_fpm > 150.0`, `peak_20s_climb_fpm >= avg_climb_fpm`, `top_alt_ft > base_alt_ft + 250.0`.
   - Asserts circular angular difference between mean `drift_dir_deg` and `285.0` is `< 25.0` degrees, and `10.0 <= drift_spd_kt <= 22.0`.
3. `test_verify_forecast_against_thermals`:
   - Passes a mock `forecast_lookup_fn` returning `{"wstar_fpm": 360.0, "hglider_ft": 3950.0, "blwind_kt": 16.0}`.
   - Asserts `res["n_thermals"] == len(thermals)`, finite `climb_mae_fpm < 120.0`, `ceiling_mae_ft < 900.0`, `wind_mae_kt < 6.0`, and JSON-serializable via `json.dumps(res)`.
