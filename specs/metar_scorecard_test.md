# Spec: Pytest Suite for METAR vs Forecast & RASP Verification Scorecard (`tests/test_metar_scorecard.py`)

Emit ONLY ONE file block: `### FILE: tests/test_metar_scorecard.py` wrapped in a ```python ... ``` fenced code block. Do NOT re-emit `soaring_engine/metar_scorecard.py`.

## Requirements
Write clean, deterministic `pytest` unit tests (no live network calls in unit tests!) thoroughly verifying `soaring_engine/metar_scorecard.py`:

1. **`test_circular_angle_and_metar_parsing`**:
   - Verifies `circular_angle_diff_deg(355.0, 5.0) == pytest.approx(-10.0)` and `circular_angle_diff_deg(10.0, 350.0) == pytest.approx(20.0)`.
   - Feeds synthetic `aviationweather.gov` METAR dicts for `EGSC` (`12:20Z` and `11:50Z` on `2026-12-21` -> picks `11:50Z` for `1200` since `offset_min=10 < 20`), `EGGW` (`SCT014` at `elev=159m` -> `cloudbase_agl_ft == 1400.0`, `cloudbase_msl_ft == pytest.approx(1400.0 + 159.0 * 3.28084, abs=0.2)`), and a `CAVOK` / high-cirrus-only (`FEW220`, `base=22000`) report -> `cloudbase_msl_ft is None`.
   - Verifies `"VRB"` wind direction produces `wind10_dir_deg is None` while preserving `wind10_kt`.

2. **`test_rasp_projection_and_ascii_parser`**:
   - Verifies `lonlat_to_rasp_uk2_ij(54.3988, -3.3901)` maps to the grid center `(242.5, 152.5)` within `1e-3`, and all 5 `METAR_STATIONS` fall inside the Cambridge UK2 crop (`60 <= row_iy <= 127` and `198 <= col_ix <= 265`).
   - Constructs a synthetic RASP `.d2.data` ASCII block with `Day= 2026 12 21 MON`, `Mult= 10`, valid integers, and `999999` missing sentinel values; verifies `parse_rasp_grid_text` returns `("2026-12-21", arr)` with `/ 10.0` scaling and `np.isnan` on sentinel cells, and verifies `sample_bilinear` + `sample_bilinear_circular_deg` across `350°`/`10°` wrap-around (`~0°`/`360°`, NOT `180°`!).

3. **`test_extract_gpu_forecasts_and_persistent_d0_d1_scorecard(tmp_path)`**:
   - Builds a minimal `forecast_meta.json` structure containing `dates: ["2026-12-21", "2026-12-22"]`, `hours: ["1200", "1300"]`, `generated_utc: "2026-12-21T08:00:00Z"`, and sites (`EGSC`, `EGUN`, `EGUL`, testing both direct ICAO match and IDW fallback for `EGSS` / `EGGW`).
   - Simulates Day 1 (`2026-12-21`): archives `D+0` (`2026-12-21`) and `D+1` (`2026-12-22`) forecasts for both `gpu_150m` and `rasp_uk2` along with `2026-12-21` METAR observations into `tmp_path / "metar_scorecard.json"`.
   - Simulates Day 2 (`2026-12-22`): runs `update_and_score_scorecard` again with a new `2026-12-22T09:00:00Z` forecast pack (`D+0` = `2026-12-22`) and `2026-12-22` METAR observations; verifies:
     - Yesterday's `D+1` forecast for `2026-12-22` was **preserved** (not clobbered) and is now scored under `by_source_and_lead["gpu_150m"]["D+1"]` and `head_to_head["D+1"]`!
     - `head_to_head` only counts strictly matched `(lead_tag, date, hour, icao)` pairs present in both `gpu_150m` and `rasp_uk2`.
     - MAE and signed bias values for `temp_c`, `dewp_c`, `wind10_spd_kt`, `wind10_dir_deg`, and `cloudbase_msl_ft` match analytical expectations.
