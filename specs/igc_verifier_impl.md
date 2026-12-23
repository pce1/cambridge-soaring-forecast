# Spec: IGC Glider Flight-Log Parser, Thermal Detector & Forecast Verifier (`soaring_engine/igc_verifier.py`)

Emit ONLY ONE file block: `### FILE: soaring_engine/igc_verifier.py` wrapped in a ```python ... ``` fenced code block. Do NOT emit any test file in this response.

## Allowed Imports
`os`, `re`, `math`, `json`, `datetime`, `dataclasses`, `pathlib`, `typing`, `numpy as np`.

## Required Data Structures & Functions in `soaring_engine/igc_verifier.py`

1. `@dataclass class IgcFix`:
   - `timestamp_s: int` — seconds since 00:00:00 UTC.
   - `lat: float` — decimal degrees (+N, -S).
   - `lon: float` — decimal degrees (+E, -W).
   - `alt_press_m: float` — pressure altitude (m).
   - `alt_gnss_m: float` — GPS altitude (m).

2. `@dataclass class ThermalClimb`:
   - `start_s: int`
   - `end_s: int`
   - `duration_s: int`
   - `lat: float`
   - `lon: float`
   - `base_alt_ft: float`
   - `top_alt_ft: float`
   - `avg_climb_ms: float`
   - `avg_climb_fpm: float`
   - `peak_20s_climb_fpm: float`
   - `drift_spd_kt: float`
   - `drift_dir_deg: float` — meteorological direction wind is blowing FROM (`0..360`).

3. `def parse_igc_text(igc_content: str) -> dict`:
   - Parses `HFDTE` header (supports both `HFDTEddmmyy` and `HFDTEDATE:ddmmyy,nn`) into ISO date string `"YYYY-MM-DD"` (`2000 + yy`). Also extracts pilot/glider headers (`HFPLTPILOTINCHARGE:`, `HFGTYGLIDERTYPE:`) if present.
   - Parses FAI `B` records (`len(line) >= 35` starting with `'B'`):
     - `HHMMSS` at `line[1:7]` (handle midnight rollover if needed)
     - `DDMMmmm` lat at `line[7:14]`, `N/S` at `line[14]` (`DD + MMmmm / 60000.0`, negative for `'S'`)
     - `DDDMMmmm` lon at `line[15:23]`, `E/W` at `line[23]` (`DDD + MMmmm / 60000.0`, negative for `'W'`)
     - validity `'A'` or `'V'` at `line[24]`
     - pressure alt (m, signed 5 chars) at `line[25:30]`
     - GNSS alt (m, signed 5 chars) at `line[30:35]`
   - Returns `{"date": str | None, "pilot": str, "glider": str, "fixes": list[IgcFix]}`.

4. `def extract_thermals(fixes: list[IgcFix], min_duration_s: int = 45, min_gain_m: float = 60.0, max_groundspeed_ms: float = 22.0) -> list[ThermalClimb]`:
   - Uses `alt_gnss_m` when `alt_gnss_m > 0` else `alt_press_m`, smoothed over a 5-point moving window.
   - Computes local metric coordinates `(x_east_m, y_north_m)` relative to `fixes[0]`, segment `dt`, heading `track_deg`, turn rate `|wrapped_d_track| / dt` (deg/s), and vertical speed.
   - Detects circling thermal segments using a rolling ~25–30s window where mean turn rate `>= 5.0 deg/s` (or net displacement / path length `< 0.45`) and rolling vertical speed `> 0.15 m/s`. Merges adjacent circling windows separated by `<= 12s` gaps.
   - Keeps segments with `duration_s >= min_duration_s` and net unsmoothed/smoothed altitude gain `>= min_gain_m`.
   - For each valid thermal:
     - `avg_climb_ms = gain_m / duration_s`, `avg_climb_fpm = avg_climb_ms * 196.8504`.
     - `peak_20s_climb_fpm`: maximum 20s-window climb rate inside the segment in ft/min.
     - `base_alt_ft`, `top_alt_ft` in feet MSL (`m * 3.28084`).
     - Estimates wind drift velocity `(u_east, v_north) = (x_end - x_start, y_end - y_start) / duration_s` over full 360-degree circles (or whole thermal start-to-end), converting to `drift_spd_kt = hypot(u, v) * 1.94384` and meteorological FROM direction `drift_dir_deg = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0`.

5. `def generate_synthetic_cambridge_igc_flight(date_str: str = "2026-12-17", start_hour_utc: int = 12) -> str`:
   - Generates a valid FAI `.igc` text file (1-second or 2-second B-records, ~75 minutes total) starting at **Cambridge Gliding Centre (Gransden Lodge, 52.1858N, -0.1147E)**, gliding to **Royston Chalk Ridge (52.0435N, -0.0410E)** and **Duxford (52.0908N, 0.1319E)** and returning to Gransden Lodge.
   - Includes **4 distinct circling thermal climbs** (each 120–180s duration, turning at `18 deg/s` = 20s per 360° circle at 24 m/s airspeed, drifting steadily with a **285° @ 16 kt** wind, climbing at `1.1–1.7 m/s` = `215–335 fpm` from ~1,600 ft to ~3,900 ft MSL) separated by straight cruising glides (`0 deg/s` turn rate, `-0.8 m/s` sink at `34 m/s` groundspeed).
   - Formats `DDMMmmm` and `DDDMMmmm` accurately so `parse_igc_text` and `extract_thermals` recover all 4 thermals and wind drift ~285° @ 16 kt.

6. `def verify_forecast_against_thermals(thermals: list[ThermalClimb], forecast_lookup_fn) -> dict`:
   - Calls `pred = forecast_lookup_fn(t.lat, t.lon, (t.start_s + t.end_s) // 2)` for each thermal, expecting `{"wstar_fpm": float, "hglider_ft": float, "blwind_kt": float}`.
   - Predicted achieved glider circling climb = `0.72 * pred["wstar_fpm"]`.
   - Computes `climb_mae_fpm`, `climb_bias_fpm`, `ceiling_mae_ft`, `wind_mae_kt` across `thermals` (returns `0.0` metrics if `thermals` is empty).
   - Returns JSON-serializable dict `{"n_thermals": int, "climb_mae_fpm": float, "climb_bias_fpm": float, "ceiling_mae_ft": float, "wind_mae_kt": float, "thermals": [dict_with_obs_and_pred, ...]}`.
