# Spec: IGC Glider Flight-Log Parser, Thermal Detector & Forecast Verifier (`soaring_engine/igc_verifier.py`)

Emit ONLY `### FILE: soaring_engine/igc_verifier.py` and `### FILE: tests/test_igc_verifier.py`.

## Purpose
Commercial soaring forecast platforms validate surface weather, whereas glider pilots care about **actual in-flight variometer climb rates (`W*` in ft/min / m/s), thermal top ceilings (ft MSL), and thermal drift** recorded in FAI `.igc` flight recorder logs (e.g. from Cambridge Gliding Centre at Gransden Lodge, BGA Ladder, WeGlide).

## Allowed Imports
`os`, `re`, `math`, `json`, `datetime`, `dataclasses`, `pathlib`, `typing`, `urllib.request`, `numpy as np`. (And `pytest` in `tests/test_igc_verifier.py`).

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
   - Parses `HFDTE` header (supports both `HFDTEddmmyy` and `HFDTEDATE:ddmmyy,nn`) into ISO date string `"YYYY-MM-DD"` (assume `2000 + yy`). Also extracts pilot/glider headers (`HFPLTPILOTINCHARGE`, `HFGTYGLIDERTYPE`) if present.
   - Parses FAI `B` records: `B HHMMSS DDMMmmm N/S DDDMMmmm E/W A/V PPPPP GGGGG ...` (exact 35+ char FAI IGC B-record format: `B` at 0, `HHMMSS` at `1:7`, `DDMMmmm` lat at `7:14`, `N/S` at `14`, `DDDMMmmm` lon at `15:23`, `E/W` at `23`, validity `A/V` at `24`, pressure alt `25:30`, GNSS alt `30:35`).
   - Converts `DDMMmmm` (`DD + MM.mmm / 60.0`) and `DDDMMmmm` (`DDD + MM.mmm / 60.0`) accurately with sign (`S` and `W` negative).
   - Uses `alt_gnss_m` if `> 0`, else `alt_press_m`.
   - Returns `{"date": str | None, "pilot": str, "glider": str, "fixes": list[IgcFix]}`.

4. `def extract_thermals(fixes: list[IgcFix], min_duration_s: int = 45, min_gain_m: float = 60.0, max_groundspeed_ms: float = 22.0) -> list[ThermalClimb]`:
   - Smooths altitude over a small window (e.g. 5 fixes) to suppress total-energy / GPS jitter.
   - Computes per-segment `dt`, vertical speed `vz = d_alt / dt`, bearing `track_deg`, turn rate `|d_track / dt|` (deg/s), and chord groundspeed.
   - Identifies **circling thermal segments** where the glider is turning (`mean turn rate >= 5.0 deg/s` over rolling 25–30s window OR net displacement / path length `< 0.45`) with positive net climb (`duration >= min_duration_s` and `alt_end - alt_start >= min_gain_m`).
   - For each valid thermal:
     - Computes `avg_climb_ms`, `avg_climb_fpm = avg_climb_ms * 196.8504`, `peak_20s_climb_fpm` (best 20s rolling climb inside the thermal), `base_alt_ft`, `top_alt_ft` (in feet MSL, `m * 3.28084`).
     - Estimates thermal wind drift from start-to-end centroid displacement `(d_east_m, d_north_m) / duration_s` -> `drift_spd_kt` (`m/s * 1.94384`) and meteorological `drift_dir_deg` (direction wind blows FROM, `(atan2(-u, -v) * 180 / pi) % 360`).
   - Filters to thermals inside or near the Cambridge 84x84km domain if `fixes` span wider UK, or returns all detected `ThermalClimb` objects.

5. `def generate_synthetic_cambridge_igc_flight(date_str: str = "2026-12-17", start_hour_utc: int = 12) -> str`:
   - Generates a realistic, physically valid FAI `.igc` text file representing a 75-minute local/XC flight out of **Cambridge Gliding Centre (Gransden Lodge, 52.1858N, 0.1147W)** visiting **Royston Chalk Ridge (52.0435N, 0.0410W)** and **Duxford (52.0908N, 0.1319E)** with 4 realistic circling thermal climbs (20s/circle turns, wind drift from 285° at 16 kt, climbs of 180–340 fpm) interleaved with straight inter-thermal glides, for deterministic calibration & viewer demo when no external `.igc` file is uploaded.

6. `def verify_forecast_against_thermals(thermals: list[ThermalClimb], forecast_lookup_fn) -> dict`:
   - `forecast_lookup_fn(lat: float, lon: float, timestamp_s: int) -> dict` returns `{"wstar_fpm": float, "hglider_ft": float, "blwind_kt": float}` from our 150m GPU forecast (where typical glider circling sink in a 35–40° bank is `~135 fpm`, so expected achieved glider climb = `max(0.0, wstar_fpm - 135.0)` or calibrated achieved climb factor `0.72 * wstar_fpm`).
   - Computes MAE and bias between observed `avg_climb_fpm` vs predicted glider climb (`0.72 * wstar_fpm`), observed max `top_alt_ft` vs `hglider_ft`, and `drift_spd_kt` vs `blwind_kt`.
   - Returns JSON-serializable summary dict `{"n_thermals": int, "climb_mae_fpm": float, "ceiling_mae_ft": float, "wind_mae_kt": float, "thermals": [dataclasses.asdict(t) for t in thermals]}`.

## Tests (`tests/test_igc_verifier.py`)
- Test `parse_igc_text` on `generate_synthetic_cambridge_igc_flight()` verifying date, fix count `> 200`, and Cambridge lat/lon bounds.
- Test `extract_thermals` recovers all simulated circling climbs (`len >= 3`), positive `avg_climb_fpm`, realistic `top_alt_ft`, and `drift_dir_deg` within `25°` of `285°`.
- Test `verify_forecast_against_thermals` returns finite MAE metrics and `n_thermals >= 3`.
