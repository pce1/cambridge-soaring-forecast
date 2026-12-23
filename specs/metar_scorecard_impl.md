# Spec: Daily METAR vs Our 150m GPU Forecast & RASP UK2 2km Verification Scorecard (`soaring_engine/metar_scorecard.py`)

Emit ONLY ONE file block: `### FILE: soaring_engine/metar_scorecard.py` wrapped in a ```python ... ``` fenced code block. Do NOT emit any test file in this response.

## Allowed Imports
`__future__.annotations`, `os`, `re`, `math`, `json`, `time`, `datetime`, `urllib.request`, `dataclasses`, `pathlib`, `typing`, `numpy as np`, `requests`.

## Purpose
Score our Cambridge 150m GPU soaring forecast (`forecast_meta.json`) and UK RASP 2km WRF (`cdn19.mrsap.org/UK2` and `UK2+1`) against real aviation METAR observations at the 5 East Anglia / Beds / Essex stations inside our 84km × 84km domain (`EGSC`, `EGUN`, `EGUL`, `EGSS`, `EGGW` via `aviationweather.gov`) for:
- 2m Temperature (`temp_c`, °C)
- 2m Dew Point (`dewp_c`, °C)
- 10m Wind Speed (`wind10_kt`, kt) and 10m Wind Direction (`wind10_dir_deg`, deg FROM)
- Convective / Low Cloud Base (`cloudbase_msl_ft`, ft MSL)

Measure at forecast lead times of `D+0` and `D+1`, and persist a running scorecard in `public/soaring_data/metar_scorecard.json` so forecasts issued on day `t` for `D+0` and `D+1` accumulate and are scored automatically as METAR observations arrive.

## Required Constants, Data Structures & Functions

1. `METAR_STATIONS: list[dict[str, typing.Any]]`:
   Exact 5 stations:
   - `{"icao": "EGSC", "name": "Cambridge Airport", "lat": 52.2050, "lon": 0.1750, "elev_m": 15.0}`
   - `{"icao": "EGUN", "name": "RAF Mildenhall", "lat": 52.3619, "lon": 0.4864, "elev_m": 10.0}`
   - `{"icao": "EGUL", "name": "RAF Lakenheath", "lat": 52.4093, "lon": 0.5610, "elev_m": 10.0}`
   - `{"icao": "EGSS", "name": "London Stansted", "lat": 51.8850, "lon": 0.2350, "elev_m": 106.0}`
   - `{"icao": "EGGW", "name": "London Luton", "lat": 51.8747, "lon": -0.3683, "elev_m": 159.0}`

2. `@dataclass class MetarObs`:
   - `icao: str`
   - `date: str` — `"YYYY-MM-DD"` UTC
   - `hour: str` — `"HH00"` UTC (e.g. `"1200"`)
   - `obs_utc: str` — ISO UTC timestamp `"YYYY-MM-DDTHH:MM:SSZ"`
   - `offset_min: float` — absolute minutes from `HH:00:00Z`
   - `temp_c: float | None`
   - `dewp_c: float | None`
   - `wind10_kt: float | None`
   - `wind10_dir_deg: float | None`
   - `cloudbase_agl_ft: float | None`
   - `cloudbase_msl_ft: float | None`
   - `raw_ob: str`

3. `def circular_angle_diff_deg(pred_deg: float, obs_deg: float) -> float`:
   - Returns signed shortest angular difference `(pred_deg - obs_deg + 180.0) % 360.0 - 180.0` in `[-180.0, 180.0)`.

4. `def parse_metar_json(items: list[dict], target_hours: tuple[int, ...] = tuple(range(8, 18)), max_offset_min: float = 35.0) -> dict[tuple[str, str, str], MetarObs]`:
   - Known station lookup from `METAR_STATIONS` (`icao -> elev_m`).
   - For each item in `items`:
     - `icao = str(item.get("icaoId") or "").strip().upper()`; skip if not in `METAR_STATIONS`.
     - Parse UTC timestamp from `obsTime` (Unix seconds int/float) if present, else `reportTime` ISO string (handle trailing `Z` or `.000Z`). Skip if unparseable.
     - Find nearest integer UTC hour (`candidate_dt` rounded to nearest hour: if `minute >= 30`, add 1 hour and set `minute=0, second=0`, else `minute=0, second=0`). Compute `offset_min = abs((dt - candidate_hour_dt).total_seconds()) / 60.0`.
     - Skip if `offset_min > max_offset_min` or `candidate_hour_dt.hour not in target_hours`.
     - `date_str = candidate_hour_dt.strftime("%Y-%m-%d")`, `hour_str = f"{candidate_hour_dt.hour:02d}00"`.
     - Extract `temp_c = float(item["temp"])` if `item.get("temp") is not None` else `None`.
     - Extract `dewp_c = float(item["dewp"])` if `item.get("dewp") is not None` else `None`.
     - Extract `wind10_kt = float(item["wspd"])` if `item.get("wspd") is not None` else `None`.
     - Extract `wind10_dir_deg`: if `item.get("wdir")` is int/float or digit string (not `"VRB"`), convert to `float(item["wdir"]) % 360.0`; if `wind10_kt == 0`, set `wind10_dir_deg = None`.
     - Extract `cloudbase_agl_ft`: inspect `item.get("clouds") or []`; collect numeric `float(layer["base"])` for layers where `str(layer.get("cover", "")).upper() in {"FEW", "SCT", "BKN", "OVC"}` and `layer.get("base") is not None` and `100.0 <= float(layer["base"]) <= 8000.0`. If empty and `item.get("rawOb")` is present, fallback to regex `r"\b(?:FEW|SCT|BKN|OVC)(\d{3})\b"` (`int(m) * 100.0` in `[100.0, 8000.0]`). Take `min(...)` if any valid layer exists, else `None`.
     - Station `elev_m = float(item["elev"])` if `item.get("elev") is not None` else `station_default_elev_m`. If `cloudbase_agl_ft is not None`, `cloudbase_msl_ft = round(cloudbase_agl_ft + elev_m * 3.28084, 1)`, else `None`.
     - Deduplicate by `(icao, date_str, hour_str)` keeping the observation with the **smallest** `offset_min`.

5. `def lonlat_to_rasp_uk2_ij(lat_deg: float, lon_deg: float) -> tuple[float, float]`:
   - Exact RASP UK2 2km Lambert Conformal Conic grid index `(row_iy, col_ix)` on the full `486 × 306` grid:
     - `R_E = 6370000.0`, `phi1 = math.radians(60.0)`, `phi0 = math.radians(54.3988)`, `lam0 = math.radians(17.0)`.
     - `n_lcc = math.sin(phi1)`
     - `F_lcc = (math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** n_lcc)) / n_lcc`
     - `rho0 = R_E * F_lcc / (math.tan(math.pi / 4.0 + phi0 / 2.0) ** n_lcc)`
     - Helper `lcc_xy(lon_d, lat_d)` returning `(x, y)` where `rho = R_E * F_lcc / (math.tan(math.pi / 4.0 + math.radians(lat_d) / 2.0) ** n_lcc)`, `theta = n_lcc * (math.radians(lon_d) - lam0)`, `x = rho * math.sin(theta)`, `y = rho0 - rho * math.cos(theta)`.
     - `rcx, rcy = lcc_xy(-3.3901, 54.3988)`
     - `col_ix = (x - rcx) / 2000.0 + 305.0 / 2.0`
     - `row_iy = (y - rcy) / 2000.0 + 485.0 / 2.0`
     - Return `(row_iy, col_ix)`.

6. `def parse_rasp_grid_text(text: str) -> tuple[str | None, np.ndarray]`:
   - Splits `text` into lines. Scans first 10 lines:
     - Line starting with `"Day="`: tokens `ps = line.split()`; `iso_date = f"{int(ps[1]):04d}-{int(ps[2]):02d}-{int(ps[3]):02d}"`.
     - Line containing `"Mult="`: parses `mult = float(ps[ps.index("Mult=") + 1])` and sets `data_start = line_idx + 1`.
   - Parses all subsequent non-empty data rows into a 2D `np.float64` array where values with `abs(val) >= 90000` are replaced with `np.nan`, and valid values are divided by `mult`.
   - Returns `(iso_date, arr)`.

7. `def sample_bilinear(grid: np.ndarray, row_f: float, col_f: float) -> float | None`:
   - Returns `None` if `grid.ndim != 2` or `row_f < 0` or `col_f < 0` or `row_f > grid.shape[0] - 1` or `col_f > grid.shape[1] - 1`.
   - Clamps `r0 = min(int(math.floor(row_f)), grid.shape[0] - 2)`, `c0 = min(int(math.floor(col_f)), grid.shape[1] - 2)` (handle `1x1` safely if needed), `fr = row_f - r0`, `fc = col_f - c0`.
   - Reads 4 corners; if any corner is `NaN`, falls back to nearest non-NaN corner (or `None` if all 4 are `NaN`).
   - Returns `float((1 - fr) * (1 - fc) * v00 + (1 - fr) * fc * v01 + fr * (1 - fc) * v10 + fr * fc * v11)`.

8. `def sample_bilinear_circular_deg(grid: np.ndarray, row_f: float, col_f: float) -> float | None`:
   - Converts degrees to `(sin, cos)` on `grid`, bilinearly samples `sin` and `cos` via `sample_bilinear`, and returns `(math.degrees(math.atan2(s, c)) + 360.0) % 360.0` (or `None` if `s is None or c is None`).

9. `def extract_gpu_station_forecasts(meta: dict) -> list[dict]`:
   - Extracts `"D+0"` (`meta["dates"][0]`) and `"D+1"` (`meta["dates"][1]`, if `len(meta["dates"]) >= 2`) hourly predictions for all 5 `METAR_STATIONS`.
   - Parses `issued_utc = str(meta.get("generated_utc") or "")`.
   - Looks up station by `code == st["icao"]` in `meta.get("sites", [])`. If missing, uses inverse-distance weighting (`w_i = 1.0 / max(dist_km, 0.5) ** 2`) over the 3 nearest sites in `meta["sites"]`, applying `-0.0065 * (st["elev_m"] - site_elev_m)` lapse adjustment to `temp`.
   - For each `(lead_tag, date_str)` and each `hour_str` in `meta.get("hours", [])`:
     - Reads `temp_c = entry["temp"]`, `dewp_c = entry["dewpt"]`, `wind10_kt = entry.get("wind10_kt", round(0.78 * float(entry["blwind_kt"]), 1))`, `wind10_dir_deg = float(entry.get("wind10_dir", entry["blwind_dir"]))`, `cloudbase_msl_ft = float(entry["cubase"])`.
     - Computes `valid_utc = f"{date_str}T{hour_str[:2]}:00:00Z"`, and `is_post_issue = bool(valid_utc >= issued_utc)` when `issued_utc` is non-empty else `True`.
     - Appends dict: `{"source": "gpu_150m", "lead_tag": lead_tag, "issued_utc": issued_utc, "is_post_issue": is_post_issue, "date": date_str, "hour": hour_str, "icao": st["icao"], "temp_c": round(float(temp_c), 2), "dewp_c": round(float(dewp_c), 2), "wind10_kt": round(float(wind10_kt), 2), "wind10_dir_deg": round(float(wind10_dir_deg) % 360.0, 1), "cloudbase_msl_ft": round(float(cloudbase_msl_ft), 1)}`.

10. `def fetch_rasp_station_forecasts(days: tuple[tuple[str, str], ...] = (("", "D+0"), ("+1", "D+1")), hours: tuple[str, ...] = ("0900", "1000", "1100", "1200", "1300", "1400", "1500", "1600"), delay_s: float = 0.05, timeout_s: float = 10.0) -> list[dict]`:
    - **CRITICAL**: Fetches SEQUENTIALLY in a single thread with `time.sleep(delay_s)` between HTTP requests (`cdn19.mrsap.org` rejects concurrent connections!).
    - Parameters per `(d_code, lead_tag)` and `hr`: `("sfctemp", "sfcdewpt", "sfcwindspd", "sfcwinddir", "zsfclcl")` from `f"https://cdn19.mrsap.org/UK2{d_code}/FCST/{param}.curr.{hr}lst.d2.data"`.
    - Uses `issued_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")`.
    - Samples all 5 `METAR_STATIONS` using `lonlat_to_rasp_uk2_ij` + `sample_bilinear` (and `sample_bilinear_circular_deg` for `sfcwinddir`).
    - Returns list of normalized forecast dicts with `"source": "rasp_uk2"` and same keys as `extract_gpu_station_forecasts` (if a parameter failed to fetch, its field is `None`; omit station-hour only if all parameters failed).

11. `def update_and_score_scorecard(scorecard_path: str | os.PathLike, gpu_records: list[dict], rasp_records: list[dict], metar_obs: dict[tuple[str, str, str], MetarObs]) -> dict`:
    - Loads existing JSON from `scorecard_path` if file exists (`{"forecasts": {}, "observations": {}}`), else initializes fresh state.
    - Upserts `gpu_records` and `rasp_records` into `state["forecasts"]` keyed by `f"{rec['source']}|{rec['lead_tag']}|{rec['date']}|{rec['hour']}|{rec['icao']}"`. **Important preservation rule**: if a key with `lead_tag == "D+1"` already exists in `state["forecasts"]`, do NOT overwrite it unless the new record has an earlier `issued_utc`, so genuine day-ahead `D+1` forecasts remain preserved when tomorrow arrives! For `D+0`, keep the earliest `issued_utc` if `existing["is_post_issue"]` is `True` and new `is_post_issue` is `False`; otherwise update.
    - Upserts `metar_obs` into `state["observations"]` keyed by `f"{obs.date}|{obs.hour}|{obs.icao}"` (keeping the observation with smaller `offset_min`).
    - Helper `_score_subset(pairs: list[tuple[dict, dict]]) -> dict` computing:
      - `n_matched_hours`: `len(pairs)`
      - `n_post_issue`: count of pairs where `fcst.get("is_post_issue", True)` is `True`
      - `temp_mae_c`, `temp_bias_c`, `n_temp`
      - `dewp_mae_c`, `dewp_bias_c`, `n_dewp`
      - `wind10_spd_mae_kt`, `wind10_spd_bias_kt`, `n_wind10_spd`
      - `wind10_dir_mae_deg`, `n_wind10_dir` (only when `fcst["wind10_dir_deg"] is not None` and `obs["wind10_dir_deg"] is not None` and `(obs.get("wind10_kt") or 0.0) >= 3.0`)
      - `cloudbase_mae_ft`, `cloudbase_bias_ft`, `n_cloudbase` (only when `fcst["cloudbase_msl_ft"] is not None` and `obs["cloudbase_msl_ft"] is not None`)
      - Round metrics to 2 decimals (`1` decimal for `cloudbase` and `wind10_dir`), or `None` when `n == 0`.
    - Builds:
      - `by_source_and_lead`: `{"gpu_150m": {"ALL": ..., "D+0": ..., "D+1": ...}, "rasp_uk2": {"ALL": ..., "D+0": ..., "D+1": ...}}`
      - `head_to_head`: strictly matched `(lead_tag, date, hour, icao)` tuples where **BOTH** `gpu_150m` and `rasp_uk2` forecasts AND a `METAR` observation exist, broken down by `{"ALL": {"gpu_150m": ..., "rasp_uk2": ...}, "D+0": {"gpu_150m": ..., "rasp_uk2": ...}, "D+1": {"gpu_150m": ..., "rasp_uk2": ...}}`.
      - `by_station`: per-ICAO (`EGSC`, `EGUN`, `EGUL`, `EGSS`, `EGGW`) metrics for `gpu_150m` and `rasp_uk2`.
      - `recent_pairs`: up to 40 most recent `(date, hour, icao)` rows (sorted descending by `date, hour, icao`) showing `date, hour, icao, lead_tag, obs, gpu_150m, rasp_uk2` (if available).
    - Writes full JSON (`updated_utc`, `stations`, `total_archived_forecasts`, `total_archived_observations`, `by_source_and_lead`, `head_to_head`, `by_station`, `recent_pairs`, `forecasts`, `observations`) to `scorecard_path` (creating parent dirs if needed) and returns the dict.

12. `def run_daily_metar_verification(meta_path: str | os.PathLike, scorecard_path: str | os.PathLike, metar_hours_back: int = 48, fetch_rasp: bool = True) -> dict`:
    - Loads `meta` from `meta_path`, extracts `gpu_records = extract_gpu_station_forecasts(meta)`.
    - Fetches METAR JSON from `f"https://aviationweather.gov/api/data/metar?ids=EGSC,EGUN,EGUL,EGSS,EGGW&format=json&hours={int(metar_hours_back)}"` (`timeout=20`), parses via `parse_metar_json`.
    - If `fetch_rasp` is `True`, fetches `rasp_records = fetch_rasp_station_forecasts()`, else `[]`.
    - Calls and returns `update_and_score_scorecard(scorecard_path, gpu_records, rasp_records, metar_obs)`.
