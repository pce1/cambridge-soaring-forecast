# Spec: weather-model grid downloader (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `soaring_engine/nwp_fetch.py`. Code ONLY in the FILE block.

## Allowed imports
`from __future__ import annotations`, `hashlib`, `json`, `os`, `time`, `pathlib`, `typing`,
`numpy as np`, `requests`.

## Purpose
Download hourly forecasts for a regular latitude/longitude grid from the Open-Meteo forecast API
for ONE model, with surface variables and pressure-level profiles, and return numpy arrays.
The API limits requests by weight, so the grid is fetched in chunks, slowly, with a disk cache
so that an interrupted run resumes without downloading again.

## Constants (module level)
```
API_URL = "https://api.open-meteo.com/v1/forecast"
SURFACE_VARS = ["temperature_2m", "dew_point_2m", "surface_pressure", "shortwave_radiation",
                "sensible_heat_flux", "latent_heat_flux", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "cloud_cover",
                "cape", "precipitation", "wind_speed_10m", "wind_direction_10m"]
LEVEL_VARS = ["temperature", "relative_humidity", "wind_speed", "wind_direction", "geopotential_height"]
MODEL_LEVELS = {"ukmo_seamless": [1000, 975, 950, 925, 900, 850, 800, 750, 700, 650, 600],
                "icon_seamless": [1000, 975, 950, 925, 900, 850, 800, 700, 600]}
```

## Function
```
def fetch_model(model: str, lats, lons, cache_dir, *, levels: list[int] | None = None,
                forecast_days: int = 5, chunk: int = 40, pace_s: float = 31.0,
                max_age_h: float = 3.0, retries: int = 6, retry_wait_s: float = 60.0,
                session=None, log=print) -> dict
```
- `lats`: 1-D sequence, length ny. `lons`: 1-D sequence, length nx. The grid is their outer product;
  points are flattened ROW-MAJOR: index `i*nx + j` is `(lats[i], lons[j])`.
- `levels` defaults to `MODEL_LEVELS[model]`.
- `session`: any object with `.get(url, params=..., timeout=...)` returning an object with
  `.status_code` and `.json()`; default `requests.Session()`. (Tests inject a fake.)

### Requests
Split the flattened points into consecutive chunks of at most `chunk` points. For each chunk send
one GET to `API_URL` with params:
`latitude` and `longitude` = comma-joined values formatted `f"{x:.4f}"`,
`hourly` = comma-joined `SURFACE_VARS` followed by `f"{var}_{level}hPa"` for every var in
`LEVEL_VARS` (outer loop) and level in `levels` (inner loop),
`models` = model, `forecast_days` = forecast_days, `wind_speed_unit` = "ms", `timezone` = "GMT".
Timeout 90 s.

The JSON answer is a list with one object per point, in request order (for a single point the API
returns a bare object: wrap it in a list). Each object has `"elevation"` (metres) and `"hourly"`
(dict: `"time"` list of `"YYYY-MM-DDTHH:MM"` strings, plus one list per variable; values may be null;
a variable the model does not provide may be missing or all null).

### Retry
If the status code is not 200, or the request raises `requests.RequestException`, or the JSON is a
dict containing `"error"`: call `log(...)` with a one-line message, sleep `retry_wait_s`, and try
again, at most `retries` attempts per chunk in total. After that raise `RuntimeError` naming the
model and chunk index.

### Pacing
After every request that was actually sent (not for chunks served from cache), and only if more
chunks remain, sleep `pace_s` seconds.

### Cache
`cache_dir` is created if missing. Each chunk's parsed JSON list is saved as
`{cache_dir}/{model}_{key}_{chunk_index:03d}.json`, where `key` = first 12 hex chars of the sha1 of
the string `json.dumps([model, [round(x,4) for x in lats], [round(x,4) for x in lons], levels,
forecast_days, chunk])`. A cached chunk file is used instead of a request when it exists and its
modification time is less than `max_age_h` hours old. Write the file via a temporary name then
`os.replace`.

### Return value
A dict:
- `"model"`: model, `"levels"`: list of int, `"times"`: list of time strings from the first point
- `"lats"`, `"lons"`: float64 arrays
- `"elevation"`: float32 array `(ny, nx)`
- for each name in `SURFACE_VARS`: float32 array `(nt, ny, nx)`
- for each name in `LEVEL_VARS`: float32 array `(nt, ny, nx, L)` with levels in the order of `levels`
Null or missing values become NaN. If a point's time list differs from the first point's, raise
`RuntimeError`.

## Edge cases
- `chunk` larger than the number of points: one request.
- Variable absent from `"hourly"`: all-NaN array, no error.
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a docstring.
