# Spec: tests for the downloader and the forecast builder (TESTS ONLY)

Produce EXACTLY this file: `tests/test_local_pipeline.py`. Code ONLY in the FILE block.
The context files are the REAL implementations: assert their documented behaviour, do not re-derive internals.
No network access: never call the real API. Tests must finish in under 20 seconds in total.

## Allowed imports
`json`, `os`, `shutil`, `time`, `pathlib`, `numpy as np`, `pytest`, `PIL.Image`,
`from soaring_engine import nwp_fetch, local_forecast`.

## Helpers to write in the test file
- `FakeSession`: `.get(url, params=..., timeout=...)` records the call and returns an object with
  `.status_code` and `.json()`. It builds the answer from `params["latitude"]` (comma-separated): a list
  with one dict per point `{"elevation": 50.0, "hourly": {"time": [...], <every name in params["hourly"]>: [...]}}`
  (a bare dict when there is one point). Optionally fails the first N calls with status 429.
- `fake_fetch(model, lats, lons, cache_dir, **kw)`: returns a dict shaped exactly like
  `nwp_fetch.fetch_model`'s return value for a 15x15 grid, 48 hourly times starting
  `"2026-07-10T00:00"`, levels from `nwp_fetch.MODEL_LEVELS[model]`, with a physically plausible summer day:
  surface pressure 1005 hPa, elevation 50 m, 2 m temperature 24 C, dew point 12 C, shortwave 700,
  wind 5 m/s from 240 degrees at every level, precipitation 0, relative humidity 50 %,
  geopotential heights `44330 * (1 - (p/1013.25)**0.1903)`, level temperature = potential temperature
  296.5 K up to 850 hPa and 302 K above (`T = theta * (p/1000)**0.2854 - 273.15`).
  `sensible_heat_flux` is all NaN for `"ukmo_seamless"` and `-250.0` for `"icon_seamless"` (negative = upward in that model).

## Tests for `nwp_fetch.fetch_model` (use `tmp_path` as cache_dir, `pace_s=0`, `retry_wait_s=0`)
1. 3 lats x 4 lons with `chunk=5` sends 3 requests; result arrays have shapes `(nt, 3, 4)` and `(nt, 3, 4, L)`;
   `"elevation"` is `(3, 4)`; point order is row-major (give each point a distinct value derived from its
   latitude and longitude and check two cells).
2. A second identical call sends 0 new requests (served from cache).
3. A null value and a missing variable both become NaN.
4. Two 429 answers followed by success still returns data; with `retries=2` and three failures it raises `RuntimeError`.

## Tests for `local_forecast`
5. `to_fine`: a coarse field equal to `2*lat + 3*lon` on the grid is reproduced at fine points inside the
   grid to within 1e-6; points outside take the edge value.
6. `box_mean`: a constant array is unchanged; a single 1 in a 9x9 zero array with `size=3` gives 1/9 at
   the centre and its 8 neighbours.
7. `build_forecast` end to end with `fetch=fake_fetch` and `log=lambda *a: None`: create `out_dir = tmp_path/"out"`,
   copy the repo file `public/soaring_data/rasters/static_150m.webp` into `out_dir/"rasters"` (skip the test with
   `pytest.skip` if that file does not exist). Assert:
   - returns a dict whose `"dates"` is `["2026-07-10", "2026-07-11"]` and `"engine"` is `"local-profile-v2"`;
   - `out_dir/"forecast_meta.json"` exists and parses with `json.loads` (no NaN tokens);
   - raster files `2026-07-10_1200_A.webp`, `_B.webp`, `_C.webp` exist and are 560x560 RGB;
   - an archive JSON file exists under `out_dir/"archive"`;
   - for the first site at `"2026-07-10"` / `"1200"`: `300 <= wstar <= 700`, `cubase > hglider > 0`,
     `sfcshf > 100`, `blwind_dir` within 5 degrees of 240, and `profile["levels"]` is a non-empty list;
   - decoding channel 0 of the A raster (`value = byte/255*1000`) at the site's `row`, `col` is within 5 of the site's `wstar`.
8. With a fake fetch whose `icon_seamless` heat flux is all NaN, `build_forecast` raises `RuntimeError` and
   does not create `forecast_meta.json`.
9. A stale file `out_dir/rasters/2020-01-01_1200_A.webp` is deleted by a successful build, while
   `static_150m.webp` and an unrelated file `out_dir/rasters/notes.txt` are kept.
