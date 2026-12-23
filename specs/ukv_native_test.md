# Spec: tests for the Met Office archive reader (TESTS ONLY)

Produce EXACTLY this file: `tests/test_ukv_native.py`. Code ONLY in the FILE block.
The context file `soaring_engine/ukv_native.py` is the REAL implementation: assert its documented behaviour, do
not re-derive internals. No network access. All tests together must finish in under 20 seconds.

## Allowed imports
`datetime`, `io`, `pathlib`, `numpy as np`, `pytest`, `h5py`, `pyproj`, `from soaring_engine import ukv_native as un`.

## Helpers to write in the test file
- `make_file(path, param, valid_index)`: write a small NetCDF-4-like HDF5 file with h5py that mimics the archive:
  `projection_x_coordinate` = `X0 + 2000 * arange(60)`, `projection_y_coordinate` = `Y0 + 2000 * arange(56)` where
  `(X0, Y0)` is chosen so the grid is centred on the projection of lon 0.12, lat 52.2 (use
  `pyproj.Transformer.from_crs("EPSG:4326", un.PROJ, always_xy=True)`), rounded to a multiple of 2000.
  The data variable (float32, any name, e.g. `"data"`) has shape `(56, 60)` for surface parameters,
  `(L, 56, 60)` with a 1-D `height` dataset `[5, 10, 20, 50, 100, 200, 400, 800, 1600, 3200, 6400]` for
  `*_on_height_levels` parameters, and `(P, 56, 60)` with a 1-D `pressure` dataset
  `[100000, 97500, 95000, 92500, 90000, 85000, 80000, 75000, 70000, 65000, 60000, 55000]` for
  `relative_humidity_on_pressure_levels`. Also add an int8 dataset named `flag` with the same shape as the data in
  the humidity file (it must be ignored). Values (file units):
  screen temperature 288.15 K everywhere; dew point 283.15 K; surface pressure 101000 Pa; shortwave 500;
  sensible heat flux 150; low/medium/high/total cloud 0.25/0.5/0.75/1.0; CAPE 100; precipitation 0.002 m;
  10 m wind speed 5 and direction 350 on the west half of the grid (x index < 30) and 10 on the east half;
  orography = `0.001 * (x - x.min())` broadcast over y (a plane rising to the east);
  level temperature `288.15 - 0.0065 * height`; level wind speed 10, direction 270; humidity 0.8 at the first
  6 pressure levels and 0.2 above.
- `LocalOpener`: a callable `opener(url)` that maps the URL's last path segment(s) to files in a temp directory
  and returns `open(path, "rb")`; it raises `FileNotFoundError` for unknown URLs and counts calls.
- A fixture that writes every parameter in `un.SURFACE_PARAMS` and `un.LEVEL_PARAMS` (plus the humidity and
  orography files, however the implementation names them) for ONE run and ONE valid time, laid out under the
  temp directory exactly as `un.file_url(run, valid, param)` names them (strip `un.BUCKET_URL + "/"`).
  Use `now = 2026-07-10 09:30 UTC`, `run = 2026-07-10 05:00 UTC`, `valid = 2026-07-10 12:00 UTC`.

## Tests
1. `file_url`: for run 2026-07-10 05:00 and valid 2026-07-10 12:00 and param `"temperature_at_screen_level"` the
   URL ends with `"/uk-deterministic-2km/20260710T0500Z/20260710T1200Z-PT0007H00M-temperature_at_screen_level.nc"`.
2. `run_candidates`: for the `valid`/`now` above the list starts with the 07:00 run, is strictly newest-first,
   contains 05:00, contains no run later than `now - 2 h`, and every lead is between 1 and 54 hours.
   For a valid time 80 hours after `now` the list is empty.
3. `pressure_on_heights`: with `psfc = 1000`, `t2 = 15`, an isothermal 15 degC profile and heights `[100, 1000]`
   the result equals `1000 * exp(-9.80665 * z / (287.05 * 288.15))` to within 0.01 hPa.
4. `rh_on_heights`: with levels `[1000, 900, 800]` hPa and values `[80, 60, 20]`, targets `[1050, 950, 850, 700]`
   give `[80, 70, 40, 20]` (nearest value outside the range) to within 1e-6; works for a leading shape `(2, 3)`.
5. `regrid`: a window field equal to its own x coordinate (broadcast over y) is reproduced at target lat/lon points:
   the regridded value at each point equals that point's projected x to within 1 m. Same for y.
6. `fetch_ukv` end to end with the fixture and `opener=LocalOpener(...)`, `log=lambda s: None`, `cache_dir=tmp_path/"cache"`,
   `now_utc=now`, stamps `["2026-07-10T12:00", "2026-07-20T12:00"]` and a domain of
   `lat_north=52.5, lat_south=51.9, lon_west=-0.3, lon_east=0.55`:
   - returns a dict with `times == ["2026-07-10T12:00"]`, `runs == ["2026-07-10T05:00"]`, `model == "ukv_native"`;
   - `lats` has `un.GRID_N` values running north to south, `lons` west to east;
   - `temperature_2m` is 15.0, `dew_point_2m` 10.0, `surface_pressure` 1010.0, `heat_flux_up` 150, `cloud_cover_low` 25,
     `cloud_cover_mid` 50, `cloud_cover_high` 75, `cloud_cover` 100, `precipitation` 2.0 everywhere (tolerance 1e-3), shape `(1, N, N)`;
   - `elevation` increases from west to east along every row;
   - level arrays have shape `(1, N, N, L)` with L = the number of test heights <= `un.MAX_HEIGHT_M` (10);
     `temperature[..., k]` equals `15 - 0.0065 * heights[k]` (tolerance 1e-3); `wind_direction` is 270 everywhere (tolerance 0.01);
     `geopotential_height[..., k] - elevation[..., None]` equals `heights[k]` (tolerance 0.01);
     `pressure` decreases with height and its lowest level is within 1 hPa of 1010;
     `relative_humidity` is 80 at the lowest level and 20 at the highest (tolerance 0.5);
   - 10 m wind direction: every value is within 11 degrees of north measured the short way round (i.e. between 349 and 360
     or between 0 and 11), never near 180 (this checks that directions are interpolated as vectors).
7. Cache: calling `fetch_ukv` a second time with a fresh `LocalOpener` makes zero opener calls and returns equal `temperature_2m`.
8. Missing file: delete the fixture's `sensible_heat_flux_at_surface` file; `fetch_ukv` (new cache dir) returns `None`.
