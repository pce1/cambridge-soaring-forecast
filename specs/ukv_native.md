# Spec: reader for the Met Office UKV 2 km open-data archive (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `soaring_engine/ukv_native.py`. Code ONLY in the FILE block.

## Allowed imports
`from __future__ import annotations`, `datetime`, `hashlib`, `os`, `pathlib`, `typing`,
`concurrent.futures`, `numpy as np`, `h5py`, `fsspec`, `pyproj`.

## Purpose
Read the UK Met Office "UK deterministic 2 km" forecast (public bucket, anonymous HTTPS, NetCDF-4/HDF5,
one file per parameter per valid time) for a small lat/lon box, WITHOUT downloading whole files (HTTP range
reads through fsspec + h5py), and return it in the same dictionary layout as `nwp_fetch.fetch_model`, so the
existing forecast builder can use it as a higher-resolution "ukmo" input.

## Facts about the archive (verified; implement exactly)
- URL of a file: `{BUCKET_URL}/{PREFIX}/{run:%Y%m%dT%H%MZ}/{valid:%Y%m%dT%H%MZ}-PT{lead_hours:04d}H00M-{param}.nc`
  with `BUCKET_URL = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"`, `PREFIX = "uk-deterministic-2km"`,
  `lead_hours = (valid - run)` in whole hours. A missing file answers HTTP 404.
- A new run starts every hour. Ordinary runs reach +54 h. The 03 and 15 UTC runs reach +120 h (hourly to +54 h,
  3-hourly after). Files appear about 3.5 hours after the run time, gradually.
- Grid: Lambert azimuthal equal-area, `PROJ = "+proj=laea +lat_0=54.9 +lon_0=-2.5 +x_0=0 +y_0=0 +a=6378137 +b=6356752.314140356 +units=m"`.
  Each file has 1-D `projection_x_coordinate` (1042 values, ascending, metres) and `projection_y_coordinate`
  (970 values, ascending, metres). 2-D fields have shape `(970, 1042)` = `(y, x)`; 3-D fields `(levels, y, x)`,
  HDF5 chunks `(1, 128, 128)`, gzip.
- The data variable of a file is the first dataset that is floating point, has `ndim >= 2`, whose last two
  dimensions equal `(len(y), len(x))`, and whose name is not `"flag"` and does not end in `"_bnds"`.
- Height-level files have a 1-D `height` coordinate in metres ABOVE GROUND (56 values: 5, 10, 20, ... 7500).
  Pressure-level files have a 1-D `pressure` coordinate in Pa, descending (100000, 97500, 95000, 92500, 90000, 85000, ...).
- Parameters used and their units in the files:
  | output key | param (file name part) | file units | convert to |
  |---|---|---|---|
  | `temperature_2m` | `temperature_at_screen_level` | K | degC (`- 273.15`) |
  | `dew_point_2m` | `temperature_of_dew_point_at_screen_level` | K | degC |
  | `surface_pressure` | `pressure_at_surface` | Pa | hPa (`/ 100`) |
  | `shortwave_radiation` | `radiation_flux_in_shortwave_total_downward_at_surface` | W m-2 | same |
  | `heat_flux_up` | `sensible_heat_flux_at_surface` | W m-2, positive UPWARD | same |
  | `cloud_cover_low` | `cloud_amount_of_low_cloud` | fraction 0-1 | percent (`* 100`) |
  | `cloud_cover_mid` | `cloud_amount_of_medium_cloud` | fraction | percent |
  | `cloud_cover_high` | `cloud_amount_of_high_cloud` | fraction | percent |
  | `cloud_cover` | `cloud_amount_of_total_cloud` | fraction | percent |
  | `cape` | `CAPE_surface` | J kg-1 | same |
  | `precipitation` | `precipitation_accumulation-PT01H` | m | mm (`* 1000`) |
  | `wind_speed_10m` | `wind_speed_at_10m` | m s-1 | same |
  | `wind_direction_10m` | `wind_direction_at_10m` | degrees (from) | same |
  | `elevation` | `height_of_orography` | m | same (time-independent) |
  | level `temperature` | `temperature_on_height_levels` | K | degC |
  | level `wind_speed` | `wind_speed_on_height_levels` | m s-1 | same |
  | level `wind_direction` | `wind_direction_on_height_levels` | degrees | same |
  | (humidity source) | `relative_humidity_on_pressure_levels` | fraction 0-1 | percent |

## Module constants
`BUCKET_URL`, `PREFIX`, `PROJ` as above; `MAX_HEIGHT_M = 4000.0` (use only height levels <= this);
`RH_LEVELS = 11` (use only the first 11 pressure levels, 1000 to 600 hPa); `GRID_N = 43`;
`SURFACE_PARAMS` (dict output key -> (param, scale, offset)) and `LEVEL_PARAMS` built from the table.

## Functions (public unless prefixed `_`)

### `file_url(run, valid, param) -> str`
`run`, `valid`: timezone-aware or naive UTC `datetime.datetime`. Format as stated above.

### `run_candidates(valid, now_utc) -> list[datetime]`
Runs that could contain `valid`, newest first:
1. every whole hour `r` from `floor_to_hour(now_utc) - 2 h` down to `floor_to_hour(now_utc) - 14 h` with `1 <= (valid - r) hours <= 54`;
2. then every run at 03 or 15 UTC within the last 40 hours (newest first), not already listed, with
   `1 <= lead <= 54` (beyond +54 h the archive lacks some fields).
Lead 0 is never used (hourly accumulations do not exist at lead 0).

### `default_opener(url)`
Returns a binary, seekable file object for the URL using
`fsspec.filesystem("http").open(url, "rb", block_size=2**14, cache_type="readahead")` (small requests: the compressed pieces we need are about 12 KB each).
A missing file must surface as `FileNotFoundError` (convert an HTTP 404 error of any exception type into it).

### `read_window(opener, url, j0, j1, i0, i1, max_levels=None) -> tuple[np.ndarray, np.ndarray | None]`
Open the file with `opener(url)` and `h5py.File(fileobj, "r")`, find the data variable (rule above), and
read only `[..., j0:j1, i0:i1]` (for 3-D variables also only the first `max_levels` levels when given).
Returns `(data as float64, level_coordinate or None)`; the level coordinate is the `height` or `pressure`
dataset (sliced the same way) for 3-D variables. Close the file.

### `window_for_domain(x, y, lats, lons) -> tuple[int, int, int, int]`
Project all target points (the outer product of `lats` and `lons`) with
`pyproj.Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)` and return `(j0, j1, i0, i1)`: the index range of
`y`/`x` that contains them, padded by 2 cells on every side and clipped to the array.

### `regrid(field, xw, yw, lats, lons) -> np.ndarray`
Bilinear interpolation of a window field with trailing dimensions `(len(yw), len(xw))` (any leading dimensions)
onto the regular lat/lon grid `(len(lats), len(lons))`: project each target point to `(x, y)`, convert to
fractional indices of the regularly spaced `xw`, `yw`, clip to the window, interpolate. Vectorised numpy.

### `pressure_on_heights(psfc_hpa, t2_c, t_lev_c, heights) -> np.ndarray`
Hydrostatic pressure (hPa) at each height level, shape `psfc.shape + (L,)`:
start at `p = psfc_hpa`, `z = 0`, `T = t2_c + 273.15`; for each level k in order:
`p_k = p_prev * exp(-9.80665 * (z_k - z_prev) / (287.05 * 0.5 * (T_k + T_prev)))`.

### `rh_on_heights(rh_plev_pct, plev_hpa, p_heights_hpa) -> np.ndarray`
`rh_plev_pct`: shape `S + (P,)` on pressure levels `plev_hpa` (1-D, DESCENDING). For every target pressure in
`p_heights_hpa` (shape `S + (L,)`) interpolate linearly in pressure between the two bracketing levels; outside the
range use the nearest level's value. Vectorised (a loop over the P levels is fine). Clip the result to 0..100.

### `fetch_valid_time(valid, now_utc, lats, lons, cache_dir, opener, log, workers=8) -> dict | None`
- For each run in `run_candidates(valid, now_utc)`:
  - cache file `{cache_dir}/ukvnative_{run:%Y%m%dT%H}_{valid:%Y%m%dT%H}_{key}.npz` where `key` = first 10 hex chars of
    sha1 of `repr((np.round(lats, 4).tolist(), np.round(lons, 4).tolist()))`. If it exists, load and return it
    (as a dict of arrays, plus `"run"` as a string `"%Y-%m-%dT%H:%M"`).
  - Otherwise read `projection_x_coordinate` / `projection_y_coordinate` from the `temperature_at_screen_level`
    file of this run/valid (FileNotFoundError -> try the next run), compute the window, then read every parameter
    of the table for this run/valid with a `ThreadPoolExecutor(max_workers=workers)` (each task = one
    `read_window`; height-level files with `max_levels` = number of heights <= `MAX_HEIGHT_M`, which is 50;
    the humidity file with `max_levels=RH_LEVELS`). If ANY file raises `FileNotFoundError`, call `log` with one
    line and try the next run. Other exceptions propagate.
  - Wind: convert speed/direction to `u = -s*sin(d)`, `v = -s*cos(d)` on the window BEFORE regridding (both the
    10 m and the level winds), regrid u and v, then convert back to speed and direction
    (`dir = degrees(arctan2(-u, -v)) % 360`). Regrid every other field directly.
  - Derive on the lat/lon grid: `pressure = pressure_on_heights(surface_pressure, temperature_2m, temperature, heights)`,
    `relative_humidity = rh_on_heights(rh on pressure levels in percent, plev in hPa, pressure)`,
    `geopotential_height = elevation[..., None] + heights` (metres above sea level).
  - Save the result with `np.savez_compressed` (temp name then `os.replace`) and return it.
- Returns None when no run has the valid time.
Per-valid-time result keys: every surface key of the table (2-D `(ny, nx)`), `elevation`, the level arrays
`temperature`, `relative_humidity`, `wind_speed`, `wind_direction`, `geopotential_height`, `pressure` (all
`(ny, nx, L)`), `heights` (1-D, L), and `run`.

### `fetch_ukv(stamps, domain, cache_dir, *, now_utc=None, opener=default_opener, log=print, workers=8) -> dict | None`
- `stamps`: list of `"YYYY-MM-DDTHH:MM"` UTC strings wanted. `domain`: dict with `lat_north`, `lat_south`,
  `lon_west`, `lon_east`. Target grid: `lats = np.linspace(lat_north, lat_south, GRID_N)` (north to south),
  `lons = np.linspace(lon_west, lon_east, GRID_N)`.
- `now_utc` defaults to `datetime.datetime.now(datetime.timezone.utc)`. Treat all datetimes as UTC; make naive
  ones aware internally so arithmetic never mixes naive and aware.
- Calls `fetch_valid_time` for each stamp in order (sequentially; the parallelism is inside), logging one line per
  stamp: which run was used and how long it took, or that it is not available.
- Returns None if no stamp was available. Otherwise a dict shaped like `nwp_fetch.fetch_model`'s:
  `"model": "ukv_native"`, `"times"`: the available stamps (in order), `"runs"`: list of run strings (same order),
  `"lats"`, `"lons"`, `"heights"`, `"levels": None`, `"elevation"` `(ny, nx)` float32,
  each surface key as float32 `(nt, ny, nx)`, each level key as float32 `(nt, ny, nx, L)`.
- Creates `cache_dir` if missing.

## Rules
- No printing except through `log`. No global state other than constants. Type hints and docstrings.
- Never download a whole file: all reads go through `read_window`.
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a docstring.
