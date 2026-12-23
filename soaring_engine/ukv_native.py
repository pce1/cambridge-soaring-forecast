"""Native reader for the Met Office "UK deterministic 2 km" (UKV) open-data archive.

The archive is a public, anonymously readable S3 bucket served over HTTPS.  Every
parameter of every valid time is a separate NetCDF-4/HDF5 file, so this module
reads only the small window of grid cells that covers the requested lat/lon box
(HTTP range reads through ``fsspec`` + ``h5py``) instead of downloading whole
files.  Results are returned in the same dictionary layout as
``nwp_fetch.fetch_model`` so that the existing forecast builder can consume this
model as a higher-resolution "ukmo" input.

Ambiguity resolutions (simplest interpretation consistent with the spec):

* ``elevation`` is one of the surface table keys but is time independent, so
  :func:`fetch_ukv` emits it once as a 2-D ``(ny, nx)`` array and excludes it
  from the stacked ``(nt, ny, nx)`` surface fields.
* ``lats``, ``lons`` and ``heights`` in the :func:`fetch_ukv` result are
  ``float32``, matching the rest of the returned arrays.
* The number of archive height levels not above ``MAX_HEIGHT_M`` (50) is a module
  constant, because it must be known before the first window read and every read
  has to go through :func:`read_window`.
* A missing file detected while reading the grid coordinates is logged with one
  line as well, exactly like a missing parameter file.
* :func:`fetch_valid_time` creates ``cache_dir`` when missing, so that it can be
  used on its own.
* Lead times are taken as whole hours (floor of the elapsed seconds), which is
  what :func:`file_url` writes into the file name.
"""

from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import os
import pathlib
import typing

import fsspec
import h5py
import numpy as np
import pyproj

BUCKET_URL = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"
PREFIX = "uk-deterministic-2km"
PROJ = (
    "+proj=laea +lat_0=54.9 +lon_0=-2.5 +x_0=0 +y_0=0 "
    "+a=6378137 +b=6356752.314140356 +units=m"
)
MAX_HEIGHT_M = 4000.0
RH_LEVELS = 11
GRID_N = 43

#: Number of archive height levels (5, 10, 20, ... m above ground) that are not
#: above :data:`MAX_HEIGHT_M`.
HEIGHT_LEVELS = 50

#: Parameter file holding the relative humidity on pressure levels (fraction).
RH_PARAM = "relative_humidity_on_pressure_levels"

#: Key under which the pressure-level humidity window is kept internally.
_RH_KEY = "_relative_humidity_plev"

#: output key -> (file name part, scale, offset)
SURFACE_PARAMS: dict[str, tuple[str, float, float]] = {
    "temperature_2m": ("temperature_at_screen_level", 1.0, -273.15),
    "dew_point_2m": ("temperature_of_dew_point_at_screen_level", 1.0, -273.15),
    "surface_pressure": ("pressure_at_surface", 0.01, 0.0),
    "shortwave_radiation": (
        "radiation_flux_in_shortwave_total_downward_at_surface",
        1.0,
        0.0,
    ),
    "heat_flux_up": ("sensible_heat_flux_at_surface", 1.0, 0.0),
    "cloud_cover_low": ("cloud_amount_of_low_cloud", 100.0, 0.0),
    "cloud_cover_mid": ("cloud_amount_of_medium_cloud", 100.0, 0.0),
    "cloud_cover_high": ("cloud_amount_of_high_cloud", 100.0, 0.0),
    "cloud_cover": ("cloud_amount_of_total_cloud", 100.0, 0.0),
    "cape": ("CAPE_surface", 1.0, 0.0),
    "precipitation": ("precipitation_accumulation-PT01H", 1000.0, 0.0),
    "wind_speed_10m": ("wind_speed_at_10m", 1.0, 0.0),
    "wind_direction_10m": ("wind_direction_at_10m", 1.0, 0.0),
    "elevation": ("height_of_orography", 1.0, 0.0),
}

#: output key -> (file name part, scale, offset)
LEVEL_PARAMS: dict[str, tuple[str, float, float]] = {
    "temperature": ("temperature_on_height_levels", 1.0, -273.15),
    "wind_speed": ("wind_speed_on_height_levels", 1.0, 0.0),
    "wind_direction": ("wind_direction_on_height_levels", 1.0, 0.0),
}

#: Level (3-D) keys of the per-valid-time and per-model results.
LEVEL_KEYS: tuple[str, ...] = (
    "temperature",
    "relative_humidity",
    "wind_speed",
    "wind_direction",
    "geopotential_height",
    "pressure",
)

#: Callable returning a binary, seekable file object for a URL.
Opener = typing.Callable[[str], typing.IO[bytes]]

_G = 9.80665
_R_D = 287.05
_KELVIN = 273.15


def _as_utc(value: datetime.datetime) -> datetime.datetime:
    """Return ``value`` as a timezone-aware UTC datetime."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


def _floor_to_hour(value: datetime.datetime) -> datetime.datetime:
    """Return ``value`` truncated down to the whole hour."""
    return value.replace(minute=0, second=0, microsecond=0)


def _lead_hours(valid: datetime.datetime, run: datetime.datetime) -> int:
    """Whole-hour lead time of ``valid`` relative to ``run``."""
    return int((valid - run).total_seconds() // 3600)


def file_url(run: datetime.datetime, valid: datetime.datetime, param: str) -> str:
    """Return the archive URL of ``param`` for the run/valid-time pair."""
    run = _as_utc(run)
    valid = _as_utc(valid)
    lead_hours = _lead_hours(valid, run)
    return (
        f"{BUCKET_URL}/{PREFIX}/{run:%Y%m%dT%H%MZ}/"
        f"{valid:%Y%m%dT%H%MZ}-PT{lead_hours:04d}H00M-{param}.nc"
    )


def run_candidates(
    valid: datetime.datetime, now_utc: datetime.datetime
) -> list[datetime.datetime]:
    """Return the runs that could hold ``valid``, newest first.

    Ordinary runs (every hour) reach +54 h; the 03 and 15 UTC runs reach +120 h
    (hourly to +54 h, 3-hourly afterwards).  Lead 0 is never used because the
    hourly accumulations do not exist at lead 0.
    """
    valid = _as_utc(valid)
    top = _floor_to_hour(_as_utc(now_utc))
    candidates: list[datetime.datetime] = []
    seen: set[datetime.datetime] = set()

    for back in range(2, 15):
        run = top - datetime.timedelta(hours=back)
        lead = _lead_hours(valid, run)
        if 1 <= lead <= 54:
            candidates.append(run)
            seen.add(run)

    for back in range(0, 41):
        run = top - datetime.timedelta(hours=back)
        if run.hour not in (3, 15) or run in seen:
            continue
        lead = _lead_hours(valid, run)
        if 1 <= lead <= 54:  # beyond +54 h the archive lacks some of the fields we need
            candidates.append(run)
            seen.add(run)

    return candidates


def _looks_like_404(exc: BaseException) -> bool:
    """Return True when ``exc`` reports an HTTP 404 (of any exception type)."""
    for attr in ("status", "code", "status_code"):
        if getattr(exc, attr, None) == 404:
            return True
    response = getattr(exc, "response", None)
    if response is not None:
        for attr in ("status", "code", "status_code"):
            if getattr(response, attr, None) == 404:
                return True
    text = str(exc).lower()
    return "404" in text or "not found" in text


def default_opener(url: str) -> typing.IO[bytes]:
    """Open ``url`` for buffered binary reading through HTTP range requests."""
    filesystem = fsspec.filesystem("http")
    try:
        return filesystem.open(
            url, "rb", block_size=2**14, cache_type="readahead"
        )
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 - any 404 flavour becomes FileNotFoundError
        if _looks_like_404(exc):
            raise FileNotFoundError(f"HTTP 404 for {url}") from exc
        raise


def _open_dataset(opener: Opener, url: str) -> tuple[typing.IO[bytes], h5py.File]:
    """Open ``url`` with ``opener`` and return ``(fileobj, h5py file)``."""
    try:
        fileobj = opener(url)
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001 - any 404 flavour becomes FileNotFoundError
        if _looks_like_404(exc):
            raise FileNotFoundError(f"HTTP 404 for {url}") from exc
        raise
    try:
        handle = h5py.File(fileobj, "r")
    except Exception as exc:  # noqa: BLE001 - lazily raised 404s
        fileobj.close()
        if _looks_like_404(exc):
            raise FileNotFoundError(f"HTTP 404 for {url}") from exc
        raise
    return fileobj, handle


def _find_data_variable(handle: h5py.File) -> str:
    """Return the name of the data variable of an archive file.

    The data variable is the first dataset that is floating point, has
    ``ndim >= 2``, whose last two dimensions equal ``(len(y), len(x))`` and whose
    name is neither ``"flag"`` nor ends in ``"_bnds"``.
    """
    nx = len(handle["projection_x_coordinate"])
    ny = len(handle["projection_y_coordinate"])
    for name in handle:
        if name == "flag" or name.endswith("_bnds"):
            continue
        item = handle[name]
        if not isinstance(item, h5py.Dataset):
            continue
        if item.ndim < 2:
            continue
        if not np.issubdtype(item.dtype, np.floating):
            continue
        if tuple(item.shape[-2:]) != (ny, nx):
            continue
        return name
    raise KeyError(f"no data variable found (expected trailing shape {(ny, nx)})")


def read_window(
    opener: Opener,
    url: str,
    j0: int,
    j1: int,
    i0: int,
    i1: int,
    max_levels: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read the window ``[..., j0:j1, i0:i1]`` of the data variable of ``url``.

    For 3-D variables only the first ``max_levels`` levels are read when given,
    and the matching ``height`` or ``pressure`` coordinate is returned as well.
    """
    fileobj, handle = _open_dataset(opener, url)
    try:
        dataset = handle[_find_data_variable(handle)]
        level: np.ndarray | None = None
        if dataset.ndim == 3:
            n_levels = dataset.shape[0]
            if max_levels is not None:
                n_levels = min(int(max_levels), n_levels)
            data = dataset[0:n_levels, j0:j1, i0:i1]
            for coord_name in ("height", "pressure"):
                if coord_name in handle:
                    level = np.asarray(
                        handle[coord_name][0:n_levels], dtype=np.float64
                    )
                    break
        else:
            data = dataset[..., j0:j1, i0:i1]
        return np.asarray(data, dtype=np.float64), level
    finally:
        handle.close()
        fileobj.close()


def _read_coordinates(opener: Opener, url: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the 1-D ``(x, y)`` projection coordinates of an archive file."""
    fileobj, handle = _open_dataset(opener, url)
    try:
        x = np.asarray(handle["projection_x_coordinate"][...], dtype=np.float64)
        y = np.asarray(handle["projection_y_coordinate"][...], dtype=np.float64)
        return x, y
    finally:
        handle.close()
        fileobj.close()


def window_for_domain(
    x: np.ndarray, y: np.ndarray, lats: np.ndarray, lons: np.ndarray
) -> tuple[int, int, int, int]:
    """Return ``(j0, j1, i0, i1)`` of the grid window covering the target box.

    All target points (the outer product of ``lats`` and ``lons``) are projected
    to the model grid; the index range containing them is padded by two cells on
    every side and clipped to the array.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    x_target, y_target = transformer.transform(lon_grid, lat_grid)

    def _range(axis: np.ndarray, values: np.ndarray) -> tuple[int, int]:
        n = axis.size
        lo = int(np.searchsorted(axis, float(values.min()), side="right")) - 1
        hi = int(np.searchsorted(axis, float(values.max()), side="left"))
        lo = min(max(lo, 0), n - 1)
        hi = min(max(hi, 0), n - 1)
        start = max(0, lo - 2)
        stop = min(n, hi + 2 + 1)
        return start, stop

    j0, j1 = _range(y, y_target)
    i0, i1 = _range(x, x_target)
    return j0, j1, i0, i1


def _fractional_index(target: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Fractional index of ``target`` on the regularly spaced ``axis``."""
    n = axis.size
    if n < 2:
        return np.zeros(np.shape(target), dtype=np.float64)
    span = float(axis[-1] - axis[0])
    if span == 0.0:
        return np.zeros(np.shape(target), dtype=np.float64)
    frac = (target - axis[0]) / span * (n - 1)
    return np.clip(frac, 0.0, float(n - 1))


def regrid(
    field: np.ndarray,
    xw: np.ndarray,
    yw: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate a window field onto the regular lat/lon grid.

    ``field`` may have any leading dimensions; its trailing dimensions must be
    ``(len(yw), len(xw))``.  The result has trailing dimensions
    ``(len(lats), len(lons))``.
    """
    field = np.asarray(field, dtype=np.float64)
    xw = np.asarray(xw, dtype=np.float64)
    yw = np.asarray(yw, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    x_target, y_target = transformer.transform(lon_grid, lat_grid)

    fx = _fractional_index(x_target, xw)
    fy = _fractional_index(y_target, yw)

    nx = xw.size
    ny = yw.size
    if nx > 1:
        i0 = np.minimum(np.floor(fx).astype(np.intp), nx - 2)
        i1 = i0 + 1
        wx = fx - i0
    else:
        i0 = np.zeros(fx.shape, dtype=np.intp)
        i1 = i0
        wx = np.zeros(fx.shape, dtype=np.float64)
    if ny > 1:
        j0 = np.minimum(np.floor(fy).astype(np.intp), ny - 2)
        j1 = j0 + 1
        wy = fy - j0
    else:
        j0 = np.zeros(fy.shape, dtype=np.intp)
        j1 = j0
        wy = np.zeros(fy.shape, dtype=np.float64)

    lead = field.ndim - 2
    weight_shape = (1,) * lead + fx.shape
    w00 = ((1.0 - wy) * (1.0 - wx)).reshape(weight_shape)
    w01 = ((1.0 - wy) * wx).reshape(weight_shape)
    w10 = (wy * (1.0 - wx)).reshape(weight_shape)
    w11 = (wy * wx).reshape(weight_shape)

    return (
        field[..., j0, i0] * w00
        + field[..., j0, i1] * w01
        + field[..., j1, i0] * w10
        + field[..., j1, i1] * w11
    )


def pressure_on_heights(
    psfc_hpa: np.ndarray,
    t2_c: np.ndarray,
    t_lev_c: np.ndarray,
    heights: np.ndarray,
) -> np.ndarray:
    """Hydrostatic pressure (hPa) at each height level, shape ``psfc.shape + (L,)``."""
    psfc = np.asarray(psfc_hpa, dtype=np.float64)
    t_prev = np.asarray(t2_c, dtype=np.float64) + _KELVIN
    t_lev = np.asarray(t_lev_c, dtype=np.float64)
    level_heights = np.asarray(heights, dtype=np.float64).reshape(-1)

    p_prev = psfc
    z_prev = 0.0
    out = np.empty(psfc.shape + (level_heights.size,), dtype=np.float64)
    for k in range(level_heights.size):
        t_k = t_lev[..., k] + _KELVIN
        p_k = p_prev * np.exp(
            -_G * (level_heights[k] - z_prev) / (_R_D * 0.5 * (t_k + t_prev))
        )
        out[..., k] = p_k
        p_prev = p_k
        t_prev = t_k
        z_prev = float(level_heights[k])
    return out


def rh_on_heights(
    rh_plev_pct: np.ndarray,
    plev_hpa: np.ndarray,
    p_heights_hpa: np.ndarray,
) -> np.ndarray:
    """Interpolate pressure-level relative humidity onto target pressures.

    ``rh_plev_pct`` has shape ``S + (P,)`` on the DESCENDING pressure levels
    ``plev_hpa``; ``p_heights_hpa`` has shape ``S + (L,)``.  Interpolation is
    linear in pressure between the two bracketing levels; outside the range the
    nearest level's value is used.  The result is clipped to 0..100.
    """
    rh = np.asarray(rh_plev_pct, dtype=np.float64)
    plev = np.asarray(plev_hpa, dtype=np.float64).reshape(-1)
    p = np.asarray(p_heights_hpa, dtype=np.float64)

    out = np.where(p >= plev[0], rh[..., 0][..., None], rh[..., -1][..., None])
    for k in range(plev.size - 1):
        p_hi = float(plev[k])
        p_lo = float(plev[k + 1])
        if p_hi == p_lo:
            continue
        mask = (p <= p_hi) & (p >= p_lo)
        weight = (p_hi - p) / (p_hi - p_lo)
        interp = (
            rh[..., k][..., None] * (1.0 - weight)
            + rh[..., k + 1][..., None] * weight
        )
        out = np.where(mask, interp, out)
    return np.clip(out, 0.0, 100.0)


def _wind_uv(
    speed: np.ndarray, direction_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert wind speed and direction (degrees, from) to ``(u, v)``."""
    direction = np.deg2rad(direction_deg)
    return -speed * np.sin(direction), -speed * np.cos(direction)


def _uv_to_wind(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(u, v)`` to wind speed and direction (degrees, from)."""
    speed = np.hypot(u, v)
    direction = np.degrees(np.arctan2(-u, -v)) % 360.0
    return speed, direction


def _regrid_wind(
    speed: np.ndarray,
    direction_deg: np.ndarray,
    xw: np.ndarray,
    yw: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid wind speed/direction through the vector components."""
    u, v = _wind_uv(speed, direction_deg)
    u = regrid(u, xw, yw, lats, lons)
    v = regrid(v, xw, yw, lats, lons)
    return _uv_to_wind(u, v)


def _domain_key(lats: np.ndarray, lons: np.ndarray) -> str:
    """Cache key derived from the (rounded) target grid."""
    source = repr((np.round(lats, 4).tolist(), np.round(lons, 4).tolist()))
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:10]


def _load_cache(path: pathlib.Path) -> dict[str, typing.Any]:
    """Load a cached per-valid-time result."""
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, typing.Any] = {
            name: np.asarray(data[name]) for name in data.files
        }
    if "run" in out:
        out["run"] = str(np.asarray(out["run"]).reshape(-1)[0])
    return out


def _save_cache(path: pathlib.Path, result: dict[str, typing.Any]) -> None:
    """Save a per-valid-time result atomically."""
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **result)
    os.replace(tmp, path)


def _assemble(
    raw: dict[str, tuple[np.ndarray, np.ndarray | None]],
    xw: np.ndarray,
    yw: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
) -> dict[str, typing.Any]:
    """Convert, regrid and derive all fields on the lat/lon grid."""
    out: dict[str, typing.Any] = {}

    for key, (_param, scale, offset) in SURFACE_PARAMS.items():
        if key in ("wind_speed_10m", "wind_direction_10m"):
            continue
        out[key] = regrid(raw[key][0] * scale + offset, xw, yw, lats, lons)

    speed, direction = _regrid_wind(
        raw["wind_speed_10m"][0],
        raw["wind_direction_10m"][0],
        xw,
        yw,
        lats,
        lons,
    )
    out["wind_speed_10m"] = speed
    out["wind_direction_10m"] = direction

    heights = np.asarray(raw["temperature"][1], dtype=np.float64).reshape(-1)

    for key, (_param, scale, offset) in LEVEL_PARAMS.items():
        if key in ("wind_speed", "wind_direction"):
            continue
        field = regrid(raw[key][0] * scale + offset, xw, yw, lats, lons)
        out[key] = np.moveaxis(field, 0, -1)

    wind_speed_param = LEVEL_PARAMS["wind_speed"]
    wind_dir_param = LEVEL_PARAMS["wind_direction"]
    speed, direction = _regrid_wind(
        raw["wind_speed"][0] * wind_speed_param[1] + wind_speed_param[2],
        raw["wind_direction"][0] * wind_dir_param[1] + wind_dir_param[2],
        xw,
        yw,
        lats,
        lons,
    )
    out["wind_speed"] = np.moveaxis(speed, 0, -1)
    out["wind_direction"] = np.moveaxis(direction, 0, -1)

    rh_pct = np.moveaxis(regrid(raw[_RH_KEY][0] * 100.0, xw, yw, lats, lons), 0, -1)
    plev_hpa = np.asarray(raw[_RH_KEY][1], dtype=np.float64).reshape(-1) / 100.0

    out["pressure"] = pressure_on_heights(
        out["surface_pressure"], out["temperature_2m"], out["temperature"], heights
    )
    out["relative_humidity"] = rh_on_heights(rh_pct, plev_hpa, out["pressure"])
    out["geopotential_height"] = out["elevation"][..., None] + heights
    out["heights"] = heights
    return out


def fetch_valid_time(
    valid: datetime.datetime,
    now_utc: datetime.datetime,
    lats: np.ndarray,
    lons: np.ndarray,
    cache_dir: str | os.PathLike[str],
    opener: Opener,
    log: typing.Callable[[str], None],
    workers: int = 8,
) -> dict[str, typing.Any] | None:
    """Fetch one valid time of the UKV archive for the lat/lon box.

    Returns the per-valid-time dictionary (surface keys, level arrays, ``heights``
    and ``run``), or ``None`` when no candidate run holds the valid time.
    """
    valid = _as_utc(valid)
    now = _as_utc(now_utc)
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    key = _domain_key(lats, lons)
    directory = pathlib.Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)

    for run in run_candidates(valid, now):
        cache_path = (
            directory / f"ukvnative_{run:%Y%m%dT%H}_{valid:%Y%m%dT%H}_{key}.npz"
        )
        if cache_path.exists():
            return _load_cache(cache_path)

        coord_param = SURFACE_PARAMS["temperature_2m"][0]
        try:
            x, y = _read_coordinates(opener, file_url(run, valid, coord_param))
        except FileNotFoundError:
            log(
                f"ukv_native: {valid:%Y-%m-%dT%H:%M} not in run "
                f"{run:%Y-%m-%dT%H:%M}Z (missing {coord_param})"
            )
            continue

        j0, j1, i0, i1 = window_for_domain(x, y, lats, lons)
        xw = x[i0:i1]
        yw = y[j0:j1]

        tasks: list[tuple[str, str, int | None]] = []
        for out_key, (param, _scale, _offset) in SURFACE_PARAMS.items():
            tasks.append((out_key, param, None))
        for out_key, (param, _scale, _offset) in LEVEL_PARAMS.items():
            tasks.append((out_key, param, HEIGHT_LEVELS))
        tasks.append((_RH_KEY, RH_PARAM, RH_LEVELS))

        raw: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    read_window,
                    opener,
                    file_url(run, valid, param),
                    j0,
                    j1,
                    i0,
                    i1,
                    max_levels,
                ): out_key
                for out_key, param, max_levels in tasks
            }
            try:
                for future in concurrent.futures.as_completed(futures):
                    raw[futures[future]] = future.result()
            except FileNotFoundError:
                for future in futures:
                    future.cancel()
                log(
                    f"ukv_native: {valid:%Y-%m-%dT%H:%M} not complete in run "
                    f"{run:%Y-%m-%dT%H:%M}Z (missing file)"
                )
                continue

        result = _assemble(raw, xw, yw, lats, lons)
        result["run"] = f"{run:%Y-%m-%dT%H:%M}"
        _save_cache(cache_path, result)
        return result

    return None


def _fetch_stamp(job, opener=None):
    """Fetch one valid time; returns (stamp, result or None, seconds, log lines). Runs in a worker process."""
    stamp, now, lats, lons, directory, workers = job
    lines: list[str] = []
    valid = _as_utc(datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M"))
    started = datetime.datetime.now(datetime.timezone.utc)
    result = None
    for attempt in range(3):
        # the archive sometimes drops a connection: try the hour again, and never let one hour stop the rest
        try:
            result = fetch_valid_time(valid, now, lats, lons, directory, opener or default_opener, lines.append, workers)
            break
        except Exception as error:
            lines.append(f"ukv_native: {stamp} attempt {attempt + 1} failed: {error!r}")
    elapsed = (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds()
    return stamp, result, elapsed, lines


def fetch_ukv(
    stamps: typing.Sequence[str],
    domain: typing.Mapping[str, float],
    cache_dir: str | os.PathLike[str],
    *,
    now_utc: datetime.datetime | None = None,
    opener: Opener = default_opener,
    log: typing.Callable[[str], None] = print,
    workers: int = 8,
) -> dict[str, typing.Any] | None:
    """Fetch several valid times of the UKV archive for a lat/lon box.

    ``stamps`` are ``"YYYY-MM-DDTHH:MM"`` UTC strings; ``domain`` holds
    ``lat_north``, ``lat_south``, ``lon_west`` and ``lon_east``.  The result is
    shaped like ``nwp_fetch.fetch_model``'s, or ``None`` when nothing is
    available.
    """
    lats = np.linspace(
        float(domain["lat_north"]), float(domain["lat_south"]), GRID_N
    )
    lons = np.linspace(float(domain["lon_west"]), float(domain["lon_east"]), GRID_N)
    now = (
        _as_utc(now_utc)
        if now_utc is not None
        else datetime.datetime.now(datetime.timezone.utc)
    )
    directory = pathlib.Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)

    times: list[str] = []
    runs: list[str] = []
    results: list[dict[str, typing.Any]] = []
    jobs = [(stamp, now, lats, lons, directory, workers) for stamp in stamps]
    if opener is default_opener and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(6, len(jobs))) as pool:
            outcomes = list(pool.map(_fetch_stamp, jobs))
    else:
        outcomes = [_fetch_stamp(job, opener) for job in jobs]
    for stamp, result, elapsed, lines in outcomes:
        for line in lines:
            log(line)
        if result is None:
            log(f"ukv_native: {stamp} not available ({elapsed:.1f} s)")
            continue
        times.append(stamp)
        runs.append(str(result["run"]))
        results.append(result)
        log(f"ukv_native: {stamp} from run {result['run']} ({elapsed:.1f} s)")

    if not results:
        return None

    first = results[0]
    out: dict[str, typing.Any] = {
        "model": "ukv_native",
        "times": times,
        "runs": runs,
        "lats": np.asarray(lats, dtype=np.float32),
        "lons": np.asarray(lons, dtype=np.float32),
        "heights": np.asarray(first["heights"], dtype=np.float32).reshape(-1),
        "levels": None,
        "elevation": np.asarray(first["elevation"], dtype=np.float32),
    }
    for key in SURFACE_PARAMS:
        if key == "elevation":
            continue
        out[key] = np.stack(
            [np.asarray(item[key], dtype=np.float32) for item in results], axis=0
        )
    for key in LEVEL_KEYS:
        out[key] = np.stack(
            [np.asarray(item[key], dtype=np.float32) for item in results], axis=0
        )
    return out
