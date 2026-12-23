from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from soaring_engine import blphysics as bp
from soaring_engine import nwp_fetch


RASTER_CHANNELS = {
    "static": [
        {"key": "terrain", "channel": 0, "vmin": -15.0, "vmax": 225.0},
        {
            "key": "thermal_source",
            "channel": 1,
            "vmin": 0.0,
            "vmax": 1.6,
        },
        {"key": "landcover_id", "channel": 2, "vmin": 0, "vmax": 255},
    ],
    "A": [
        {"key": "wstar", "channel": 0, "vmin": 0.0, "vmax": 1000.0},
        {"key": "hglider", "channel": 1, "vmin": 0.0, "vmax": 8000.0},
        {"key": "cubase", "channel": 2, "vmin": 0.0, "vmax": 8000.0},
    ],
    "B": [
        {"key": "ridge_conv", "channel": 0, "vmin": -200.0, "vmax": 200.0},
        {"key": "sfcshf", "channel": 1, "vmin": 0.0, "vmax": 500.0},
        {"key": "stars", "channel": 2, "vmin": 0.0, "vmax": 5.0},
    ],
    "C": [
        {"key": "blwind_kt", "channel": 0, "vmin": 0.0, "vmax": 40.0},
        {"key": "bsratio", "channel": 1, "vmin": 0.0, "vmax": 15.0},
        {"key": "confidence", "channel": 2, "vmin": 20.0, "vmax": 100.0},
    ],
}


def to_fine(
    field: np.ndarray,
    grid_lats: Sequence[float],
    grid_lons: Sequence[float],
    fine_lats: Sequence[float],
    fine_lons: Sequence[float],
) -> np.ndarray:
    """Bilinearly interpolate a coarse field onto the fine grid.

    The coarse latitude axis is reversed for interpolation because model grid
    latitudes run north to south. The separable interpolation uses ``np.interp``
    in latitude and longitude, with edge values used outside the coarse grid.
    Coarse NaNs are replaced by the coarse field's NaN mean.
    """
    values = np.asarray(field, dtype=np.float64)
    latitudes = np.asarray(grid_lats, dtype=np.float64)
    longitudes = np.asarray(grid_lons, dtype=np.float64)
    target_lats = np.asarray(fine_lats, dtype=np.float64)
    target_lons = np.asarray(fine_lons, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError("field must be a two-dimensional array")
    if values.shape != (latitudes.size, longitudes.size):
        raise ValueError("field shape does not match the coarse grid")
    if latitudes.size < 2 or longitudes.size < 2:
        raise ValueError("the coarse grid must have at least two points per axis")

    with np.errstate(all="ignore"):
        nan_mask = np.isnan(values)
        valid_count = int((~nan_mask).sum())
        if valid_count:
            nan_mean = float(np.sum(np.where(nan_mask, 0.0, values)) / valid_count)
            interpolated_field = np.where(nan_mask, nan_mean, values)
        else:
            interpolated_field = np.full(values.shape, np.nan, dtype=np.float64)

    latitude_order = np.argsort(latitudes)
    sorted_lats = latitudes[latitude_order]
    flipped = interpolated_field[latitude_order, :]

    latitude_interpolated = np.empty(
        (target_lats.size, longitudes.size), dtype=np.float64
    )
    for column in range(longitudes.size):
        latitude_interpolated[:, column] = np.interp(
            target_lats, sorted_lats, flipped[:, column]
        )

    longitude_interpolated = np.empty(
        (target_lats.size, target_lons.size), dtype=np.float64
    )
    for row in range(target_lats.size):
        longitude_interpolated[row, :] = np.interp(
            target_lons, longitudes, latitude_interpolated[row, :]
        )

    return longitude_interpolated


def box_mean(a: np.ndarray, size: int = 7) -> np.ndarray:
    """Return a mean filtered with edge-replicated padding.

    The integral image avoids a loop over individual image pixels. For an even
    window size, the extra replicated row or column is placed on the trailing
    side of the window.
    """
    if size <= 0:
        raise ValueError("size must be positive")

    values = np.asarray(a, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("a must be a two-dimensional array")

    before = size // 2
    after = size - before - 1
    with np.errstate(all="ignore"):
        padded = np.pad(values, ((before, after), (before, after)), mode="edge")
        cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        integral = np.pad(
            cumulative,
            ((1, 0), (1, 0)),
            mode="constant",
            constant_values=0.0,
        )
        total = (
            integral[size:, size:]
            - integral[:-size, size:]
            - integral[size:, :-size]
            + integral[:-size, :-size]
        )
        return total / float(size * size)


def _nanmean_axis0(values: np.ndarray) -> np.ndarray:
    """Compute a NaN mean without emitting all-NaN slice warnings."""
    array = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(array)
    count = valid.sum(axis=0)
    total = np.where(valid, array, 0.0).sum(axis=0)
    result = np.full(total.shape, np.nan, dtype=np.float64)
    return np.divide(total, count, out=result, where=count > 0)


def _nanstd_axis0(values: np.ndarray) -> np.ndarray:
    """Compute a population NaN standard deviation without warnings."""
    array = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(array)
    count = valid.sum(axis=0)
    total = np.where(valid, array, 0.0).sum(axis=0)
    mean = np.full(total.shape, np.nan, dtype=np.float64)
    mean = np.divide(total, count, out=mean, where=count > 0)
    squared = np.where(valid, (array - mean) ** 2, 0.0).sum(axis=0)
    result = np.full(total.shape, np.nan, dtype=np.float64)
    return np.sqrt(
        np.divide(squared, count, out=result, where=count > 0)
    )


def model_physics(
    m: dict[str, Any],
    ti: int,
    h_up: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute boundary-layer diagnostics for one model time.

    The ``lcl`` field uses the mixing-layer LCL because it represents the
    cloud base relevant to a boundary-layer thermal, rather than the surface
    parcel LCL.
    """
    t2 = np.asarray(m["temperature_2m"][ti], dtype=np.float64)
    td2 = np.asarray(m["dew_point_2m"][ti], dtype=np.float64)
    psfc = np.asarray(m["surface_pressure"][ti], dtype=np.float64)
    elevation = np.asarray(m["elevation"], dtype=np.float64)
    t_levels = np.asarray(m["temperature"][ti], dtype=np.float64)
    rh_levels = np.asarray(m["relative_humidity"][ti], dtype=np.float64)
    z_levels = np.asarray(m["geopotential_height"][ti], dtype=np.float64)
    levels = np.asarray(m["pressure"][ti] if m.get("pressure") is not None else m["levels"], dtype=np.float64)
    heat_flux = np.asarray(h_up, dtype=np.float64)

    with np.errstate(all="ignore"):
        u10, v10 = bp.uv_from_speed_dir(
            m["wind_speed_10m"][ti], m["wind_direction_10m"][ti]
        )
        u_levels, v_levels = bp.uv_from_speed_dir(
            m["wind_speed"][ti], m["wind_direction"][ti]
        )
        bl = bp.convective_bl(
            t2,
            td2,
            psfc,
            elevation,
            heat_flux,
            t_levels,
            rh_levels,
            z_levels,
            levels,
        )
        cloud = bp.cloud_condensation(
            t2,
            td2,
            psfc,
            elevation,
            bl["zi_m"],
            t_levels,
            rh_levels,
            z_levels,
            levels,
        )
        wind = bp.bl_wind(
            u10,
            v10,
            u_levels,
            v_levels,
            z_levels,
            elevation,
            bl["zi_m"],
        )

    result = {
        "h": heat_flux,
        "zi": bl["zi_m"],
        "wstar": bl["wstar_ms"],
        "lcl": cloud["lcl_ml_m"],
        "t2": t2,
        "td2": td2,
        "u10": u10,
        "v10": v10,
        "u_bl": wind["u_bl"],
        "v_bl": wind["v_bl"],
        "shear": wind["shear_ms"],
        "rain": m["precipitation"][ti],
        "elev": elevation,
        "spd10": m["wind_speed_10m"][ti],
    }
    # Cloud amounts (%) and CAPE for the site charts; absent in older downloads
    missing = np.full(np.shape(elevation), np.nan)
    for key, name in (("cloud_low", "cloud_cover_low"), ("cloud_mid", "cloud_cover_mid"),
                      ("cloud_high", "cloud_cover_high"), ("cape", "cape")):
        result[key] = m[name][ti] if name in m else missing
    return {key: np.asarray(value, dtype=np.float64) for key, value in result.items()}


def _coarse_divergence(
    u_bl: np.ndarray,
    v_bl: np.ndarray,
    grid_lats: Sequence[float],
    grid_lons: Sequence[float],
) -> np.ndarray:
    """Horizontal divergence du/dx + dv/dy (1/s) on the coarse grid; rows run north to south."""
    lat = np.deg2rad(np.asarray(grid_lats, dtype=np.float64))
    lon = np.deg2rad(np.asarray(grid_lons, dtype=np.float64))
    radius = 6371000.0
    du_dx = np.gradient(u_bl, radius * lon, axis=1) / np.cos(lat)[:, None]
    dv_dy = np.gradient(v_bl, radius * lat, axis=0)   # the decreasing coordinate gives the right sign
    return du_dx + dv_dy


def _rounded(value: Any, digits: int | None = None) -> int | float | None:
    """Return a JSON-safe rounded Python number."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    rounded = round(numeric, digits)
    if digits is None:
        return int(rounded)
    return float(rounded)


def _json_list(values: np.ndarray, digits: int | None = None) -> list[Any]:
    """Return a nested JSON-safe list from a two-dimensional array."""
    return [
        [_rounded(value, digits) for value in row]
        for row in np.asarray(values)
    ]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON object to a temporary file and atomically replace it."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_forecast(
    out_dir: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str],
    *,
    fetch: Callable[..., dict[str, Any]] = nwp_fetch.fetch_model,
    native_fetch: Callable[..., dict[str, Any] | None] | None = None,
    now_utc: datetime.datetime | None = None,
    pace_s: float = 31.0,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build the local 150 m soaring forecast and its web-viewer metadata."""
    output_path = Path(out_dir)
    raster_path = output_path / "rasters"
    raster_path.mkdir(parents=True, exist_ok=True)

    domain_path = Path(__file__).resolve().parent / "domain.json"
    with domain_path.open("r", encoding="utf-8") as domain_file:
        domain_document = json.load(domain_file)

    domain = domain_document["domain"]
    hours = [str(hour) for hour in domain_document["hours"]]
    grid_lats = [float(value) for value in domain_document["grid_lats"]]
    grid_lons = [float(value) for value in domain_document["grid_lons"]]
    sites = list(domain_document.get("sites", []))

    nx = int(domain["nx"])
    ny = int(domain["ny"])
    lat_north = float(domain["lat_north"])
    lat_south = float(domain["lat_south"])
    lon_west = float(domain["lon_west"])
    lon_east = float(domain["lon_east"])
    dlat = float(domain["dlat"])
    dlon = float(domain["dlon"])
    dx_m = float(domain["dx_m"])

    fine_lats = lat_north - (np.arange(ny, dtype=np.float64) + 0.5) * dlat
    fine_lons = lon_west + (np.arange(nx, dtype=np.float64) + 0.5) * dlon

    static_path = raster_path / "static_150m.webp"
    with Image.open(static_path) as static_image:
        static_rgb = np.asarray(static_image.convert("RGB"), dtype=np.uint8)
    if static_rgb.shape != (ny, nx, 3):
        raise ValueError(
            f"static raster shape {static_rgb.shape} does not match ({ny}, {nx}, 3)"
        )

    with np.errstate(all="ignore"):
        dem_m = -15.0 + static_rgb[:, :, 0].astype(np.float64) / 255.0 * 240.0
        sens_norm = (
            static_rgb[:, :, 1].astype(np.float64) / 255.0 * 1.6
        )
        s_smooth = box_mean(sens_norm, 7)
        dem_ft = dem_m * bp.M_TO_FT

        dz_dx = np.zeros((ny, nx), dtype=np.float64)
        dz_dy = np.zeros((ny, nx), dtype=np.float64)
        dz_dx[:, 1:-1] = (dem_m[:, 2:] - dem_m[:, :-2]) / (2.0 * dx_m)
        dz_dy[1:-1, :] = (dem_m[:-2, :] - dem_m[2:, :]) / (2.0 * dx_m)

    uk = fetch(
        "ukmo_seamless",
        grid_lats,
        grid_lons,
        cache_dir,
        pace_s=pace_s,
        log=log,
    )
    icon = fetch(
        "icon_seamless",
        grid_lats,
        grid_lons,
        cache_dir,
        pace_s=pace_s,
        log=log,
    )

    candidate_dates: list[str] = []
    for timestamp in uk["times"]:
        date = str(timestamp)[:10]
        if date not in candidate_dates:
            candidate_dates.append(date)
        if len(candidate_dates) == 5:
            break

    # Optional: the Met Office model at its full 2 km detail and 50 height levels, for the hours it has.
    # Hours it lacks (and any failure) fall back to the coarser download above.
    native = None
    if native_fetch is not None:
        stamps = [f"{d}T{h[:2]}:00" for d in candidate_dates for h in hours]
        try:
            native = native_fetch(stamps, domain, Path(cache_dir) / "ukv", now_utc=now_utc, log=log)
        except Exception as error:  # the forecast must still be produced without it
            log(f"Met Office 2 km archive not used: {error!r}")
    native_time_indices = {} if native is None else {str(v): i for i, v in enumerate(native["times"])}

    uk_time_indices = {str(value): index for index, value in enumerate(uk["times"])}
    icon_time_indices = {
        str(value): index for index, value in enumerate(icon["times"])
    }

    site_outputs: list[dict[str, Any]] = []
    for site in sites:
        site_lat = float(site["lat"])
        site_lon = float(site["lon"])
        row = int((lat_north - site_lat) / dlat)
        column = int((site_lon - lon_west) / dlon)
        if row < 0 or row >= ny or column < 0 or column >= nx:
            continue
        site_copy = dict(site)
        site_copy["row"] = row
        site_copy["col"] = column
        site_copy["timeline"] = {}
        site_outputs.append(site_copy)

    barb_grid: dict[str, Any] = {
        "lats": grid_lats,
        "lons": grid_lons,
        "vectors": {},
    }
    written_dates: list[str] = []
    written_hours: dict[str, list[str]] = {}
    total_written = 0
    native_hours = 0

    for date in candidate_dates:
        for hour in hours:
            stamp = f"{date}T{hour[:2]}:00"
            if stamp not in uk_time_indices or stamp not in icon_time_indices:
                log(f"Skipping {stamp}: not present in both models")
                continue

            ti_uk = uk_time_indices[stamp]
            ti_icon = icon_time_indices[stamp]

            with np.errstate(all="ignore"):
                h_icon = -np.asarray(
                    icon["sensible_heat_flux"][ti_icon], dtype=np.float64
                )
                if bool(np.all(np.isnan(h_icon))):
                    log(f"Skipping {stamp}: ICON sensible heat flux is entirely NaN")
                    continue

                shortwave_uk = np.asarray(
                    uk["shortwave_radiation"][ti_uk], dtype=np.float64
                )
                shortwave_icon = np.asarray(
                    icon["shortwave_radiation"][ti_icon], dtype=np.float64
                )
                ratio = np.where(
                    np.isfinite(shortwave_uk)
                    & np.isfinite(shortwave_icon)
                    & (shortwave_icon > 20.0),
                    np.clip(shortwave_uk / shortwave_icon, 0.3, 2.0),
                    1.0,
                )
                h_uk = np.where(h_icon > 0.0, h_icon * ratio, h_icon)

                if stamp in native_time_indices:
                    ti_native = native_time_indices[stamp]
                    physics_uk = model_physics(native, ti_native, native["heat_flux_up"][ti_native])
                    g_lats, g_lons = native["lats"], native["lons"]
                    native_hours += 1
                else:
                    physics_uk = model_physics(uk, ti_uk, h_uk)
                    g_lats, g_lons = grid_lats, grid_lons
                physics_icon = model_physics(icon, ti_icon, h_icon)
                if len(g_lats) != len(grid_lats):
                    # bring the coarser model onto the finer grid before averaging
                    physics_icon = {key: to_fine(value, grid_lats, grid_lons, g_lats, g_lons) for key, value in physics_icon.items()}
                blend = {
                    key: _nanmean_axis0(
                        np.stack([physics_uk[key], physics_icon[key]], axis=0)
                    )
                    for key in physics_uk
                }
                spread_temperature = _nanstd_axis0(
                    np.stack([physics_uk["t2"], physics_icon["t2"]], axis=0)
                )
                spread_wind = _nanstd_axis0(
                    np.stack([physics_uk["spd10"], physics_icon["spd10"]], axis=0)
                )

                blend["spread_temperature"] = spread_temperature
                blend["spread_wind"] = spread_wind
                blend["w_conv"] = (
                    -_coarse_divergence(blend["u_bl"], blend["v_bl"], g_lats, g_lons)
                    * 0.5 * np.maximum(blend["zi"], 300.0)
                )

                def fine(key: str) -> np.ndarray:
                    return to_fine(
                        blend[key], g_lats, g_lons, fine_lats, fine_lons
                    )

                h_f = fine("h")
                sfcshf = np.clip(h_f, 0.0, None) * sens_norm
                wstar_f = fine("wstar") * np.cbrt(
                    np.clip(s_smooth, 0.3, 2.0)
                )
                zi_f = fine("zi")
                lcl_f = fine("lcl")
                top_agl = zi_f * bp.usable_fraction(wstar_f)
                use_agl = np.minimum(top_agl, lcl_f)
                wstar_fpm = wstar_f * bp.MS_TO_FPM
                hglider_ft = (dem_m + use_agl) * bp.M_TO_FT
                cubase_ft = (dem_m + lcl_f) * bp.M_TO_FT
                bltop_ft = (dem_m + zi_f) * bp.M_TO_FT

                u10_f = fine("u10")
                v10_f = fine("v10")
                u_bl_f = fine("u_bl")
                v_bl_f = fine("v_bl")
                ridge_fpm = (
                    u10_f * dz_dx
                    + v10_f * dz_dy
                    + fine("w_conv")
                ) * bp.MS_TO_FPM
                blwind_kt = np.hypot(u_bl_f, v_bl_f) * bp.MS_TO_KT
                bsr = bp.bs_ratio(wstar_f, fine("shear"))
                confidence = np.clip(
                    94.0
                    - (
                        14.0 * fine("spread_temperature")
                        + 6.0 * fine("spread_wind")
                    ),
                    25.0,
                    98.0,
                )
                rain_f = fine("rain")
                bse = (
                    1.0
                    / (
                        1.0
                        + np.exp(-(bsr - 2.2) / 1.5)
                    )
                    * 0.45
                    + 0.55
                )
                stars = np.clip(
                    1.9
                    * np.clip(
                        np.maximum(wstar_fpm * bse, ridge_fpm) / 380.0,
                        0.0,
                        1.4,
                    )
                    + 1.6
                    * np.clip(
                        (hglider_ft - dem_ft) / 3800.0,
                        0.0,
                        1.3,
                    )
                    + 0.8 * np.clip(bsr / 8.0, 0.0, 1.0)
                    - 0.7
                    * np.clip(
                        (blwind_kt - 16.0) / 15.0,
                        0.0,
                        1.2,
                    )
                    - 1.8 * np.clip(rain_f, 0.0, 1.0),
                    0.0,
                    5.0,
                )
                temp_f = fine("t2") + 0.0065 * (fine("elev") - dem_m)
                dewp_f = np.minimum(fine("td2"), temp_f)
                extras_f = {key: fine(key) for key in ("cloud_low", "cloud_mid", "cloud_high", "cape")}


            fields = {
                "wstar": wstar_fpm,
                "hglider": hglider_ft,
                "cubase": cubase_ft,
                "ridge_conv": ridge_fpm,
                "sfcshf": sfcshf,
                "stars": stars,
                "blwind_kt": blwind_kt,
                "bsratio": bsr,
                "confidence": confidence,
            }

            for group in ("A", "B", "C"):
                rgb = np.zeros((ny, nx, 3), dtype=np.uint8)
                for channel_spec in RASTER_CHANNELS[group]:
                    channel = int(channel_spec["channel"])
                    value = np.asarray(fields[str(channel_spec["key"])])
                    vmin = float(channel_spec["vmin"])
                    vmax = float(channel_spec["vmax"])
                    encoded = (value - vmin) / (vmax - vmin) * 255.0
                    encoded = np.where(np.isnan(encoded), 0.0, encoded)
                    rgb[:, :, channel] = np.clip(
                        np.rint(encoded), 0, 255
                    ).astype(np.uint8)
                destination = raster_path / f"{date}_{hour}_{group}.webp"
                Image.fromarray(rgb, "RGB").save(
                    destination,
                    format="WEBP",
                    lossless=True,
                    method=4,
                )

            # wind arrows stay on the fixed 15 x 15 grid whatever grid the models came on
            barb_u = to_fine(blend["u_bl"], g_lats, g_lons, grid_lats, grid_lons)
            barb_v = to_fine(blend["v_bl"], g_lats, g_lons, grid_lats, grid_lons)
            _, wind_direction = bp.speed_dir_from_uv(barb_u, barb_v)
            barb_speed_kt = np.hypot(barb_u, barb_v) * bp.MS_TO_KT
            date_vectors = barb_grid["vectors"].setdefault(date, {})
            date_vectors[hour] = {
                "spd": _json_list(np.round(barb_speed_kt, 1), 1),
                "dir": _json_list(wind_direction, None),
            }

            for site_output in site_outputs:
                row = int(site_output["row"])
                column = int(site_output["col"])
                site_lat = float(site_output["lat"])
                site_lon = float(site_output["lon"])

                coarse_row = int(np.argmin(np.abs(np.asarray(grid_lats) - site_lat)))
                coarse_column = int(np.argmin(np.abs(np.asarray(grid_lons) - site_lon)))

                levels = np.asarray(uk["levels"], dtype=np.float64)
                level_indices = {
                    int(level): index for index, level in enumerate(levels)
                }

                def uk_level_value(
                    variable: str, pressure: int
                ) -> Any:
                    level_index = level_indices.get(pressure)
                    if level_index is None:
                        return None
                    return uk[variable][ti_uk][
                        coarse_row, coarse_column, level_index
                    ]

                profile: dict[str, Any] = {
                    "t_sfc": _rounded(temp_f[row, column], 1),
                    "td_sfc": _rounded(dewp_f[row, column], 1),
                    "t_950": _rounded(uk_level_value("temperature", 950), 1),
                    "z_950": _rounded(
                        uk_level_value("geopotential_height", 950), None
                    ),
                    "t_850": _rounded(uk_level_value("temperature", 850), 1),
                    "z_850": _rounded(
                        uk_level_value("geopotential_height", 850), None
                    ),
                    "t_700": _rounded(uk_level_value("temperature", 700), 1),
                    "z_700": _rounded(
                        uk_level_value("geopotential_height", 700), None
                    ),
                }

                coarse_elevation = float(
                    uk["elevation"][coarse_row, coarse_column]
                )
                profile_levels: list[list[Any]] = []
                if np.isfinite(coarse_elevation):
                    uk_heights = np.asarray(
                        uk["geopotential_height"][
                            ti_uk, coarse_row, coarse_column, :
                        ],
                        dtype=np.float64,
                    )
                    uk_temperatures = np.asarray(
                        uk["temperature"][ti_uk, coarse_row, coarse_column, :],
                        dtype=np.float64,
                    )
                    uk_humidity = np.asarray(
                        uk["relative_humidity"][
                            ti_uk, coarse_row, coarse_column, :
                        ],
                        dtype=np.float64,
                    )
                    for level_index, height in enumerate(uk_heights):
                        if not np.isfinite(height):
                            continue
                        if height <= coarse_elevation + 10.0:
                            continue
                        profile_levels.append(
                            [
                                _rounded(levels[level_index], None),
                                _rounded(height, None),
                                _rounded(uk_temperatures[level_index], 1),
                                _rounded(uk_humidity[level_index], 1),
                            ]
                        )
                profile["levels"] = profile_levels

                _, site_direction = bp.speed_dir_from_uv(
                    u_bl_f[row, column], v_bl_f[row, column]
                )
                timeline = site_output["timeline"].setdefault(date, {})
                timeline[hour] = {
                    "wstar": _rounded(wstar_fpm[row, column], None),
                    "ridge_conv": _rounded(ridge_fpm[row, column], None),
                    "hglider": _rounded(hglider_ft[row, column], None),
                    "cubase": _rounded(cubase_ft[row, column], None),
                    "bltop": _rounded(bltop_ft[row, column], None),
                    "cu": bool(lcl_f[row, column] < zi_f[row, column]),
                    "sfcshf": _rounded(sfcshf[row, column], None),
                    "blwind_kt": _rounded(blwind_kt[row, column], 1),
                    "blwind_dir": _rounded(site_direction, None),
                    "temp": _rounded(temp_f[row, column], 1),
                    "dewpt": _rounded(dewp_f[row, column], 1),
                    "bsratio": _rounded(bsr[row, column], 1),
                    "confidence": _rounded(confidence[row, column], None),
                    "stars": _rounded(stars[row, column], 1),
                    "rain": _rounded(rain_f[row, column], 2),
                    "cloud_low": _rounded(extras_f["cloud_low"][row, column], None),
                    "cloud_mid": _rounded(extras_f["cloud_mid"][row, column], None),
                    "cloud_high": _rounded(extras_f["cloud_high"][row, column], None),
                    "cape": _rounded(extras_f["cape"][row, column], None),
                    "profile": profile,
                }

            total_written += 1
            if date not in written_dates:
                written_dates.append(date)
                written_hours[date] = []
            written_hours[date].append(hour)

    if total_written == 0:
        raise RuntimeError(
            "No forecast hours were written; forecast metadata was not updated"
        )

    if now_utc is None:
        current = datetime.datetime.now(datetime.timezone.utc)
    else:
        current = now_utc
        if current.tzinfo is None:
            current = current.replace(tzinfo=datetime.timezone.utc)
        else:
            current = current.astimezone(datetime.timezone.utc)
    generated_utc = current.strftime("%Y-%m-%dT%H:%M:%SZ")

    metadata: dict[str, Any] = {
        "generated_utc": generated_utc,
        "engine": "local-profile-v2",
        "native_hours": native_hours,
        "models": ["ukmo_seamless", "icon_seamless"],
        "domain": domain,
        "dates": written_dates,
        "hours": hours,
        "barb_grid": barb_grid,
        "sites": site_outputs,
        "raster_channels": RASTER_CHANNELS,
    }

    metadata_path = output_path / "forecast_meta.json"
    _write_json_atomic(metadata_path, metadata)

    archive_path = output_path / "archive"
    archive_path.mkdir(parents=True, exist_ok=True)
    archive_name = generated_utc.replace(":", "") + ".json"
    _write_json_atomic(
        archive_path / archive_name,
        {
            "generated_utc": generated_utc,
            "engine": "local-profile-v2",
            "models": ["ukmo_seamless", "icon_seamless"],
            "sites": site_outputs,
        },
    )

    raster_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{4}_[A-D]\.webp$")
    for path in raster_path.iterdir():
        if not path.is_file():
            continue
        match = raster_pattern.match(path.name)
        if match is None:
            continue
        if path.name[:10] not in written_dates:
            path.unlink()

    return metadata


def main() -> None:
    """Build a forecast and print the first site's five primary time series.

    One line is printed per date, with each value shown as a list in forecast
    hour order. This is the simplest interpretation of printing all values for
    the first site and each date on one line.
    """
    parser = argparse.ArgumentParser(description="Build the local soaring forecast")
    parser.add_argument("--out", default="public/soaring_data")
    parser.add_argument("--cache", default="model/cache/nwp")
    parser.add_argument("--pace", type=float, default=31.0)
    parser.add_argument("--no-native", action="store_true", help="skip the Met Office 2 km archive")
    arguments = parser.parse_args()

    native_fetch = None
    if not arguments.no_native:
        from soaring_engine import ukv_native
        native_fetch = ukv_native.fetch_ukv
    metadata = build_forecast(
        arguments.out,
        arguments.cache,
        pace_s=arguments.pace,
        native_fetch=native_fetch,
    )
    print(f"Met Office 2 km archive used for {metadata.get('native_hours', 0)} of the hours")
    if not metadata["sites"]:
        return

    site = metadata["sites"][0]
    fields = ("wstar", "hglider", "cubase", "bltop", "sfcshf")
    for date in metadata["dates"]:
        timeline = site.get("timeline", {}).get(date, {})
        available_hours = [
            hour for hour in metadata["hours"] if hour in timeline
        ]
        parts = [f"{date} {site.get('name', site.get('code', ''))}"]
        for field in fields:
            values = [timeline[hour].get(field) for hour in available_hours]
            parts.append(f"{field}={json.dumps(values, allow_nan=False)}")
        print(" ".join(parts))


if __name__ == "__main__":
    main()
