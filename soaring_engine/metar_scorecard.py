from __future__ import annotations

import datetime
import json
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


METAR_STATIONS: list[dict[str, Any]] = [
    {
        "icao": "EGSC",
        "name": "Cambridge Airport",
        "lat": 52.2050,
        "lon": 0.1750,
        "elev_m": 15.0,
    },
    {
        "icao": "EGUN",
        "name": "RAF Mildenhall",
        "lat": 52.3619,
        "lon": 0.4864,
        "elev_m": 10.0,
    },
    {
        "icao": "EGUL",
        "name": "RAF Lakenheath",
        "lat": 52.4093,
        "lon": 0.5610,
        "elev_m": 10.0,
    },
    {
        "icao": "EGSS",
        "name": "London Stansted",
        "lat": 51.8850,
        "lon": 0.2350,
        "elev_m": 106.0,
    },
    {
        "icao": "EGGW",
        "name": "London Luton",
        "lat": 51.8747,
        "lon": -0.3683,
        "elev_m": 159.0,
    },
]


@dataclass
class MetarObs:
    icao: str
    date: str
    hour: str
    obs_utc: str
    offset_min: float
    temp_c: float | None
    dewp_c: float | None
    wind10_kt: float | None
    wind10_dir_deg: float | None
    cloudbase_agl_ft: float | None
    cloudbase_msl_ft: float | None
    raw_ob: str


def circular_angle_diff_deg(pred_deg: float, obs_deg: float) -> float:
    """Return the signed shortest difference between two angles in degrees."""
    return (pred_deg - obs_deg + 180.0) % 360.0 - 180.0


def _parse_metar_timestamp(item: dict) -> datetime.datetime | None:
    obs_time = item.get("obsTime")
    if obs_time is not None:
        try:
            return datetime.datetime.fromtimestamp(
                float(obs_time), tz=datetime.timezone.utc
            )
        except (TypeError, ValueError, OverflowError, OSError):
            pass

    report_time = item.get("reportTime")
    if report_time is None:
        return None

    text = str(report_time).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.astimezone(datetime.timezone.utc)


def _parse_wind_direction(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) % 360.0
    if isinstance(value, str):
        text = value.strip().upper()
        if text == "VRB" or not re.fullmatch(r"\d+(?:\.\d+)?", text):
            return None
        return float(text) % 360.0
    return None


def _extract_cloudbase_agl_ft(item: dict) -> float | None:
    layers = item.get("clouds") or []
    valid_bases: list[float] = []

    if isinstance(layers, list):
        for layer in layers:
            if not isinstance(layer, dict):
                continue
            cover = str(layer.get("cover", "")).upper()
            if cover not in {"FEW", "SCT", "BKN", "OVC"}:
                continue
            base = layer.get("base")
            if base is None:
                continue
            try:
                base_ft = float(base)
            except (TypeError, ValueError):
                continue
            if 100.0 <= base_ft <= 8000.0:
                valid_bases.append(base_ft)

    if not valid_bases and item.get("rawOb") is not None:
        for match in re.finditer(
            r"\b(?:FEW|SCT|BKN|OVC)(\d{3})\b", str(item.get("rawOb"))
        ):
            base_ft = int(match.group(1)) * 100.0
            if 100.0 <= base_ft <= 8000.0:
                valid_bases.append(base_ft)

    return min(valid_bases) if valid_bases else None


def parse_metar_json(
    items: list[dict],
    target_hours: tuple[int, ...] = tuple(range(8, 18)),
    max_offset_min: float = 35.0,
) -> dict[tuple[str, str, str], MetarObs]:
    """Parse AviationWeather METAR JSON and retain the nearest hourly reports."""
    station_lookup = {str(station["icao"]): station for station in METAR_STATIONS}
    observations: dict[tuple[str, str, str], MetarObs] = {}

    for item in items:
        if not isinstance(item, dict):
            continue

        icao = str(item.get("icaoId") or "").strip().upper()
        if icao not in station_lookup:
            continue

        dt = _parse_metar_timestamp(item)
        if dt is None:
            continue

        candidate_dt = dt.replace(minute=0, second=0, microsecond=0)
        if dt.minute >= 30:
            candidate_dt += datetime.timedelta(hours=1)

        offset_min = abs((dt - candidate_dt).total_seconds()) / 60.0
        if offset_min > max_offset_min or candidate_dt.hour not in target_hours:
            continue

        date_str = candidate_dt.strftime("%Y-%m-%d")
        hour_str = f"{candidate_dt.hour:02d}00"

        def optional_float(name: str) -> float | None:
            value = item.get(name)
            if value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        temp_c = optional_float("temp")
        dewp_c = optional_float("dewp")
        wind10_kt = optional_float("wspd")
        wind10_dir_deg = _parse_wind_direction(item.get("wdir"))
        if wind10_kt == 0:
            wind10_dir_deg = None

        cloudbase_agl_ft = _extract_cloudbase_agl_ft(item)
        default_elev_m = float(station_lookup[icao]["elev_m"])
        elev_m = optional_float("elev")
        if elev_m is None:
            elev_m = default_elev_m
        cloudbase_msl_ft = (
            round(cloudbase_agl_ft + elev_m * 3.28084, 1)
            if cloudbase_agl_ft is not None
            else None
        )

        obs = MetarObs(
            icao=icao,
            date=date_str,
            hour=hour_str,
            obs_utc=dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            offset_min=float(offset_min),
            temp_c=temp_c,
            dewp_c=dewp_c,
            wind10_kt=wind10_kt,
            wind10_dir_deg=wind10_dir_deg,
            cloudbase_agl_ft=cloudbase_agl_ft,
            cloudbase_msl_ft=cloudbase_msl_ft,
            raw_ob=str(item.get("rawOb") or ""),
        )

        key = (icao, date_str, hour_str)
        previous = observations.get(key)
        if previous is None or obs.offset_min < previous.offset_min:
            observations[key] = obs

    return observations


def lonlat_to_rasp_uk2_ij(
    lat_deg: float, lon_deg: float
) -> tuple[float, float]:
    """Convert longitude/latitude to a full-grid UK2 Lambert Conformal index."""
    r_e = 6370000.0
    phi1 = math.radians(60.0)
    phi0 = math.radians(54.3988)
    lam0 = math.radians(17.0)
    n_lcc = math.sin(phi1)
    f_lcc = (
        math.cos(phi1) * (math.tan(math.pi / 4.0 + phi1 / 2.0) ** n_lcc)
    ) / n_lcc
    rho0 = r_e * f_lcc / (
        math.tan(math.pi / 4.0 + phi0 / 2.0) ** n_lcc
    )

    def lcc_xy(lon_d: float, lat_d: float) -> tuple[float, float]:
        rho = r_e * f_lcc / (
            math.tan(math.pi / 4.0 + math.radians(lat_d) / 2.0) ** n_lcc
        )
        theta = n_lcc * (math.radians(lon_d) - lam0)
        x = rho * math.sin(theta)
        y = rho0 - rho * math.cos(theta)
        return x, y

    x, y = lcc_xy(lon_deg, lat_deg)
    rcx, rcy = lcc_xy(-3.3901, 54.3988)
    col_ix = (x - rcx) / 2000.0 + 305.0 / 2.0
    row_iy = (y - rcy) / 2000.0 + 485.0 / 2.0
    return row_iy, col_ix


def parse_rasp_grid_text(text: str) -> tuple[str | None, np.ndarray]:
    """Parse a RASP grid-text response into its date and scaled values."""
    lines = text.splitlines()
    iso_date: str | None = None
    mult = 1.0
    data_start: int | None = None

    for line_idx, line in enumerate(lines[:10]):
        tokens = line.split()
        if line.startswith("Day=") and len(tokens) >= 4:
            try:
                iso_date = (
                    f"{int(tokens[1]):04d}-"
                    f"{int(tokens[2]):02d}-"
                    f"{int(tokens[3]):02d}"
                )
            except (TypeError, ValueError):
                iso_date = None
        if "Mult=" in tokens:
            try:
                mult = float(tokens[tokens.index("Mult=") + 1])
            except (IndexError, TypeError, ValueError):
                mult = 1.0
            data_start = line_idx + 1

    if data_start is None:
        return iso_date, np.empty((0, 0), dtype=np.float64)

    rows: list[list[float]] = []
    expected_columns: int | None = None
    for line in lines[data_start:]:
        if not line.strip():
            continue
        try:
            values = [float(token) for token in line.split()]
        except ValueError:
            continue
        if expected_columns is None:
            expected_columns = len(values)
        if len(values) != expected_columns:
            continue
        rows.append(values)

    if not rows:
        return iso_date, np.empty((0, 0), dtype=np.float64)

    arr = np.asarray(rows, dtype=np.float64)
    arr[np.abs(arr) >= 90000.0] = np.nan
    arr = arr / mult
    return iso_date, arr


def sample_bilinear(
    grid: np.ndarray, row_f: float, col_f: float
) -> float | None:
    """Sample a two-dimensional grid bilinearly, with a non-NaN fallback."""
    if grid.ndim != 2:
        return None
    n_rows, n_cols = grid.shape
    if (
        row_f < 0
        or col_f < 0
        or row_f > n_rows - 1
        or col_f > n_cols - 1
        or n_rows == 0
        or n_cols == 0
    ):
        return None

    if n_rows == 1 and n_cols == 1:
        value = float(grid[0, 0])
        return None if np.isnan(value) else value

    r0 = min(int(math.floor(row_f)), n_rows - 2)
    c0 = min(int(math.floor(col_f)), n_cols - 2)
    fr = row_f - r0
    fc = col_f - c0

    v00 = float(grid[r0, c0])
    v01 = float(grid[r0, c0 + 1])
    v10 = float(grid[r0 + 1, c0])
    v11 = float(grid[r0 + 1, c0 + 1])
    corners = (v00, v01, v10, v11)

    if all(math.isnan(value) for value in corners):
        return None
    if not any(math.isnan(value) for value in corners):
        return float(
            (1.0 - fr) * (1.0 - fc) * v00
            + (1.0 - fr) * fc * v01
            + fr * (1.0 - fc) * v10
            + fr * fc * v11
        )

    candidates = [
        (abs(fr - 0.0) + abs(fc - 0.0), v00),
        (abs(fr - 0.0) + abs(fc - 1.0), v01),
        (abs(fr - 1.0) + abs(fc - 0.0), v10),
        (abs(fr - 1.0) + abs(fc - 1.0), v11),
    ]
    valid = [(distance, value) for distance, value in candidates if not math.isnan(value)]
    return float(min(valid, key=lambda pair: pair[0])[1])


def sample_bilinear_circular_deg(
    grid: np.ndarray, row_f: float, col_f: float
) -> float | None:
    """Sample a directional grid through circular sine/cosine interpolation."""
    radians = np.deg2rad(np.asarray(grid, dtype=np.float64))
    sin_value = sample_bilinear(np.sin(radians), row_f, col_f)
    cos_value = sample_bilinear(np.cos(radians), row_f, col_f)
    if sin_value is None or cos_value is None:
        return None
    return (math.degrees(math.atan2(sin_value, cos_value)) + 360.0) % 360.0


def _site_number(site: dict, names: tuple[str, ...], default: float | None = None) -> float | None:
    for name in names:
        value = site.get(name)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default
    return default


def _nested_value(
    value: Any, date_str: str, hour: str, aliases: tuple[str, ...]
) -> Any:
    if not isinstance(value, dict):
        return None

    for alias in aliases:
        if alias in value:
            return value[alias]

    date_node = value.get(date_str)
    if isinstance(date_node, dict):
        for hour_key in (hour, hour[:2], hour.lstrip("0") or "0"):
            if hour_key in date_node:
                return date_node[hour_key]
            for alias in aliases:
                if hour_key in date_node and isinstance(date_node[hour_key], dict):
                    if alias in date_node[hour_key]:
                        return date_node[hour_key][alias]

    for hour_key in (hour, hour[:2], hour.lstrip("0") or "0"):
        hour_node = value.get(hour_key)
        if isinstance(hour_node, dict):
            for alias in aliases:
                if alias in hour_node:
                    return hour_node[alias]

    for date_key in ("date", "valid_date", "forecast_date"):
        date_node = value.get(date_key)
        if date_node == date_str:
            for hour_key in (hour, hour[:2], hour.lstrip("0") or "0"):
                if hour_key in value:
                    return value[hour_key]
            for alias in aliases:
                if alias in value:
                    return value[alias]
    return None


def _entry_matches(entry: Any, date_str: str, hour: str) -> bool:
    if not isinstance(entry, dict):
        return False
    entry_date = None
    for key in ("date", "valid_date", "forecast_date", "day"):
        if entry.get(key) is not None:
            entry_date = str(entry[key])
            break
    entry_hour = None
    for key in ("hour", "valid_hour", "forecast_hour", "hh"):
        if entry.get(key) is not None:
            entry_hour = str(entry[key])
            break

    if entry_date is not None and entry_date != date_str:
        return False
    if entry_hour is not None:
        normalized = entry_hour.zfill(2) if entry_hour.isdigit() else entry_hour
        if normalized not in {hour, hour[:2], hour.lstrip("0") or "0"}:
            return False
    return entry_date is not None or entry_hour is not None


def _find_site_entry(
    site: dict, date_str: str, hour: str
) -> dict[str, Any] | None:
    for container_name in (
        "timeline",
        "predictions",
        "forecast",
        "forecasts",
        "hours",
        "data",
        "values",
    ):
        container = site.get(container_name)
        if isinstance(container, list):
            for entry in container:
                if _entry_matches(entry, date_str, hour):
                    return entry
        elif isinstance(container, dict):
            date_bucket = container.get(date_str)
            if isinstance(date_bucket, dict):
                for h_key in (hour, hour[:2], hour.lstrip("0") or "0"):
                    h_entry = date_bucket.get(h_key)
                    if isinstance(h_entry, dict):
                        return h_entry
            for key in (date_str, hour, hour[:2], hour.lstrip("0") or "0"):
                candidate = container.get(key)
                if isinstance(candidate, dict):
                    if _entry_matches(candidate, date_str, hour):
                        return candidate
                    nested = _nested_value(
                        candidate,
                        date_str,
                        hour,
                        (
                            "temp",
                            "dewpt",
                            "blwind_kt",
                            "blwind_dir",
                            "wind10_kt",
                            "wind10_dir",
                            "cubase",
                        ),
                    )
                    if isinstance(nested, dict):
                        return nested
            for candidate in container.values():
                if _entry_matches(candidate, date_str, hour):
                    return candidate

    if any(key in site for key in ("temp", "dewpt", "blwind_kt", "cubase")):
        return site
    return None


def _value_from_entry_or_site(
    entry: dict | None, site: dict, date_str: str, hour: str, names: tuple[str, ...]
) -> Any:
    if entry is not None:
        for name in names:
            if name in entry:
                return entry[name]
    for name in names:
        if name not in site:
            continue
        value = site[name]
        if isinstance(value, dict):
            nested = _nested_value(value, date_str, hour, names)
            if nested is not None:
                return nested
        elif not isinstance(value, list):
            return value
    return None


def extract_gpu_station_forecasts(meta: dict) -> list[dict]:
    """Extract and normalize station forecasts from a GPU forecast metadata file."""
    sites = [site for site in meta.get("sites", []) if isinstance(site, dict)]
    sites_by_code = {str(site.get("code")): site for site in sites}
    dates = meta.get("dates", [])
    lead_dates: list[tuple[str, str]] = []
    if len(dates) >= 1:
        lead_dates.append(("D+0", str(dates[0])))
    if len(dates) >= 2:
        lead_dates.append(("D+1", str(dates[1])))

    issued_utc = str(meta.get("generated_utc") or "")
    hours = meta.get("hours", [])
    records: list[dict] = []

    def site_values(
        site: dict, date_str: str, hour: str
    ) -> dict[str, Any] | None:
        entry = _find_site_entry(site, date_str, hour)
        temp = _value_from_entry_or_site(entry, site, date_str, hour, ("temp",))
        dewpt = _value_from_entry_or_site(entry, site, date_str, hour, ("dewpt",))
        blwind_kt = _value_from_entry_or_site(
            entry, site, date_str, hour, ("blwind_kt",)
        )
        blwind_dir = _value_from_entry_or_site(
            entry, site, date_str, hour, ("blwind_dir",)
        )
        wind10_kt = _value_from_entry_or_site(
            entry, site, date_str, hour, ("wind10_kt",)
        )
        wind10_dir = _value_from_entry_or_site(
            entry, site, date_str, hour, ("wind10_dir",)
        )
        cubase = _value_from_entry_or_site(entry, site, date_str, hour, ("cubase",))
        if temp is None or dewpt is None or cubase is None:
            return None
        if blwind_kt is None and wind10_kt is None:
            return None
        if blwind_dir is None and wind10_dir is None:
            return None
        return {
            "temp": temp,
            "dewpt": dewpt,
            "blwind_kt": blwind_kt,
            "blwind_dir": blwind_dir,
            "wind10_kt": wind10_kt,
            "wind10_dir": wind10_dir,
            "cubase": cubase,
        }

    for lead_tag, date_str in lead_dates:
        for hour_value in hours:
            if isinstance(hour_value, dict):
                hour_str = str(
                    hour_value.get("hour")
                    or hour_value.get("valid_hour")
                    or hour_value.get("hh")
                    or ""
                )
            else:
                hour_str = str(hour_value)
            if not hour_str:
                continue

            for station in METAR_STATIONS:
                exact_site = sites_by_code.get(str(station["icao"]))
                selected_values: dict[str, Any] | None = None

                if exact_site is not None:
                    selected_values = site_values(exact_site, date_str, hour_str)
                else:
                    usable_sites: list[tuple[float, dict[str, Any], float]] = []
                    for site in sites:
                        lat = _site_number(site, ("lat", "latitude"))
                        lon = _site_number(site, ("lon", "longitude"))
                        if lat is None or lon is None:
                            continue
                        values = site_values(site, date_str, hour_str)
                        if values is None:
                            continue
                        distance_km = 6371.0 * 2.0 * math.asin(
                            min(
                                1.0,
                                math.sqrt(
                                    math.sin(
                                        math.radians(float(lat) - station["lat"]) / 2.0
                                    )
                                    ** 2
                                    + math.cos(math.radians(station["lat"]))
                                    * math.cos(math.radians(float(lat)))
                                    * math.sin(
                                        math.radians(float(lon) - station["lon"]) / 2.0
                                    )
                                    ** 2
                                ),
                            )
                        )
                        elev_m = _site_number(
                            site, ("elev_m", "elevation_m", "elevation", "z"), 0.0
                        ) or 0.0
                        usable_sites.append((distance_km, values, elev_m))

                    usable_sites.sort(key=lambda item: item[0])
                    if usable_sites:
                        nearest = usable_sites[:3]
                        weighted: dict[str, Any] = {}
                        for field in (
                            "temp",
                            "dewpt",
                            "blwind_kt",
                            "blwind_dir",
                            "wind10_kt",
                            "wind10_dir",
                            "cubase",
                        ):
                            total_weight = 0.0
                            total_value = 0.0
                            sin_sum = 0.0
                            cos_sum = 0.0
                            is_dir = field in {"blwind_dir", "wind10_dir"}
                            for distance_km, values, elev_m in nearest:
                                weight = 1.0 / max(distance_km, 0.5) ** 2
                                value = values[field]
                                if value is None:
                                    continue
                                numeric = float(value)
                                if field == "temp":
                                    numeric += -0.0065 * (
                                        float(station["elev_m"]) - elev_m
                                    )
                                total_weight += weight
                                if is_dir:
                                    rad = math.radians(numeric)
                                    sin_sum += weight * math.sin(rad)
                                    cos_sum += weight * math.cos(rad)
                                else:
                                    total_value += weight * numeric
                            if not total_weight:
                                weighted[field] = None
                            elif is_dir:
                                weighted[field] = (
                                    math.degrees(math.atan2(sin_sum, cos_sum)) + 360.0
                                ) % 360.0
                            else:
                                weighted[field] = total_value / total_weight
                        selected_values = weighted

                if selected_values is None:
                    continue

                temp_c = float(selected_values["temp"])
                dewp_c = float(selected_values["dewpt"])
                if selected_values.get("wind10_kt") is not None:
                    wind10_kt = float(selected_values["wind10_kt"])
                else:
                    wind10_kt = 0.78 * float(selected_values["blwind_kt"])
                if selected_values.get("wind10_dir") is not None:
                    wind10_dir_deg = float(selected_values["wind10_dir"])
                else:
                    wind10_dir_deg = float(selected_values["blwind_dir"])
                cloudbase_msl_ft = float(selected_values["cubase"])

                valid_utc = f"{date_str}T{hour_str[:2]}:00:00Z"
                is_post_issue = (
                    bool(valid_utc >= issued_utc) if issued_utc else True
                )
                records.append(
                    {
                        "source": "gpu_150m",
                        "lead_tag": lead_tag,
                        "issued_utc": issued_utc,
                        "is_post_issue": is_post_issue,
                        "date": date_str,
                        "hour": hour_str,
                        "icao": station["icao"],
                        "temp_c": round(temp_c, 2),
                        "dewp_c": round(dewp_c, 2),
                        "wind10_kt": round(wind10_kt, 2),
                        "wind10_dir_deg": round(wind10_dir_deg % 360.0, 1),
                        "cloudbase_msl_ft": round(cloudbase_msl_ft, 1),
                    }
                )

    return records


def _fetch_text(url: str, timeout_s: float) -> str | None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "soaring-metar-scorecard/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def fetch_rasp_station_forecasts(
    days: tuple[tuple[str, str], ...] = (("", "D+0"), ("+1", "D+1")),
    hours: tuple[str, ...] = (
        "0900",
        "1000",
        "1100",
        "1200",
        "1300",
        "1400",
        "1500",
        "1600",
    ),
    delay_s: float = 0.05,
    timeout_s: float = 10.0,
) -> list[dict]:
    """Fetch RASP UK2 fields sequentially and sample them at METAR stations."""
    issued_utc = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    parameters = (
        "sfctemp",
        "sfcdewpt",
        "sfcwindspd",
        "sfcwinddir",
        "zsfclcl",
    )
    records: list[dict] = []
    request_number = 0

    for d_code, lead_tag in days:
        for hour in hours:
            grids: dict[str, tuple[str | None, np.ndarray]] = {}
            for parameter in parameters:
                url = (
                    f"https://cdn19.mrsap.org/UK2{d_code}/FCST/"
                    f"{parameter}.curr.{hour}lst.d2.data"
                )
                text = _fetch_text(url, timeout_s)
                request_number += 1
                if text is not None:
                    grids[parameter] = parse_rasp_grid_text(text)
                if request_number < len(days) * len(hours) * len(parameters):
                    time.sleep(delay_s)

            iso_date: str | None = None
            for parameter_date, grid in grids.values():
                if parameter_date is not None:
                    iso_date = parameter_date
                    break
            if iso_date is None:
                now = datetime.datetime.now(datetime.timezone.utc)
                day_offset = 1 if lead_tag == "D+1" else 0
                iso_date = (now + datetime.timedelta(days=day_offset)).strftime(
                    "%Y-%m-%d"
                )

            for station in METAR_STATIONS:
                row_f, col_f = lonlat_to_rasp_uk2_ij(
                    float(station["lat"]), float(station["lon"])
                )
                sampled: dict[str, float | None] = {}
                for parameter in parameters:
                    grid_result = grids.get(parameter)
                    if grid_result is None:
                        sampled[parameter] = None
                    elif parameter == "sfcwinddir":
                        sampled[parameter] = sample_bilinear_circular_deg(
                            grid_result[1], row_f, col_f
                        )
                    else:
                        sampled[parameter] = sample_bilinear(
                            grid_result[1], row_f, col_f
                        )

                if all(sampled[parameter] is None for parameter in parameters):
                    continue

                valid_utc = f"{iso_date}T{hour[:2]}:00:00Z"
                records.append(
                    {
                        "source": "rasp_uk2",
                        "lead_tag": lead_tag,
                        "issued_utc": issued_utc,
                        "is_post_issue": bool(valid_utc >= issued_utc),
                        "date": iso_date,
                        "hour": hour,
                        "icao": station["icao"],
                        "temp_c": (
                            round(float(sampled["sfctemp"]), 2)
                            if sampled["sfctemp"] is not None
                            else None
                        ),
                        "dewp_c": (
                            round(float(sampled["sfcdewpt"]), 2)
                            if sampled["sfcdewpt"] is not None
                            else None
                        ),
                        "wind10_kt": (
                            round(float(sampled["sfcwindspd"]), 2)
                            if sampled["sfcwindspd"] is not None
                            else None
                        ),
                        "wind10_dir_deg": (
                            round(float(sampled["sfcwinddir"]) % 360.0, 1)
                            if sampled["sfcwinddir"] is not None
                            else None
                        ),
                        "cloudbase_msl_ft": (
                            round(float(sampled["zsfclcl"]), 1)
                            if sampled["zsfclcl"] is not None
                            else None
                        ),
                    }
                )

    return records


def _metric_or_none(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def _score_subset(pairs: list[tuple[dict, dict]]) -> dict:
    """Compute verification metrics for forecast/observation pairs."""
    temp_errors: list[float] = []
    dewp_errors: list[float] = []
    wind_speed_errors: list[float] = []
    wind_direction_errors: list[float] = []
    cloudbase_errors: list[float] = []

    for forecast, observation in pairs:
        if forecast.get("temp_c") is not None and observation.get("temp_c") is not None:
            temp_errors.append(float(forecast["temp_c"]) - float(observation["temp_c"]))
        if forecast.get("dewp_c") is not None and observation.get("dewp_c") is not None:
            dewp_errors.append(float(forecast["dewp_c"]) - float(observation["dewp_c"]))
        if (
            forecast.get("wind10_kt") is not None
            and observation.get("wind10_kt") is not None
        ):
            wind_speed_errors.append(
                float(forecast["wind10_kt"]) - float(observation["wind10_kt"])
            )
        if (
            forecast.get("wind10_dir_deg") is not None
            and observation.get("wind10_dir_deg") is not None
            and float(observation.get("wind10_kt") or 0.0) >= 3.0
        ):
            wind_direction_errors.append(
                circular_angle_diff_deg(
                    float(forecast["wind10_dir_deg"]),
                    float(observation["wind10_dir_deg"]),
                )
            )
        if (
            forecast.get("cloudbase_msl_ft") is not None
            and observation.get("cloudbase_msl_ft") is not None
        ):
            cloudbase_errors.append(
                float(forecast["cloudbase_msl_ft"])
                - float(observation["cloudbase_msl_ft"])
            )

    def mae(errors: list[float]) -> float | None:
        return sum(abs(error) for error in errors) / len(errors) if errors else None

    def bias(errors: list[float]) -> float | None:
        return sum(errors) / len(errors) if errors else None

    return {
        "n_matched_hours": len(pairs),
        "n_post_issue": sum(
            1 for forecast, _ in pairs if forecast.get("is_post_issue", True)
        ),
        "temp_mae_c": _metric_or_none(mae(temp_errors), 2),
        "temp_bias_c": _metric_or_none(bias(temp_errors), 2),
        "n_temp": len(temp_errors),
        "dewp_mae_c": _metric_or_none(mae(dewp_errors), 2),
        "dewp_bias_c": _metric_or_none(bias(dewp_errors), 2),
        "n_dewp": len(dewp_errors),
        "wind10_spd_mae_kt": _metric_or_none(mae(wind_speed_errors), 2),
        "wind10_spd_bias_kt": _metric_or_none(bias(wind_speed_errors), 2),
        "n_wind10_spd": len(wind_speed_errors),
        "wind10_dir_mae_deg": _metric_or_none(mae(wind_direction_errors), 1),
        "n_wind10_dir": len(wind_direction_errors),
        "cloudbase_mae_ft": _metric_or_none(mae(cloudbase_errors), 1),
        "cloudbase_bias_ft": _metric_or_none(bias(cloudbase_errors), 1),
        "n_cloudbase": len(cloudbase_errors),
    }


def _obs_to_dict(obs: MetarObs) -> dict:
    return {
        "icao": obs.icao,
        "date": obs.date,
        "hour": obs.hour,
        "obs_utc": obs.obs_utc,
        "offset_min": obs.offset_min,
        "temp_c": obs.temp_c,
        "dewp_c": obs.dewp_c,
        "wind10_kt": obs.wind10_kt,
        "wind10_dir_deg": obs.wind10_dir_deg,
        "cloudbase_agl_ft": obs.cloudbase_agl_ft,
        "cloudbase_msl_ft": obs.cloudbase_msl_ft,
        "raw_ob": obs.raw_ob,
    }


def update_and_score_scorecard(
    scorecard_path: str | os.PathLike,
    gpu_records: list[dict],
    rasp_records: list[dict],
    metar_obs: dict[tuple[str, str, str], MetarObs],
) -> dict:
    """Archive forecasts and observations, score them, and write the scorecard."""
    path = Path(scorecard_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
    else:
        state = {"forecasts": {}, "observations": {}}

    state.setdefault("forecasts", {})
    state.setdefault("observations", {})

    def upsert_forecast(record: dict) -> None:
        key = (
            f"{record['source']}|{record['lead_tag']}|"
            f"{record['date']}|{record['hour']}|{record['icao']}"
        )
        existing = state["forecasts"].get(key)
        if existing is None:
            state["forecasts"][key] = record
            return

        if record.get("lead_tag") == "D+1":
            existing_issued = str(existing.get("issued_utc") or "")
            new_issued = str(record.get("issued_utc") or "")
            if not new_issued or (existing_issued and existing_issued <= new_issued):
                return
            state["forecasts"][key] = record
            return

        if (
            existing.get("is_post_issue", True) is True
            and record.get("is_post_issue", True) is False
        ):
            return
        state["forecasts"][key] = record

    for record in gpu_records:
        upsert_forecast(record)
    for record in rasp_records:
        upsert_forecast(record)

    for key, obs in metar_obs.items():
        obs_key = f"{obs.date}|{obs.hour}|{obs.icao}"
        existing = state["observations"].get(obs_key)
        if existing is None or float(obs.offset_min) < float(existing.get("offset_min", math.inf)):
            state["observations"][obs_key] = _obs_to_dict(obs)

    forecasts = list(state["forecasts"].values())
    observations = list(state["observations"].values())

    def obs_for(forecast: dict) -> dict | None:
        key = f"{forecast.get('date')}|{forecast.get('hour')}|{forecast.get('icao')}"
        return state["observations"].get(key)

    by_source_and_lead: dict[str, dict] = {}
    for source in ("gpu_150m", "rasp_uk2"):
        source_pairs = [
            (forecast, obs_for(forecast))
            for forecast in forecasts
            if forecast.get("source") == source and obs_for(forecast) is not None
        ]
        by_source_and_lead[source] = {
            "ALL": _score_subset(source_pairs),
            "D+0": _score_subset(
                [pair for pair in source_pairs if pair[0].get("lead_tag") == "D+0"]
            ),
            "D+1": _score_subset(
                [pair for pair in source_pairs if pair[0].get("lead_tag") == "D+1"]
            ),
        }

    forecast_maps: dict[str, dict[tuple[str, str, str], dict]] = {
        "gpu_150m": {},
        "rasp_uk2": {},
    }
    for forecast in forecasts:
        source = str(forecast.get("source"))
        if source in forecast_maps:
            match_key = (
                str(forecast.get("lead_tag")),
                str(forecast.get("date")),
                str(forecast.get("hour")),
                str(forecast.get("icao")),
            )
            forecast_maps[source][match_key] = forecast

    common_keys = set(forecast_maps["gpu_150m"]) & set(forecast_maps["rasp_uk2"])
    head_to_head: dict[str, dict] = {}
    for lead_tag in ("ALL", "D+0", "D+1"):
        keys = (
            common_keys
            if lead_tag == "ALL"
            else {key for key in common_keys if key[0] == lead_tag}
        )
        head_to_head[lead_tag] = {}
        for source in ("gpu_150m", "rasp_uk2"):
            pairs: list[tuple[dict, dict]] = []
            for key in keys:
                forecast = forecast_maps[source][key]
                observation = obs_for(forecast)
                if observation is not None:
                    pairs.append((forecast, observation))
            head_to_head[lead_tag][source] = _score_subset(pairs)

    by_station: dict[str, dict] = {}
    for station in METAR_STATIONS:
        icao = str(station["icao"])
        by_station[icao] = {}
        for source in ("gpu_150m", "rasp_uk2"):
            pairs = [
                (forecast, obs_for(forecast))
                for forecast in forecasts
                if forecast.get("source") == source
                and forecast.get("icao") == icao
                and obs_for(forecast) is not None
            ]
            by_station[icao][source] = _score_subset(pairs)

    recent_rows: list[dict] = []
    seen_recent_keys: set[tuple[str, str, str, str]] = set()
    for forecast in forecasts:
        observation = obs_for(forecast)
        if observation is None:
            continue
        match_key = (
            str(forecast.get("lead_tag")),
            str(forecast.get("date")),
            str(forecast.get("hour")),
            str(forecast.get("icao")),
        )
        if match_key in seen_recent_keys:
            continue
        seen_recent_keys.add(match_key)
        gpu_forecast = forecast_maps["gpu_150m"].get(match_key)
        rasp_forecast = forecast_maps["rasp_uk2"].get(match_key)
        recent_rows.append(
            {
                "date": forecast.get("date"),
                "hour": forecast.get("hour"),
                "icao": forecast.get("icao"),
                "lead_tag": forecast.get("lead_tag"),
                "obs": observation,
                "gpu_150m": gpu_forecast,
                "rasp_uk2": rasp_forecast,
            }
        )
    recent_rows.sort(
        key=lambda row: (
            str(row.get("date") or ""),
            str(row.get("hour") or ""),
            str(row.get("icao") or ""),
            str(row.get("lead_tag") or ""),
        ),
        reverse=True,
    )

    output = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "stations": METAR_STATIONS,
        "total_archived_forecasts": len(state["forecasts"]),
        "total_archived_observations": len(state["observations"]),
        "by_source_and_lead": by_source_and_lead,
        "head_to_head": head_to_head,
        "by_station": by_station,
        "recent_pairs": recent_rows[:40],
        "forecasts": state["forecasts"],
        "observations": state["observations"],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    os.replace(temporary_path, path)
    return output


def run_daily_metar_verification(
    meta_path: str | os.PathLike,
    scorecard_path: str | os.PathLike,
    metar_hours_back: int = 48,
    fetch_rasp: bool = True,
) -> dict:
    """Run the daily GPU/RASP METAR verification and update the scorecard."""
    with Path(meta_path).open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    gpu_records = extract_gpu_station_forecasts(meta)

    metar_url = (
        "https://aviationweather.gov/api/data/metar?"
        "ids=EGSC,EGUN,EGUL,EGSS,EGGW&format=json&"
        f"hours={int(metar_hours_back)}"
    )
    metar_text = _fetch_text(metar_url, timeout_s=20.0)
    if metar_text is None:
        raise RuntimeError("Unable to fetch METAR observations from aviationweather.gov")
    metar_items = json.loads(metar_text)
    metar_obs = parse_metar_json(metar_items)

    rasp_records = fetch_rasp_station_forecasts() if fetch_rasp else []
    return update_and_score_scorecard(
        scorecard_path, gpu_records, rasp_records, metar_obs
    )
