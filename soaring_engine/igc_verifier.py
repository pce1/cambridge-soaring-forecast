"""Parse IGC flight logs, detect thermal climbs, and verify forecasts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np


__all__ = [
    "IgcFix",
    "ThermalClimb",
    "parse_igc_text",
    "extract_thermals",
    "generate_synthetic_cambridge_igc_flight",
    "verify_forecast_against_thermals",
]


_EARTH_RADIUS_M = 6_371_000.0
_FEET_PER_METRE = 3.28084
_MS_TO_KT = 1.94384
_MS_TO_FPM = 196.8504


@dataclass
class IgcFix:
    """A single valid position and altitude fix from an IGC flight log."""

    timestamp_s: int
    lat: float
    lon: float
    alt_press_m: float
    alt_gnss_m: float


@dataclass
class ThermalClimb:
    """A detected circling climb and its estimated drift wind."""

    start_s: int
    end_s: int
    duration_s: int
    lat: float
    lon: float
    base_alt_ft: float
    top_alt_ft: float
    avg_climb_ms: float
    avg_climb_fpm: float
    peak_20s_climb_fpm: float
    drift_spd_kt: float
    drift_dir_deg: float


def _parse_igc_date(raw: str) -> str | None:
    """Convert a six-digit IGC date to an ISO date."""
    if not re.fullmatch(r"\d{6}", raw):
        return None
    try:
        day = int(raw[0:2])
        month = int(raw[2:4])
        year = 2000 + int(raw[4:6])
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _parse_b_coordinate(raw: str, degree_digits: int) -> float:
    """Parse a DDMMmmm or DDDMMmmm coordinate."""
    degree = int(raw[:degree_digits])
    minute = int(raw[degree_digits : degree_digits + 2])
    thousandth = int(raw[degree_digits + 2 : degree_digits + 5])
    return degree + (minute * 1000.0 + thousandth) / 60000.0


def parse_igc_text(igc_content: str) -> dict:
    """Parse an IGC text log into metadata and a list of valid fixes.

    Invalid ``B`` records are omitted. Timestamps after midnight are continued
    as elapsed seconds from the start of the UTC day.
    """
    date_iso: str | None = None
    pilot = ""
    glider = ""

    for raw_line in igc_content.splitlines():
        line = raw_line.strip()

        if date_iso is None:
            if line.startswith("HFDTEDATE:"):
                date_iso = _parse_igc_date(line[10:16])
            elif line.startswith("HFDTE:") and len(line) >= 13:
                date_iso = _parse_igc_date(line[6:12])
            elif line.startswith("HFDTE") and len(line) >= 11:
                date_iso = _parse_igc_date(line[5:11])

        if line.startswith("HFPLTPILOTINCHARGE:"):
            pilot = line[len("HFPLTPILOTINCHARGE:") :].strip()
        elif line.startswith("HFGTYGLIDERTYPE:"):
            glider = line[len("HFGTYGLIDERTYPE:") :].strip()

    fixes: list[IgcFix] = []
    previous_timestamp: int | None = None
    day_offset_s = 0

    for raw_line in igc_content.splitlines():
        line = raw_line.strip()
        if len(line) < 35 or not line.startswith("B"):
            continue

        try:
            hour = int(line[1:3])
            minute = int(line[3:5])
            second = int(line[5:7])
            raw_timestamp = hour * 3600 + minute * 60 + second

            if previous_timestamp is not None and raw_timestamp < previous_timestamp:
                day_offset_s += 86400
            previous_timestamp = raw_timestamp

            lat = _parse_b_coordinate(line[7:14], 2)
            if line[14] == "S":
                lat = -lat
            elif line[14] != "N":
                continue

            lon = _parse_b_coordinate(line[15:23], 3)
            if line[23] == "W":
                lon = -lon
            elif line[23] != "E":
                continue

            validity = line[24]
            if validity != "A":
                continue

            alt_press_m = float(int(line[25:30]))
            alt_gnss_m = float(int(line[30:35]))
        except (ValueError, IndexError):
            continue

        fixes.append(
            IgcFix(
                timestamp_s=day_offset_s + raw_timestamp,
                lat=lat,
                lon=lon,
                alt_press_m=alt_press_m,
                alt_gnss_m=alt_gnss_m,
            )
        )

    return {
        "date": date_iso,
        "pilot": pilot,
        "glider": glider,
        "fixes": fixes,
    }


def _wrap_degrees(angle_deg: float) -> float:
    """Wrap an angle to the interval [-180, 180) degrees."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def _moving_average(values: np.ndarray, window: int = 5) -> np.ndarray:
    """Compute a moving average with edge padding."""
    if values.size == 0:
        return values.copy()
    if values.size == 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window, dtype=np.float64) / window, mode="valid")


def _circular_window_bounds(
    candidate_start: int,
    candidate_end: int,
    heading_at_fix: np.ndarray,
) -> tuple[int, int] | None:
    """Find same-phase boundaries near the beginning and end of a circle."""
    if candidate_end <= candidate_start:
        return None

    seg = heading_at_fix[candidate_start : candidate_end + 1]
    if seg.size < 4 or np.any(np.isnan(seg)):
        return None

    headings = np.degrees(np.unwrap(np.radians(seg)))
    total_span = abs(float(headings[-1] - headings[0]))
    if total_span < 350.0:
        return None

    sign = 1.0 if headings[-1] >= headings[0] else -1.0
    start_idx = min(3, headings.size - 2)
    h0 = float(headings[start_idx])
    n_circles = int(abs(float(headings[-1]) - h0) // 360.0)
    if n_circles < 1:
        return None

    target_end_h = h0 + sign * (n_circles * 360.0)
    end_idx = int(np.argmin(np.abs(headings - target_end_h)))
    if end_idx <= start_idx:
        return None
    return candidate_start + start_idx, candidate_start + end_idx


def extract_thermals(
    fixes: list[IgcFix],
    min_duration_s: int = 45,
    min_gain_m: float = 60.0,
    max_groundspeed_ms: float = 22.0,
) -> list[ThermalClimb]:
    """Detect sustained circling climbs in an ordered sequence of fixes.

    A 25-second rolling window is considered circling when its mean turn rate
    is at least 5 degrees per second, or its net displacement is less than
    45 percent of path length. The window must also have positive mean
    vertical speed. Adjacent circling windows separated by no more than 12
    seconds are merged.
    """
    if len(fixes) < 2:
        return []

    ordered = sorted(fixes, key=lambda fix: fix.timestamp_s)
    timestamps = np.asarray(
        [float(fix.timestamp_s) for fix in ordered], dtype=np.float64
    )

    if np.any(np.diff(timestamps) <= 0.0):
        return []

    altitude = np.asarray(
        [
            fix.alt_gnss_m if fix.alt_gnss_m > 0.0 else fix.alt_press_m
            for fix in ordered
        ],
        dtype=np.float64,
    )
    smoothed_altitude = _moving_average(altitude, 5)

    reference_lat_rad = math.radians(ordered[0].lat)
    east_m = np.asarray(
        [
            _EARTH_RADIUS_M
            * math.radians(fix.lon - ordered[0].lon)
            * math.cos(reference_lat_rad)
            for fix in ordered
        ],
        dtype=np.float64,
    )
    north_m = np.asarray(
        [
            _EARTH_RADIUS_M * math.radians(fix.lat - ordered[0].lat)
            for fix in ordered
        ],
        dtype=np.float64,
    )

    delta_east = np.diff(east_m)
    delta_north = np.diff(north_m)
    segment_distance = np.hypot(delta_east, delta_north)
    segment_dt = np.diff(timestamps)

    segment_heading = np.full(delta_east.shape, np.nan, dtype=np.float64)
    valid_segments = segment_distance > 1e-6
    segment_heading[valid_segments] = np.degrees(
        np.arctan2(delta_east[valid_segments], delta_north[valid_segments])
    )

    turn_rate = np.zeros(len(ordered), dtype=np.float64)
    if len(ordered) >= 3:
        for index in range(1, len(ordered) - 1):
            if np.isnan(segment_heading[index - 1]) or np.isnan(
                segment_heading[index]
            ):
                continue
            elapsed = max(
                timestamps[index + 1] - timestamps[index - 1],
                1e-6,
            )
            turn_rate[index] = (
                _wrap_degrees(
                    segment_heading[index] - segment_heading[index - 1]
                )
                / elapsed
            )

    vertical_speed = np.zeros(len(ordered), dtype=np.float64)
    for index in range(len(ordered) - 1):
        vertical_speed[index] = (
            smoothed_altitude[index + 1] - smoothed_altitude[index]
        ) / segment_dt[index]
    if len(ordered) >= 2:
        vertical_speed[-1] = vertical_speed[-2]

    heading_at_fix = np.empty(len(ordered), dtype=np.float64)
    heading_at_fix[:-1] = segment_heading
    heading_at_fix[-1] = segment_heading[-1]

    window_s = 25.0
    true_window_starts: list[int] = []

    for start in range(len(ordered) - 1):
        end = int(np.searchsorted(timestamps, timestamps[start] + window_s, side="left"))
        if end >= len(ordered) or end <= start:
            continue

        turn_values = turn_rate[start + 1 : end + 1]
        vertical_values = vertical_speed[start : end]
        if turn_values.size == 0 or vertical_values.size == 0:
            continue

        path_length = float(np.sum(segment_distance[start:end]))
        net_displacement = math.hypot(
            float(east_m[end] - east_m[start]),
            float(north_m[end] - north_m[start]),
        )
        path_ratio = net_displacement / path_length if path_length > 1e-6 else 0.0

        mean_turn = float(np.mean(np.abs(turn_values)))
        mean_vertical_speed = float(np.mean(vertical_values))
        turning = mean_turn >= 5.0
        tightly_looped = path_ratio < 0.45

        if (turning or tightly_looped) and mean_vertical_speed > 0.15:
            true_window_starts.append(start)

    if not true_window_starts:
        return []

    candidate_groups: list[tuple[int, int]] = []
    group_start = true_window_starts[0]
    previous_start = group_start

    for start in true_window_starts[1:]:
        previous_end = int(
            np.searchsorted(timestamps, timestamps[previous_start] + window_s, side="left")
        )
        if timestamps[start] - timestamps[previous_end] <= 12.0:
            previous_start = start
            continue

        candidate_groups.append((group_start, previous_end))
        group_start = start
        previous_start = start

    previous_end = int(
        np.searchsorted(timestamps, timestamps[previous_start] + window_s, side="left")
    )
    candidate_groups.append((group_start, previous_end))

    thermals: list[ThermalClimb] = []

    for candidate_start, candidate_end in candidate_groups:
        if candidate_end <= candidate_start:
            continue

        turning_indices = np.flatnonzero(
            (np.arange(len(ordered)) > candidate_start)
            & (np.arange(len(ordered)) <= candidate_end)
            & (np.abs(turn_rate) >= 4.0)
        )

        if turning_indices.size == 0:
            continue

        best_group: list[int] = []
        current_group: list[int] = []

        for index in turning_indices:
            index = int(index)
            if current_group and index != current_group[-1] + 1:
                if len(current_group) > len(best_group):
                    best_group = current_group
                current_group = []
            current_group.append(index)
        if len(current_group) > len(best_group):
            best_group = current_group

        if len(best_group) < 2:
            continue

        raw_start = best_group[0]
        raw_end = best_group[-1]

        crossing_bounds = _circular_window_bounds(
            candidate_start, candidate_end, heading_at_fix
        )
        if crossing_bounds is not None:
            crossing_start, crossing_end = crossing_bounds
            if crossing_end > crossing_start:
                raw_start = crossing_start
                raw_end = crossing_end

        duration_float = float(timestamps[raw_end] - timestamps[raw_start])
        if duration_float <= 0.0:
            continue

        duration_s = int(round(duration_float))
        if duration_s < min_duration_s:
            continue

        raw_gain_m = float(altitude[raw_end] - altitude[raw_start])
        smoothed_gain_m = float(
            smoothed_altitude[raw_end] - smoothed_altitude[raw_start]
        )
        if max(raw_gain_m, smoothed_gain_m) < min_gain_m:
            continue

        segment_path_length = float(
            np.sum(segment_distance[raw_start:raw_end])
        )
        net_displacement = math.hypot(
            float(east_m[raw_end] - east_m[raw_start]),
            float(north_m[raw_end] - north_m[raw_start]),
        )
        average_groundspeed = net_displacement / duration_float
        if average_groundspeed > max_groundspeed_ms:
            continue

        gain_m = raw_gain_m
        average_climb_ms = gain_m / duration_float
        average_climb_fpm = average_climb_ms * _MS_TO_FPM

        peak_climb_ms = -math.inf
        for start in range(raw_start, raw_end):
            target_time = timestamps[start] + 20.0
            last = int(np.searchsorted(timestamps, target_time, side="right")) - 1
            for end in {last, min(last + 1, raw_end)}:
                if end <= start or end > raw_end:
                    continue
                elapsed = float(timestamps[end] - timestamps[start])
                if elapsed <= 0.0 or elapsed > 20.0:
                    continue
                rate = (
                    float(smoothed_altitude[end] - smoothed_altitude[start])
                    / elapsed
                )
                peak_climb_ms = max(peak_climb_ms, rate)

        if not math.isfinite(peak_climb_ms):
            peak_climb_ms = average_climb_ms

        drift_east = float(east_m[raw_end] - east_m[raw_start]) / duration_float
        drift_north = float(north_m[raw_end] - north_m[raw_start]) / duration_float

        drift_speed_kt = math.hypot(drift_east, drift_north) * _MS_TO_KT
        drift_direction_deg = (
            math.degrees(math.atan2(-drift_east, -drift_north)) + 360.0
        ) % 360.0

        thermals.append(
            ThermalClimb(
                start_s=int(round(timestamps[raw_start])),
                end_s=int(round(timestamps[raw_end])),
                duration_s=duration_s,
                lat=float(ordered[raw_start].lat),
                lon=float(ordered[raw_start].lon),
                base_alt_ft=float(altitude[raw_start] * _FEET_PER_METRE),
                top_alt_ft=float(altitude[raw_end] * _FEET_PER_METRE),
                avg_climb_ms=float(average_climb_ms),
                avg_climb_fpm=float(average_climb_fpm),
                peak_20s_climb_fpm=float(peak_climb_ms * _MS_TO_FPM),
                drift_spd_kt=float(drift_speed_kt),
                drift_dir_deg=float(drift_direction_deg),
            )
        )

    return thermals


def _lat_lon_to_local_xy(
    lat: float,
    lon: float,
    origin_lat: float,
    origin_lon: float,
) -> tuple[float, float]:
    """Project latitude and longitude into local east/north metres."""
    origin_lat_rad = math.radians(origin_lat)
    east = (
        _EARTH_RADIUS_M
        * math.radians(lon - origin_lon)
        * math.cos(origin_lat_rad)
    )
    north = _EARTH_RADIUS_M * math.radians(lat - origin_lat)
    return east, north


def _local_xy_to_lat_lon(
    east: float,
    north: float,
    origin_lat: float,
    origin_lon: float,
) -> tuple[float, float]:
    """Invert the local equirectangular projection."""
    origin_lat_rad = math.radians(origin_lat)
    lat = origin_lat + math.degrees(north / _EARTH_RADIUS_M)
    lon = origin_lon + math.degrees(
        east / (_EARTH_RADIUS_M * math.cos(origin_lat_rad))
    )
    return lat, lon


def _format_igc_coordinate(value: float, degree_digits: int) -> str:
    """Format decimal degrees as an IGC DDMMmmm/DDDMMmmm coordinate."""
    if degree_digits == 2:
        hemisphere = "N" if value >= 0.0 else "S"
    else:
        hemisphere = "E" if value >= 0.0 else "W"
    absolute = abs(value)
    total_minute_thousandths = int(round(absolute * 60000.0))
    degrees = total_minute_thousandths // 60000
    minute_thousandths = total_minute_thousandths % 60000
    minutes = minute_thousandths // 1000
    thousandths = minute_thousandths % 1000
    return (
        f"{degrees:0{degree_digits}d}{minutes:02d}{thousandths:03d}{hemisphere}"
    )


def _format_igc_time(timestamp_s: int) -> str:
    """Format elapsed seconds as an IGC UTC time."""
    seconds = timestamp_s % 86400
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    whole_seconds = seconds % 60
    return f"{hours:02d}{minutes:02d}{whole_seconds:02d}"


def generate_synthetic_cambridge_igc_flight(
    date_str: str = "2026-12-17",
    start_hour_utc: int = 12,
) -> str:
    """Generate a synthetic Cambridge-to-Duxford-and-back IGC flight.

    The flight contains four eight-circle thermal climbs with a steady
    285-degree wind at 16 knots. Straight legs cruise at approximately 34 m/s
    and descend at 0.8 m/s.
    """
    if not 0 <= start_hour_utc <= 23:
        raise ValueError("start_hour_utc must be between 0 and 23")

    flight_date = datetime.strptime(date_str, "%Y-%m-%d")
    origin_lat = 52.1858
    origin_lon = -0.1147

    records: list[tuple[float, float, float]] = []
    current_east, current_north = 0.0, 0.0
    current_alt_ft = 2500.0
    current_time_s = 0

    def add_record(east: float, north: float, altitude_ft: float) -> None:
        lat, lon = _local_xy_to_lat_lon(
            east, north, origin_lat, origin_lon
        )
        records.append((lat, lon, altitude_ft))

    def add_cruise(
        target_lat: float,
        target_lon: float,
    ) -> None:
        nonlocal current_east, current_north, current_alt_ft, current_time_s

        target_east, target_north = _lat_lon_to_local_xy(
            target_lat, target_lon, origin_lat, origin_lon
        )
        distance = math.hypot(
            target_east - current_east,
            target_north - current_north,
        )
        duration_s = max(1, int(round(distance / 34.0)))
        start_east = current_east
        start_north = current_north
        start_alt_ft = current_alt_ft
        sink_m_s = 0.78

        for elapsed in range(1, duration_s + 1):
            fraction = elapsed / duration_s
            current_east = start_east + fraction * (target_east - start_east)
            current_north = start_north + fraction * (
                target_north - start_north
            )
            current_alt_ft = max(
                950.0,
                start_alt_ft - sink_m_s * elapsed * _FEET_PER_METRE,
            )
            current_time_s += 1
            add_record(current_east, current_north, current_alt_ft)

    def add_thermal(
        climb_rate_m_s: float,
        duration_s: int = 160,
    ) -> None:
        nonlocal current_east, current_north, current_alt_ft, current_time_s

        turn_rate_deg_s = 18.0
        turn_rate_rad_s = math.radians(turn_rate_deg_s)
        airspeed_m_s = 24.0
        radius_m = airspeed_m_s / turn_rate_rad_s

        circle_centre_east = current_east
        circle_centre_north = current_north - radius_m
        base_alt_ft = current_alt_ft

        wind_speed_kt = 16.0
        wind_speed_m_s = wind_speed_kt / _MS_TO_KT
        wind_from_deg = 285.0
        wind_towards_deg = wind_from_deg + 180.0
        drift_east = wind_speed_m_s * math.sin(
            math.radians(wind_towards_deg)
        )
        drift_north = wind_speed_m_s * math.cos(
            math.radians(wind_towards_deg)
        )

        for elapsed in range(1, duration_s + 1):
            phase = turn_rate_rad_s * elapsed
            centre_east = circle_centre_east + drift_east * elapsed
            centre_north = circle_centre_north + drift_north * elapsed
            current_east = centre_east + radius_m * math.sin(phase)
            current_north = centre_north + radius_m * math.cos(phase)
            current_alt_ft = base_alt_ft + (
                climb_rate_m_s * elapsed * _FEET_PER_METRE
            )
            current_time_s += 1
            add_record(current_east, current_north, current_alt_ft)

    add_record(current_east, current_north, current_alt_ft)

    add_thermal(1.45, duration_s=280)
    add_cruise(52.0435, -0.0410)
    add_thermal(1.60, duration_s=310)
    add_cruise(52.0908, 0.1319)
    add_thermal(1.50, duration_s=260)
    add_cruise(52.2415, 0.3760)
    add_thermal(1.65, duration_s=310)
    add_cruise(origin_lat, origin_lon)

    lines = [
        "ACAM001 Cambridge Soaring Verifier",
        f"HFDTE{flight_date.strftime('%d%m%y')}",
        "HFPLTPILOTINCHARGE:CGC Cross-Country Verification Flight",
        "HFGTYGLIDERTYPE:ASW-27B (15m)",
    ]

    for index, (lat, lon, altitude_ft) in enumerate(records):
        alt_int = int(round(altitude_ft / _FEET_PER_METRE))
        alt_str = f"{alt_int:05d}" if alt_int >= 0 else f"{alt_int:05d}"
        timestamp = start_hour_utc * 3600 + index
        lines.append(
            "B"
            + _format_igc_time(timestamp)
            + _format_igc_coordinate(lat, 2)
            + _format_igc_coordinate(lon, 3)
            + "A"
            + alt_str
            + alt_str
        )

    return "\n".join(lines) + "\n"


def verify_forecast_against_thermals(
    thermals: list[ThermalClimb],
    forecast_lookup_fn: Callable[[float, float, int], dict],
) -> dict:
    """Compare forecast thermal predictions with detected thermal climbs."""
    if not thermals:
        return {
            "n_thermals": 0,
            "climb_mae_fpm": 0.0,
            "climb_bias_fpm": 0.0,
            "ceiling_mae_ft": 0.0,
            "wind_mae_kt": 0.0,
            "thermals": [],
        }

    climb_errors: list[float] = []
    climb_biases: list[float] = []
    ceiling_errors: list[float] = []
    wind_errors: list[float] = []
    thermal_results: list[dict] = []

    for thermal in thermals:
        midpoint_s = (thermal.start_s + thermal.end_s) // 2
        prediction = forecast_lookup_fn(
            thermal.lat, thermal.lon, midpoint_s
        )

        predicted_wstar_fpm = float(prediction["wstar_fpm"])
        predicted_hglider_ft = float(prediction["hglider_ft"])
        predicted_blwind_kt = float(prediction["blwind_kt"])
        predicted_climb_fpm = 0.72 * predicted_wstar_fpm

        observed_climb_fpm = float(thermal.avg_climb_fpm)
        observed_ceiling_ft = float(thermal.top_alt_ft)
        observed_wind_kt = float(thermal.drift_spd_kt)

        climb_error = predicted_climb_fpm - observed_climb_fpm
        climb_errors.append(abs(climb_error))
        climb_biases.append(climb_error)
        ceiling_errors.append(abs(predicted_hglider_ft - observed_ceiling_ft))
        wind_errors.append(abs(predicted_blwind_kt - observed_wind_kt))

        thermal_results.append(
            {
                "lat": float(thermal.lat),
                "lon": float(thermal.lon),
                "start_s": int(thermal.start_s),
                "end_s": int(thermal.end_s),
                "observed_climb_fpm": observed_climb_fpm,
                "predicted_climb_fpm": float(predicted_climb_fpm),
                "predicted_wstar_fpm": predicted_wstar_fpm,
                "observed_ceiling_ft": observed_ceiling_ft,
                "predicted_hglider_ft": predicted_hglider_ft,
                "observed_wind_kt": observed_wind_kt,
                "predicted_blwind_kt": predicted_blwind_kt,
            }
        )

    return {
        "n_thermals": len(thermals),
        "climb_mae_fpm": float(np.mean(climb_errors)),
        "climb_bias_fpm": float(np.mean(climb_biases)),
        "ceiling_mae_ft": float(np.mean(ceiling_errors)),
        "wind_mae_kt": float(np.mean(wind_errors)),
        "thermals": thermal_results,
    }
