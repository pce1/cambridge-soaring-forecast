from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import requests


API_URL = "https://api.open-meteo.com/v1/forecast"
SURFACE_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "surface_pressure",
    "shortwave_radiation",
    "sensible_heat_flux",
    "latent_heat_flux",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "cloud_cover",
    "cape",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
]
LEVEL_VARS = [
    "temperature",
    "relative_humidity",
    "wind_speed",
    "wind_direction",
    "geopotential_height",
]
MODEL_LEVELS = {
    "ukmo_seamless": [
        1000,
        975,
        950,
        925,
        900,
        850,
        800,
        750,
        700,
        650,
        600,
    ],
    "icon_seamless": [1000, 975, 950, 925, 900, 850, 800, 700, 600],
}


def fetch_model(
    model: str,
    lats: Sequence[float],
    lons: Sequence[float],
    cache_dir: str | os.PathLike[str],
    *,
    levels: list[int] | None = None,
    forecast_days: int = 5,
    chunk: int = 40,
    pace_s: float = 31.0,
    max_age_h: float = 3.0,
    retries: int = 6,
    retry_wait_s: float = 60.0,
    session: Any | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Fetch one Open-Meteo model over a regular latitude/longitude grid.

    The grid is flattened in row-major order, and each request contains a
    consecutive chunk of those flattened points.  Ambiguity resolution: a
    bare JSON object is interpreted as a one-point response, while a JSON
    list is interpreted as one response object per requested point in request
    order.
    """
    lats_array = np.asarray(lats, dtype=np.float64)
    lons_array = np.asarray(lons, dtype=np.float64)

    if lats_array.ndim != 1 or lons_array.ndim != 1:
        raise ValueError("lats and lons must be one-dimensional sequences")
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    if retries <= 0:
        raise ValueError("retries must be positive")

    if levels is None:
        level_list = [int(level) for level in MODEL_LEVELS[model]]
    else:
        level_list = [int(level) for level in levels]

    ny = int(lats_array.size)
    nx = int(lons_array.size)
    point_count = ny * nx
    number_of_chunks = (point_count + chunk - 1) // chunk

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    key_material = json.dumps(
        [
            model,
            [round(float(x), 4) for x in lats_array],
            [round(float(x), 4) for x in lons_array],
            level_list,
            forecast_days,
            chunk,
        ]
    )
    cache_key = hashlib.sha1(key_material.encode("utf-8")).hexdigest()[:12]

    if session is None:
        session = requests.Session()

    requested_hourly = list(SURFACE_VARS)
    requested_hourly.extend(
        f"{variable}_{level}hPa"
        for variable in LEVEL_VARS
        for level in level_list
    )

    def request_chunk(chunk_index: int, expected_points: int, has_more: bool) -> list:
        params = {
            "latitude": ",".join(
                f"{float(lats_array[index // nx]):.4f}"
                for index in range(chunk_index * chunk, chunk_index * chunk + expected_points)
            ),
            "longitude": ",".join(
                f"{float(lons_array[index % nx]):.4f}"
                for index in range(chunk_index * chunk, chunk_index * chunk + expected_points)
            ),
            "hourly": ",".join(requested_hourly),
            "models": model,
            "forecast_days": forecast_days,
            "wind_speed_unit": "ms",
            "timezone": "GMT",
        }

        for attempt in range(retries):
            request_sent = False
            failure_message = ""

            try:
                request_sent = True
                response = session.get(API_URL, params=params, timeout=90)
                status_code = response.status_code

                if status_code != 200:
                    failure_message = f"HTTP status {status_code}"
                else:
                    payload = response.json()
                    if isinstance(payload, dict) and "error" in payload:
                        failure_message = f"API error: {payload['error']}"
                    else:
                        if isinstance(payload, dict):
                            chunk_data = [payload]
                        elif isinstance(payload, list):
                            chunk_data = payload
                        else:
                            raise RuntimeError(
                                f"{model}: chunk {chunk_index} returned invalid JSON data"
                            )

                        if has_more:
                            time.sleep(pace_s)
                        return chunk_data

            except requests.RequestException as error:
                failure_message = f"request exception: {error}"

            log(f"{model} chunk {chunk_index}: {failure_message}")

            if attempt < retries - 1:
                time.sleep(retry_wait_s)

            if request_sent and has_more:
                time.sleep(pace_s)

        raise RuntimeError(
            f"{model}: failed to fetch chunk {chunk_index} after {retries} attempts"
        )

    times: list[str] = []
    times_initialized = False
    surface_arrays: dict[str, np.ndarray] = {}
    level_arrays: dict[str, np.ndarray] = {}
    elevation = np.full((ny, nx), np.nan, dtype=np.float32)

    for chunk_index in range(number_of_chunks):
        start = chunk_index * chunk
        end = min(start + chunk, point_count)
        expected_points = end - start
        has_more = chunk_index < number_of_chunks - 1
        chunk_cache_path = cache_path / f"{model}_{cache_key}_{chunk_index:03d}.json"

        chunk_data: list | None = None
        if chunk_cache_path.exists():
            age_seconds = time.time() - chunk_cache_path.stat().st_mtime
            if age_seconds < max_age_h * 3600.0:
                with chunk_cache_path.open("r", encoding="utf-8") as cache_file:
                    chunk_data = json.load(cache_file)

        if chunk_data is None:
            chunk_data = request_chunk(chunk_index, expected_points, has_more)
            temporary_path = chunk_cache_path.with_name(chunk_cache_path.name + ".tmp")
            with temporary_path.open("w", encoding="utf-8") as cache_file:
                json.dump(chunk_data, cache_file)
            os.replace(temporary_path, chunk_cache_path)

        if len(chunk_data) != expected_points:
            raise RuntimeError(
                f"{model}: chunk {chunk_index} returned {len(chunk_data)} points; "
                f"expected {expected_points}"
            )

        for local_index, point in enumerate(chunk_data):
            global_index = start + local_index
            latitude_index, longitude_index = divmod(global_index, nx)

            if not isinstance(point, dict):
                raise RuntimeError(
                    f"{model}: invalid point data in chunk {chunk_index}"
                )

            hourly = point.get("hourly", {}) or {}
            point_times = list(hourly.get("time", []))

            if not times_initialized:
                times = point_times
                times_initialized = True
                time_count = len(times)
                surface_arrays = {
                    name: np.full((time_count, ny, nx), np.nan, dtype=np.float32)
                    for name in SURFACE_VARS
                }
                level_arrays = {
                    name: np.full(
                        (time_count, ny, nx, len(level_list)),
                        np.nan,
                        dtype=np.float32,
                    )
                    for name in LEVEL_VARS
                }
            elif point_times != times:
                raise RuntimeError(
                    f"{model}: time list differs between grid points"
                )

            elevation_value = point.get("elevation")
            if elevation_value is not None:
                elevation[latitude_index, longitude_index] = np.float32(elevation_value)

            for name in SURFACE_VARS:
                values = hourly.get(name)
                if values is None:
                    continue
                values_array = np.asarray(values, dtype=np.float32)
                if values_array.ndim != 1 or values_array.size != len(times):
                    raise RuntimeError(
                        f"{model}: invalid time dimension for {name} at point "
                        f"{global_index}"
                    )
                surface_arrays[name][:, latitude_index, longitude_index] = values_array

            for name in LEVEL_VARS:
                for level_index, level in enumerate(level_list):
                    values = hourly.get(f"{name}_{level}hPa")
                    if values is None:
                        continue
                    values_array = np.asarray(values, dtype=np.float32)
                    if values_array.ndim != 1 or values_array.size != len(times):
                        raise RuntimeError(
                            f"{model}: invalid time dimension for {name}_{level}hPa "
                            f"at point {global_index}"
                        )
                    level_arrays[name][
                        :, latitude_index, longitude_index, level_index
                    ] = values_array

    if not times_initialized:
        surface_arrays = {
            name: np.full((0, ny, nx), np.nan, dtype=np.float32)
            for name in SURFACE_VARS
        }
        level_arrays = {
            name: np.full(
                (0, ny, nx, len(level_list)), np.nan, dtype=np.float32
            )
            for name in LEVEL_VARS
        }

    result = {
        "model": model,
        "levels": level_list,
        "times": times,
        "lats": lats_array.astype(np.float64, copy=True),
        "lons": lons_array.astype(np.float64, copy=True),
        "elevation": elevation,
    }
    result.update(surface_arrays)
    result.update(level_arrays)
    return result
