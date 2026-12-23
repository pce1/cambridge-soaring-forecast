import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from soaring_engine import local_forecast, nwp_fetch


class _FakeResponse:
    """Minimal response object returned by :class:`FakeSession`."""

    def __init__(self, status_code: int, payload: object):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload


class FakeSession:
    """Deterministic Open-Meteo-like session for downloader tests."""

    def __init__(
        self,
        *,
        fail_first: int = 0,
        null_names: tuple[str, ...] = (),
        missing_names: tuple[str, ...] = (),
        elevation_fn=None,
        time_count: int = 48,
    ):
        self.fail_first = fail_first
        self.null_names = set(null_names)
        self.missing_names = set(missing_names)
        self.elevation_fn = elevation_fn
        self.time_count = time_count
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=90):
        self.calls.append(dict(params or {}))

        if len(self.calls) <= self.fail_first:
            return _FakeResponse(429, {})

        latitudes = [
            float(value) for value in str(params["latitude"]).split(",")
        ]
        longitudes = [
            float(value) for value in str(params["longitude"]).split(",")
        ]
        times = [
            f"2026-07-10T{hour:02d}:00" for hour in range(24)
        ] + [
            f"2026-07-11T{hour:02d}:00" for hour in range(24)
        ]
        times = times[: self.time_count]

        points = []
        for latitude, longitude in zip(latitudes, longitudes):
            hourly = {"time": list(times)}
            for name in str(params["hourly"]).split(","):
                if name in self.missing_names:
                    continue
                if name in self.null_names:
                    hourly[name] = [None] * len(times)
                else:
                    hourly[name] = [0.0] * len(times)

            if self.elevation_fn is None:
                elevation = 50.0
            else:
                elevation = float(self.elevation_fn(latitude, longitude))
            points.append({"elevation": elevation, "hourly": hourly})

        payload = points[0] if len(points) == 1 else points
        return _FakeResponse(200, payload)


def fake_fetch(model, lats, lons, cache_dir, **kw) -> dict:
    """Return a deterministic, physically plausible NWP model result."""
    del cache_dir, kw

    latitudes = np.asarray(lats, dtype=np.float64)
    longitudes = np.asarray(lons, dtype=np.float64)
    ny = latitudes.size
    nx = longitudes.size
    nt = 48

    times = [
        f"2026-07-10T{hour:02d}:00" for hour in range(24)
    ] + [
        f"2026-07-11T{hour:02d}:00" for hour in range(24)
    ]

    levels = [int(level) for level in nwp_fetch.MODEL_LEVELS[model]]
    level_count = len(levels)

    def full(value: float) -> np.ndarray:
        return np.full((nt, ny, nx), value, dtype=np.float32)

    result = {
        "model": model,
        "levels": levels,
        "times": times,
        "lats": latitudes.copy(),
        "lons": longitudes.copy(),
        "elevation": np.full((ny, nx), 50.0, dtype=np.float32),
        "temperature_2m": full(24.0),
        "dew_point_2m": full(12.0),
        "surface_pressure": full(1005.0),
        "shortwave_radiation": full(700.0),
        "latent_heat_flux": full(100.0),
        "cloud_cover_low": full(0.0),
        "cloud_cover": full(0.0),
        "cape": full(0.0),
        "precipitation": full(0.0),
        "wind_speed_10m": full(5.0),
        "wind_direction_10m": full(240.0),
    }

    if model == "ukmo_seamless":
        result["sensible_heat_flux"] = np.full(
            (nt, ny, nx), np.nan, dtype=np.float32
        )
    else:
        result["sensible_heat_flux"] = full(-250.0)

    level_temperature = np.empty(
        (nt, ny, nx, level_count), dtype=np.float32
    )
    geopotential_height = np.empty(
        (nt, ny, nx, level_count), dtype=np.float32
    )
    for level_index, pressure in enumerate(levels):
        theta = 296.5 if pressure >= 850 else 302.0
        temperature = theta * (pressure / 1000.0) ** 0.2854 - 273.15
        height = 44330.0 * (1.0 - (pressure / 1013.25) ** 0.1903)
        level_temperature[:, :, :, level_index] = temperature
        geopotential_height[:, :, :, level_index] = height

    result["temperature"] = level_temperature
    result["relative_humidity"] = np.full(
        (nt, ny, nx, level_count), 50.0, dtype=np.float32
    )
    result["wind_speed"] = np.full(
        (nt, ny, nx, level_count), 5.0, dtype=np.float32
    )
    result["wind_direction"] = np.full(
        (nt, ny, nx, level_count), 240.0, dtype=np.float32
    )
    result["geopotential_height"] = geopotential_height
    return result


def _prepare_output(tmp_path: Path) -> Path:
    source = (
        Path(__file__).resolve().parents[1]
        / "public"
        / "soaring_data"
        / "rasters"
        / "static_150m.webp"
    )
    if not source.is_file():
        pytest.skip(f"static raster is unavailable: {source}")

    out_dir = tmp_path / "out"
    raster_dir = out_dir / "rasters"
    raster_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, raster_dir / "static_150m.webp")
    return out_dir


@pytest.fixture(scope="module")
def successful_build(tmp_path_factory):
    """Build one forecast shared by the output and cleanup assertions."""
    tmp_path = tmp_path_factory.mktemp("successful-build")
    out_dir = _prepare_output(tmp_path)
    raster_dir = out_dir / "rasters"
    stale_path = raster_dir / "2020-01-01_1200_A.webp"
    notes_path = raster_dir / "notes.txt"
    stale_path.write_bytes(b"stale")
    notes_path.write_text("keep", encoding="utf-8")

    metadata = local_forecast.build_forecast(
        out_dir,
        tmp_path / "cache",
        fetch=fake_fetch,
        log=lambda *args: None,
    )
    return out_dir, metadata, stale_path, notes_path


def test_fetch_model_chunks_and_preserves_point_order(tmp_path):
    lats = [50.0, 49.0, 48.0]
    lons = [10.0, 11.0, 12.0, 13.0]
    session = FakeSession(
        elevation_fn=lambda latitude, longitude: latitude * 1000.0 + longitude
    )

    result = nwp_fetch.fetch_model(
        "ukmo_seamless",
        lats,
        lons,
        tmp_path / "cache",
        chunk=5,
        pace_s=0,
        retry_wait_s=0,
        session=session,
    )

    assert len(session.calls) == 3
    assert result["temperature_2m"].shape == (48, 3, 4)
    assert result["temperature"].shape == (
        48,
        3,
        4,
        len(nwp_fetch.MODEL_LEVELS["ukmo_seamless"]),
    )
    assert result["elevation"].shape == (3, 4)
    assert np.isclose(result["elevation"][0, 0], 50.0 * 1000.0 + 10.0)
    assert np.isclose(result["elevation"][1, 2], 49.0 * 1000.0 + 12.0)


def test_fetch_model_uses_cache_for_identical_request(tmp_path):
    lats = [50.0, 49.0, 48.0]
    lons = [10.0, 11.0, 12.0, 13.0]
    cache_dir = tmp_path / "cache"

    first_session = FakeSession()
    nwp_fetch.fetch_model(
        "ukmo_seamless",
        lats,
        lons,
        cache_dir,
        chunk=5,
        pace_s=0,
        retry_wait_s=0,
        session=first_session,
    )
    assert len(first_session.calls) == 3

    second_session = FakeSession()
    nwp_fetch.fetch_model(
        "ukmo_seamless",
        lats,
        lons,
        cache_dir,
        chunk=5,
        pace_s=0,
        retry_wait_s=0,
        session=second_session,
    )
    assert len(second_session.calls) == 0


def test_fetch_model_converts_null_and_missing_values_to_nan(tmp_path):
    session = FakeSession(
        null_names=("temperature_2m",),
        missing_names=("dew_point_2m",),
    )

    result = nwp_fetch.fetch_model(
        "ukmo_seamless",
        [50.0],
        [10.0],
        tmp_path / "cache",
        pace_s=0,
        retry_wait_s=0,
        session=session,
    )

    assert np.isnan(result["temperature_2m"]).all()
    assert np.isnan(result["dew_point_2m"]).all()


def test_fetch_model_retries_429_and_raises_after_exhaustion(tmp_path):
    success_session = FakeSession(fail_first=2)
    result = nwp_fetch.fetch_model(
        "ukmo_seamless",
        [50.0],
        [10.0],
        tmp_path / "success-cache",
        pace_s=0,
        retry_wait_s=0,
        retries=3,
        session=success_session,
    )
    assert len(success_session.calls) == 3
    assert result["temperature_2m"].shape == (48, 1, 1)

    failure_session = FakeSession(fail_first=3)
    with pytest.raises(RuntimeError):
        nwp_fetch.fetch_model(
            "ukmo_seamless",
            [50.0],
            [10.0],
            tmp_path / "failure-cache",
            pace_s=0,
            retry_wait_s=0,
            retries=2,
            session=failure_session,
        )
    assert len(failure_session.calls) == 2


def test_to_fine_interpolates_inside_and_replicates_edges_outside():
    grid_lats = [30.0, 29.0, 28.0]
    grid_lons = [10.0, 11.0, 12.0]
    coarse = np.array(
        [
            [2.0 * latitude + 3.0 * longitude for longitude in grid_lons]
            for latitude in grid_lats
        ],
        dtype=np.float64,
    )

    fine = local_forecast.to_fine(
        coarse,
        grid_lats,
        grid_lons,
        [29.5, 31.0, 27.0],
        [10.5, 13.0, 9.0],
    )

    expected = np.array(
        [
            [
                2.0 * 29.5 + 3.0 * 10.5,
                2.0 * 29.5 + 3.0 * 12.0,
                2.0 * 29.5 + 3.0 * 10.0,
            ],
            [
                2.0 * 30.0 + 3.0 * 10.5,
                2.0 * 30.0 + 3.0 * 12.0,
                2.0 * 30.0 + 3.0 * 10.0,
            ],
            [
                2.0 * 28.0 + 3.0 * 10.5,
                2.0 * 28.0 + 3.0 * 12.0,
                2.0 * 28.0 + 3.0 * 10.0,
            ],
        ]
    )
    assert np.allclose(fine, expected, atol=1e-6)


def test_box_mean_preserves_constants_and_spreads_one_sample():
    constant = np.full((5, 7), 3.25, dtype=np.float64)
    assert np.allclose(local_forecast.box_mean(constant, size=3), constant)

    single = np.zeros((9, 9), dtype=np.float64)
    single[4, 4] = 1.0
    filtered = local_forecast.box_mean(single, size=3)

    assert np.allclose(filtered[3:6, 3:6], 1.0 / 9.0)
    assert np.count_nonzero(filtered) == 9


def test_build_forecast_writes_metadata_rasters_and_archive(
    successful_build,
):
    out_dir, metadata, _, _ = successful_build

    assert metadata["dates"] == ["2026-07-10", "2026-07-11"]
    assert metadata["engine"] == "local-profile-v2"

    metadata_path = out_dir / "forecast_meta.json"
    assert metadata_path.is_file()
    metadata_text = metadata_path.read_text(encoding="utf-8")
    assert "NaN" not in metadata_text
    assert "Infinity" not in metadata_text
    parsed_metadata = json.loads(metadata_text)
    assert parsed_metadata["engine"] == "local-profile-v2"

    for group in ("A", "B", "C"):
        raster_path = out_dir / "rasters" / f"2026-07-10_1200_{group}.webp"
        assert raster_path.is_file()
        with Image.open(raster_path) as image:
            assert image.size == (560, 560)
            assert image.mode == "RGB"

    archive_files = list((out_dir / "archive").glob("*.json"))
    assert archive_files

    site = metadata["sites"][0]
    timeline = site["timeline"]["2026-07-10"]["1200"]
    assert 300 <= timeline["wstar"] <= 700
    assert timeline["cubase"] > timeline["hglider"] > 0
    assert timeline["sfcshf"] > 100
    assert abs(
        ((timeline["blwind_dir"] - 240.0 + 180.0) % 360.0) - 180.0
    ) <= 5
    assert isinstance(timeline["profile"]["levels"], list)
    assert timeline["profile"]["levels"]

    raster_path = out_dir / "rasters" / "2026-07-10_1200_A.webp"
    with Image.open(raster_path) as image:
        raster = np.asarray(image.convert("RGB"))
    decoded_wstar = raster[site["row"], site["col"], 0] / 255.0 * 1000.0
    assert abs(decoded_wstar - timeline["wstar"]) <= 5


def test_build_forecast_rejects_all_nan_icon_heat_flux(tmp_path):
    out_dir = _prepare_output(tmp_path)

    def fetch_with_nan_icon(model, lats, lons, cache_dir, **kw):
        result = fake_fetch(model, lats, lons, cache_dir, **kw)
        if model == "icon_seamless":
            result["sensible_heat_flux"] = np.full_like(
                result["sensible_heat_flux"], np.nan
            )
        return result

    with pytest.raises(RuntimeError):
        local_forecast.build_forecast(
            out_dir,
            tmp_path / "cache",
            fetch=fetch_with_nan_icon,
            log=lambda *args: None,
        )

    assert not (out_dir / "forecast_meta.json").exists()


def test_build_forecast_removes_stale_rasters_but_keeps_other_files(
    successful_build,
):
    out_dir, _, stale_path, notes_path = successful_build

    assert not stale_path.exists()
    assert (out_dir / "rasters" / "static_150m.webp").is_file()
    assert notes_path.is_file()
