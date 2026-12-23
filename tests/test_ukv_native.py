"""Tests for the native Met Office UKV archive reader."""

import datetime
import io
import pathlib

import h5py
import numpy as np
import pyproj
import pytest

from soaring_engine import ukv_native as un

UTC = datetime.timezone.utc

#: Reference "now", run and valid time of the synthetic archive.
NOW = datetime.datetime(2026, 7, 10, 9, 30, tzinfo=UTC)
RUN = datetime.datetime(2026, 7, 10, 5, 0, tzinfo=UTC)
VALID = datetime.datetime(2026, 7, 10, 12, 0, tzinfo=UTC)

STAMPS = ["2026-07-10T12:00", "2026-07-20T12:00"]
DOMAIN = {
    "lat_north": 52.5,
    "lat_south": 51.9,
    "lon_west": -0.3,
    "lon_east": 0.55,
}

#: Height levels (m above ground) written into the synthetic level files.
TEST_HEIGHTS = (
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
    200.0,
    400.0,
    800.0,
    1600.0,
    3200.0,
    6400.0,
)

#: Pressure levels (Pa) written into the synthetic humidity file.
TEST_PRESSURES = (
    100000.0,
    97500.0,
    95000.0,
    92500.0,
    90000.0,
    85000.0,
    80000.0,
    75000.0,
    70000.0,
    65000.0,
    60000.0,
    55000.0,
)

#: Constant file values (file units) of the scalar surface parameters.
SURFACE_VALUES = {
    "temperature_2m": 288.15,
    "dew_point_2m": 283.15,
    "surface_pressure": 101000.0,
    "shortwave_radiation": 500.0,
    "heat_flux_up": 150.0,
    "cloud_cover_low": 0.25,
    "cloud_cover_mid": 0.5,
    "cloud_cover_high": 0.75,
    "cloud_cover": 1.0,
    "cape": 100.0,
    "precipitation": 0.002,
}


def _project(lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project the outer product of ``lats``/``lons`` onto the model grid."""
    transformer = pyproj.Transformer.from_crs("EPSG:4326", un.PROJ, always_xy=True)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return transformer.transform(lon_grid, lat_grid)


def _archive_path(root: pathlib.Path, param: str) -> pathlib.Path:
    """Local path of ``param`` for the fixture run, laid out like the archive."""
    url = un.file_url(RUN, VALID, param)
    prefix = un.BUCKET_URL + "/"
    assert url.startswith(prefix)
    return pathlib.Path(root) / url[len(prefix) :]


def make_file(path: pathlib.Path, param: str, valid_index: int) -> None:
    """Write a small NetCDF-4-like HDF5 file that mimics one archive file."""
    nx, ny = 60, 56
    spacing = 2000.0

    transformer = pyproj.Transformer.from_crs("EPSG:4326", un.PROJ, always_xy=True)
    centre_x, centre_y = transformer.transform(0.12, 52.2)
    x0 = float(np.round((centre_x - spacing * (nx - 1) / 2.0) / spacing) * spacing)
    y0 = float(np.round((centre_y - spacing * (ny - 1) / 2.0) / spacing) * spacing)
    x = x0 + spacing * np.arange(nx, dtype=np.float64)
    y = y0 + spacing * np.arange(ny, dtype=np.float64)

    heights = np.asarray(TEST_HEIGHTS, dtype=np.float64)
    pressures = np.asarray(TEST_PRESSURES, dtype=np.float64)

    surface_key = {
        name: key for key, (name, _scale, _offset) in un.SURFACE_PARAMS.items()
    }
    level_key = {name: key for key, (name, _scale, _offset) in un.LEVEL_PARAMS.items()}

    coord_name: str | None = None
    coord: np.ndarray | None = None
    flag: np.ndarray | None = None

    if param in level_key:
        key = level_key[param]
        if key == "temperature":
            values = 288.15 - 0.0065 * heights
        elif key == "wind_speed":
            values = np.full(heights.size, 10.0)
        elif key == "wind_direction":
            values = np.full(heights.size, 270.0)
        else:
            raise ValueError(f"unexpected level parameter {param!r}")
        data = np.broadcast_to(values[:, None, None], (heights.size, ny, nx))
        coord_name, coord = "height", heights
    elif param == un.RH_PARAM:
        values = np.where(np.arange(pressures.size) < 6, 0.8, 0.2)
        data = np.broadcast_to(values[:, None, None], (pressures.size, ny, nx))
        coord_name, coord = "pressure", pressures
        flag = np.zeros(data.shape, dtype=np.int8)
    else:
        key = surface_key[param]
        west = np.arange(nx) < nx // 2
        if key == "wind_speed_10m":
            data = np.broadcast_to(np.where(west, 5.0, 10.0), (ny, nx))
        elif key == "wind_direction_10m":
            data = np.broadcast_to(np.where(west, 350.0, 10.0), (ny, nx))
        elif key == "elevation":
            data = np.broadcast_to(0.001 * (x - x.min()), (ny, nx))
        else:
            data = np.full((ny, nx), SURFACE_VALUES[key], dtype=np.float64)

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["valid_index"] = int(valid_index)
        handle.create_dataset("projection_x_coordinate", data=x)
        handle.create_dataset("projection_y_coordinate", data=y)
        if coord is not None:
            handle.create_dataset(coord_name, data=coord)
        handle.create_dataset("data", data=np.array(data, dtype=np.float32))
        if flag is not None:
            handle.create_dataset("flag", data=flag)


class LocalOpener:
    """Serve archive URLs from a local directory tree and count the calls."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.calls = 0

    def __call__(self, url: str) -> io.BufferedReader:
        self.calls += 1
        prefix = un.BUCKET_URL + "/"
        if not url.startswith(prefix):
            raise FileNotFoundError(url)
        path = self.root / url[len(prefix) :]
        if not path.is_file():
            raise FileNotFoundError(url)
        return open(path, "rb")


@pytest.fixture
def archive(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write one run / one valid time of every parameter under ``tmp_path``."""
    root = tmp_path / "archive"
    params = [name for name, _scale, _offset in un.SURFACE_PARAMS.values()]
    params += [name for name, _scale, _offset in un.LEVEL_PARAMS.values()]
    params.append(un.RH_PARAM)
    orography = un.SURFACE_PARAMS["elevation"][0]
    if orography not in params:
        params.append(orography)
    for param in params:
        make_file(_archive_path(root, param), param, 0)
    return root


def test_file_url_names_the_archive_object() -> None:
    """The URL carries prefix, run, valid time, lead and parameter name."""
    url = un.file_url(RUN, VALID, "temperature_at_screen_level")
    assert url.endswith(
        "/uk-deterministic-2km/20260710T0500Z/"
        "20260710T1200Z-PT0007H00M-temperature_at_screen_level.nc"
    )


def test_run_candidates_are_newest_first_and_bounded() -> None:
    """Candidates start at 07:00, never exceed +54 h and never run into the future."""
    runs = un.run_candidates(VALID, NOW)
    assert runs
    assert runs[0] == datetime.datetime(2026, 7, 10, 7, 0, tzinfo=UTC)
    assert all(runs[i] > runs[i + 1] for i in range(len(runs) - 1))
    assert RUN in runs
    assert all(run <= NOW - datetime.timedelta(hours=2) for run in runs)
    for run in runs:
        lead = (VALID - run).total_seconds() / 3600.0
        assert 1.0 <= lead <= 54.0

    assert un.run_candidates(NOW + datetime.timedelta(hours=80), NOW) == []


def test_pressure_on_heights_isothermal() -> None:
    """An isothermal profile follows the hypsometric equation."""
    heights = np.array([100.0, 1000.0])
    result = un.pressure_on_heights(
        np.array(1000.0), np.array(15.0), np.full(2, 15.0), heights
    )
    expected = 1000.0 * np.exp(-9.80665 * heights / (287.05 * 288.15))
    assert result.shape == (2,)
    assert np.allclose(result, expected, atol=0.01)


def test_rh_on_heights_interpolates_and_clamps() -> None:
    """Relative humidity is linear in pressure and clamped outside the range."""
    plev = np.array([1000.0, 900.0, 800.0])
    targets = np.array([1050.0, 950.0, 850.0, 700.0])
    expected = np.array([80.0, 70.0, 40.0, 20.0])

    flat = un.rh_on_heights(np.array([80.0, 60.0, 20.0]), plev, targets)
    assert flat.shape == (4,)
    assert np.allclose(flat, expected, atol=1e-6)

    values = np.tile(np.array([80.0, 60.0, 20.0]), (2, 3, 1))
    pressures = np.tile(targets, (2, 3, 1))
    leading = un.rh_on_heights(values, plev, pressures)
    assert leading.shape == (2, 3, 4)
    assert np.allclose(leading, expected, atol=1e-6)


def test_regrid_reproduces_coordinate_planes() -> None:
    """Bilinear regridding reproduces the projected coordinates of the targets."""
    transformer = pyproj.Transformer.from_crs("EPSG:4326", un.PROJ, always_xy=True)
    centre_x, centre_y = transformer.transform(0.12, 52.2)
    xw = centre_x + 2000.0 * np.arange(-30, 30, dtype=np.float64)
    yw = centre_y + 2000.0 * np.arange(-28, 28, dtype=np.float64)
    lats = np.linspace(52.3, 52.1, 5)
    lons = np.linspace(0.0, 0.25, 7)
    x_target, y_target = _project(lons, lats)

    field_x = np.broadcast_to(xw, (yw.size, xw.size))
    out_x = un.regrid(field_x, xw, yw, lats, lons)
    assert out_x.shape == (lats.size, lons.size)
    assert np.max(np.abs(out_x - x_target)) <= 1.0

    field_y = np.broadcast_to(yw[:, None], (yw.size, xw.size))
    out_y = un.regrid(field_y, xw, yw, lats, lons)
    assert out_y.shape == (lats.size, lons.size)
    assert np.max(np.abs(out_y - y_target)) <= 1.0


def test_fetch_ukv_end_to_end(archive: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """One available valid time is fetched, converted and stacked correctly."""
    result = un.fetch_ukv(
        STAMPS,
        DOMAIN,
        tmp_path / "cache",
        now_utc=NOW,
        opener=LocalOpener(archive),
        log=lambda _message: None,
    )
    assert isinstance(result, dict)
    assert result["times"] == ["2026-07-10T12:00"]
    assert result["runs"] == ["2026-07-10T05:00"]
    assert result["model"] == "ukv_native"

    n = un.GRID_N
    lats = result["lats"]
    lons = result["lons"]
    assert lats.shape == (n,)
    assert lons.shape == (n,)
    assert np.all(np.diff(lats) < 0)
    assert np.all(np.diff(lons) > 0)

    expected_surface = {
        "temperature_2m": 15.0,
        "dew_point_2m": 10.0,
        "surface_pressure": 1010.0,
        "heat_flux_up": 150.0,
        "cloud_cover_low": 25.0,
        "cloud_cover_mid": 50.0,
        "cloud_cover_high": 75.0,
        "cloud_cover": 100.0,
        "precipitation": 2.0,
    }
    for key, value in expected_surface.items():
        field = result[key]
        assert field.shape == (1, n, n)
        assert np.allclose(field, value, atol=1e-3)

    elevation = result["elevation"]
    assert elevation.shape == (n, n)
    assert np.all(np.diff(elevation, axis=1) > 0)

    heights = np.asarray(result["heights"], dtype=np.float64)
    low_levels = np.asarray(
        [height for height in TEST_HEIGHTS if height <= un.MAX_HEIGHT_M],
        dtype=np.float64,
    )
    assert heights.size >= low_levels.size
    assert np.allclose(heights[: low_levels.size], low_levels)
    n_levels = heights.size

    for key in un.LEVEL_KEYS:
        assert result[key].shape == (1, n, n, n_levels)

    expected_temperature = 15.0 - 0.0065 * heights
    assert np.allclose(result["temperature"], expected_temperature, atol=1e-3)
    assert np.allclose(result["wind_direction"], 270.0, atol=0.01)

    above_ground = result["geopotential_height"] - elevation[..., None]
    assert np.allclose(above_ground, heights, atol=0.01)

    pressure = result["pressure"]
    assert np.all(np.diff(pressure, axis=-1) < 0)
    assert np.allclose(pressure[..., 0], 1010.0, atol=1.0)

    humidity = result["relative_humidity"]
    assert np.allclose(humidity[..., 0], 80.0, atol=0.5)
    assert np.allclose(humidity[..., -1], 20.0, atol=0.5)

    direction = result["wind_direction_10m"]
    assert direction.shape == (1, n, n)
    assert np.all((direction >= 349.0) | (direction <= 11.0))
    assert not np.any(np.abs(direction - 180.0) < 60.0)


def test_fetch_ukv_uses_the_cache(archive: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """A cached valid time is returned without touching the archive again."""
    cache_dir = tmp_path / "cache"
    first = un.fetch_ukv(
        STAMPS,
        DOMAIN,
        cache_dir,
        now_utc=NOW,
        opener=LocalOpener(archive),
        log=lambda _message: None,
    )
    assert first is not None

    # The cache is keyed by run, valid time and domain only; with an earlier
    # ``now`` the cached run is the newest candidate, so nothing may be read.
    opener = LocalOpener(archive)
    second = un.fetch_ukv(
        STAMPS,
        DOMAIN,
        cache_dir,
        now_utc=NOW - datetime.timedelta(hours=2),
        opener=opener,
        log=lambda _message: None,
    )
    assert second is not None
    assert opener.calls == 0
    assert np.array_equal(second["temperature_2m"], first["temperature_2m"])


def test_fetch_ukv_missing_file_returns_none(
    archive: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """An incomplete run yields ``None`` instead of a partial forecast."""
    _archive_path(archive, un.SURFACE_PARAMS["heat_flux_up"][0]).unlink()
    result = un.fetch_ukv(
        STAMPS,
        DOMAIN,
        tmp_path / "cache",
        now_utc=NOW,
        opener=LocalOpener(archive),
        log=lambda _message: None,
    )
    assert result is None
