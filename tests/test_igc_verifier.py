"""Unit tests for :mod:`soaring_engine.igc_verifier`.

The tests build a deterministic synthetic Cambridge soaring flight, parse it,
detect the circling climbs, and verify a mock forecast against the detections.
"""

from __future__ import annotations

import json
import math

import pytest

from soaring_engine.igc_verifier import (
    extract_thermals,
    generate_synthetic_cambridge_igc_flight,
    parse_igc_text,
    verify_forecast_against_thermals,
)


FLIGHT_DATE = "2026-06-15"
START_HOUR_UTC = 12

# Drift wind injected by the synthetic flight generator (wind FROM 285 deg).
TRUE_DRIFT_DIR_DEG = 285.0
TRUE_DRIFT_SPD_KT = 16.0

# Mock forecast used by the verification test.
MOCK_FORECAST = {
    "wstar_fpm": 360.0,
    "hglider_ft": 3950.0,
    "blwind_kt": 16.0,
}


def _circular_diff_deg(a: float, b: float) -> float:
    """Absolute angular difference between two bearings, in [0, 180] degrees."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.fixture(scope="module")
def igc_text() -> str:
    """Deterministic synthetic IGC text for the Cambridge flight."""
    return generate_synthetic_cambridge_igc_flight(FLIGHT_DATE, START_HOUR_UTC)


@pytest.fixture(scope="module")
def parsed(igc_text: str) -> dict:
    """Parsed IGC metadata and fixes for the synthetic flight."""
    return parse_igc_text(igc_text)


@pytest.fixture(scope="module")
def thermals(parsed: dict) -> list:
    """Thermal climbs detected from the parsed synthetic flight."""
    return extract_thermals(parsed["fixes"])


def test_parse_synthetic_cambridge_igc(igc_text: str, parsed: dict) -> None:
    """The synthetic log parses to the expected date and a Cambridge-area fix set."""
    assert isinstance(igc_text, str)
    assert igc_text.startswith("ACAM001")

    assert parsed["date"] == "2026-06-15"
    assert parsed["pilot"]
    assert parsed["glider"]

    fixes = parsed["fixes"]
    assert len(fixes) > 400

    lats = [fix.lat for fix in fixes]
    lons = [fix.lon for fix in fixes]
    assert all(51.8 <= lat <= 52.6 for lat in lats)
    assert all(-0.5 <= lon <= 0.6 for lon in lons)

    timestamps = [fix.timestamp_s for fix in fixes]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)

    assert all(fix.alt_gnss_m > 0.0 for fix in fixes)
    assert all(
        abs(fix.alt_gnss_m - fix.alt_press_m) < 1e-9 for fix in fixes
    )


def test_extract_thermals_recovers_climbs_and_drift(thermals: list) -> None:
    """Every detected climb is a genuine climb drifting with the 285 deg wind."""
    assert len(thermals) >= 3

    for thermal in thermals:
        assert thermal.duration_s > 0
        assert thermal.end_s > thermal.start_s

        assert thermal.avg_climb_fpm > 150.0
        assert thermal.peak_20s_climb_fpm >= thermal.avg_climb_fpm
        assert thermal.top_alt_ft > thermal.base_alt_ft + 250.0

        assert 51.8 <= thermal.lat <= 52.6
        assert -0.5 <= thermal.lon <= 0.6

        assert _circular_diff_deg(thermal.drift_dir_deg, TRUE_DRIFT_DIR_DEG) < 25.0
        assert 10.0 <= thermal.drift_spd_kt <= 22.0

        assert math.isfinite(thermal.avg_climb_ms)
        assert math.isfinite(thermal.drift_spd_kt)


def test_verify_forecast_against_thermals(thermals: list) -> None:
    """Forecast verification aggregates finite, JSON-serialisable error metrics."""
    calls: list[tuple[float, float, int]] = []

    def forecast_lookup_fn(lat: float, lon: float, timestamp_s: int) -> dict:
        calls.append((float(lat), float(lon), int(timestamp_s)))
        return dict(MOCK_FORECAST)

    res = verify_forecast_against_thermals(thermals, forecast_lookup_fn)

    assert res["n_thermals"] == len(thermals)
    assert len(calls) == len(thermals)
    assert len(res["thermals"]) == len(thermals)

    assert math.isfinite(res["climb_mae_fpm"])
    assert math.isfinite(res["climb_bias_fpm"])
    assert math.isfinite(res["ceiling_mae_ft"])
    assert math.isfinite(res["wind_mae_kt"])

    assert res["climb_mae_fpm"] < 120.0
    assert res["ceiling_mae_ft"] < 900.0
    assert res["wind_mae_kt"] < 6.0

    payload = json.dumps(res)
    assert isinstance(payload, str)
    assert json.loads(payload)["n_thermals"] == len(thermals)
