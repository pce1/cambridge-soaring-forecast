from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from soaring_engine.metar_scorecard import (
    METAR_STATIONS,
    MetarObs,
    circular_angle_diff_deg,
    extract_gpu_station_forecasts,
    lonlat_to_rasp_uk2_ij,
    parse_metar_json,
    parse_rasp_grid_text,
    sample_bilinear,
    sample_bilinear_circular_deg,
    update_and_score_scorecard,
)


def _metar_item(
    icao: str,
    report_time: str,
    *,
    clouds: list[dict[str, Any]] | None = None,
    raw_ob: str = "",
    wdir: str | int | float = 10,
    wspd: float = 8,
    elev: float | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "icaoId": icao,
        "reportTime": report_time,
        "temp": 5,
        "dewp": 2,
        "wspd": wspd,
        "wdir": wdir,
        "clouds": clouds or [],
        "rawOb": raw_ob,
    }
    if elev is not None:
        item["elev"] = elev
    return item


def _observation(
    icao: str,
    date: str,
    hour: str,
    *,
    temp_c: float = 10.0,
    dewp_c: float = 5.0,
    wind10_kt: float = 10.0,
    wind10_dir_deg: float = 350.0,
    cloudbase_msl_ft: float = 1000.0,
) -> MetarObs:
    return MetarObs(
        icao=icao,
        date=date,
        hour=hour,
        obs_utc=f"{date}T{hour[:2]}:00:00Z",
        offset_min=0.0,
        temp_c=temp_c,
        dewp_c=dewp_c,
        wind10_kt=wind10_kt,
        wind10_dir_deg=wind10_dir_deg,
        cloudbase_agl_ft=900.0,
        cloudbase_msl_ft=cloudbase_msl_ft,
        raw_ob="SYNTHETIC METAR",
    )


def _observations_for_date(date: str) -> dict[tuple[str, str, str], MetarObs]:
    return {
        (station["icao"], date, hour): _observation(station["icao"], date, hour)
        for hour in ("1200", "1300")
        for station in METAR_STATIONS
    }


def _timeline_entry(date: str, hour: str) -> dict[str, Any]:
    return {
        "date": date,
        "hour": hour,
        "temp": 11.0,
        "dewpt": 4.0,
        "wind10_kt": 12.0,
        "wind10_dir": 10.0,
        "cubase": 1100.0,
    }


def _forecast_meta(
    dates: list[str],
    generated_utc: str,
) -> dict[str, Any]:
    hours = ["1200", "1300"]
    sites: list[dict[str, Any]] = []

    for icao in ("EGSC", "EGUN", "EGUL"):
        sites.append(
            {
                "code": icao,
                "lat": next(
                    station["lat"] for station in METAR_STATIONS if station["icao"] == icao
                ),
                "lon": next(
                    station["lon"] for station in METAR_STATIONS if station["icao"] == icao
                ),
                "elev_m": 106.0,
                "timeline": {
                    date: {hour: _timeline_entry(date, hour) for hour in hours}
                    for date in dates
                },
            }
        )

    fallback_sites = {
        "EGSS": {"code": "SYN_EGSS", "lat": 51.8850, "lon": 0.2350, "elev_m": 106.0},
        "EGGW": {"code": "SYN_EGGW", "lat": 51.8747, "lon": -0.3683, "elev_m": 159.0},
    }
    for icao, fallback in fallback_sites.items():
        sites.append(
            {
                **fallback,
                "timeline": {
                    date: {hour: _timeline_entry(date, hour) for hour in hours}
                    for date in dates
                },
            }
        )

    return {
        "dates": dates,
        "hours": hours,
        "generated_utc": generated_utc,
        "sites": sites,
    }


def _rasp_record(
    gpu_record: dict[str, Any],
    *,
    issued_utc: str,
) -> dict[str, Any]:
    return {
        "source": "rasp_uk2",
        "lead_tag": gpu_record["lead_tag"],
        "issued_utc": issued_utc,
        "is_post_issue": gpu_record["is_post_issue"],
        "date": gpu_record["date"],
        "hour": gpu_record["hour"],
        "icao": gpu_record["icao"],
        "temp_c": 9.0,
        "dewp_c": 6.0,
        "wind10_kt": 8.0,
        "wind10_dir_deg": 340.0,
        "cloudbase_msl_ft": 900.0,
    }


def _mean_signed_direction_bias(
    scorecard: dict[str, Any],
    source: str,
) -> float:
    forecasts = scorecard["forecasts"]
    observations = scorecard["observations"]
    errors: list[float] = []

    for record in forecasts.values():
        if (
            record["source"] != source
            or record["lead_tag"] != "D+1"
            or record["date"] != "2026-12-22"
        ):
            continue
        observation = observations.get(
            f"{record['date']}|{record['hour']}|{record['icao']}"
        )
        if observation is not None:
            errors.append(
                circular_angle_diff_deg(
                    float(record["wind10_dir_deg"]),
                    float(observation["wind10_dir_deg"]),
                )
            )

    assert errors
    return sum(errors) / len(errors)


def _assert_expected_metrics(
    metrics: dict[str, Any],
    *,
    n: int,
    temp_error: float,
    dewp_error: float,
    wind_speed_error: float,
    wind_direction_error: float,
    cloudbase_error: float,
) -> None:
    assert metrics["n_matched_hours"] == n
    assert metrics["n_post_issue"] == n
    assert metrics["n_temp"] == n
    assert metrics["n_dewp"] == n
    assert metrics["n_wind10_spd"] == n
    assert metrics["n_wind10_dir"] == n
    assert metrics["n_cloudbase"] == n

    assert metrics["temp_mae_c"] == pytest.approx(abs(temp_error), abs=0.01)
    assert metrics["temp_bias_c"] == pytest.approx(temp_error, abs=0.01)
    assert metrics["dewp_mae_c"] == pytest.approx(abs(dewp_error), abs=0.01)
    assert metrics["dewp_bias_c"] == pytest.approx(dewp_error, abs=0.01)
    assert metrics["wind10_spd_mae_kt"] == pytest.approx(
        abs(wind_speed_error), abs=0.01
    )
    assert metrics["wind10_spd_bias_kt"] == pytest.approx(
        wind_speed_error, abs=0.01
    )
    assert metrics["wind10_dir_mae_deg"] == pytest.approx(
        abs(wind_direction_error), abs=0.1
    )
    assert metrics["cloudbase_mae_ft"] == pytest.approx(
        abs(cloudbase_error), abs=0.1
    )
    assert metrics["cloudbase_bias_ft"] == pytest.approx(
        cloudbase_error, abs=0.1
    )


def test_circular_angle_and_metar_parsing() -> None:
    assert circular_angle_diff_deg(355.0, 5.0) == pytest.approx(-10.0)
    assert circular_angle_diff_deg(10.0, 350.0) == pytest.approx(20.0)

    items = [
        _metar_item(
            "EGSC",
            "2026-12-21T12:20:00Z",
            raw_ob="EGSC 1220Z VRB03KT CAVOK",
            wdir="VRB",
            wspd=7,
        ),
        _metar_item(
            "EGSC",
            "2026-12-21T11:50:00Z",
            raw_ob="EGSC 1150Z 35008KT CAVOK",
            wdir=350,
            wspd=8,
        ),
        _metar_item(
            "EGGW",
            "2026-12-21T12:05:00Z",
            clouds=[{"cover": "SCT", "base": 1400}],
            raw_ob="EGGW 1205Z 27010KT SCT014",
            wdir="VRB",
            wspd=10,
            elev=159,
        ),
        _metar_item(
            "EGUN",
            "2026-12-21T12:10:00Z",
            raw_ob="EGUN 1210Z 18005KT CAVOK",
            wdir=180,
            wspd=5,
        ),
        _metar_item(
            "EGUL",
            "2026-12-21T12:15:00Z",
            clouds=[{"cover": "FEW", "base": 22000}],
            raw_ob="EGUL 1215Z 19004KT FEW220",
            wdir=190,
            wspd=4,
        ),
    ]

    observations = parse_metar_json(items)

    egsc = observations[("EGSC", "2026-12-21", "1200")]
    assert egsc.obs_utc == "2026-12-21T11:50:00Z"
    assert egsc.offset_min == pytest.approx(10.0)
    assert egsc.raw_ob == "EGSC 1150Z 35008KT CAVOK"

    eggw = observations[("EGGW", "2026-12-21", "1200")]
    assert eggw.cloudbase_agl_ft == pytest.approx(1400.0)
    assert eggw.cloudbase_msl_ft == pytest.approx(
        1400.0 + 159.0 * 3.28084,
        abs=0.2,
    )
    assert eggw.wind10_dir_deg is None
    assert eggw.wind10_kt == pytest.approx(10.0)

    assert observations[("EGUN", "2026-12-21", "1200")].cloudbase_msl_ft is None
    assert observations[("EGUL", "2026-12-21", "1200")].cloudbase_msl_ft is None
    assert observations[("EGUL", "2026-12-21", "1200")].cloudbase_agl_ft is None


def test_rasp_projection_and_ascii_parser() -> None:
    row, col = lonlat_to_rasp_uk2_ij(54.3988, -3.3901)
    assert row == pytest.approx(242.5, abs=1e-3)
    assert col == pytest.approx(152.5, abs=1e-3)

    for station in METAR_STATIONS:
        station_row, station_col = lonlat_to_rasp_uk2_ij(
            float(station["lat"]), float(station["lon"])
        )
        assert 60.0 <= station_row <= 127.0
        assert 198.0 <= station_col <= 265.0

    rasp_text = """Day= 2026 12 21 MON
Mult= 10
100 200
999999 400
"""
    iso_date, grid = parse_rasp_grid_text(rasp_text)
    assert iso_date == "2026-12-21"
    assert grid.shape == (2, 2)
    assert grid[0, 0] == pytest.approx(10.0)
    assert grid[0, 1] == pytest.approx(20.0)
    assert grid[1, 1] == pytest.approx(40.0)
    assert np.isnan(grid[1, 0])

    directional_grid = np.array(
        [[350.0, 10.0], [350.0, 10.0]],
        dtype=np.float64,
    )
    ordinary_sample = sample_bilinear(directional_grid, 0.5, 0.5)
    circular_sample = sample_bilinear_circular_deg(directional_grid, 0.5, 0.5)

    assert ordinary_sample == pytest.approx(180.0)
    assert circular_sample is not None
    assert min(circular_sample, 360.0 - circular_sample) == pytest.approx(0.0, abs=1e-9)


def test_extract_gpu_forecasts_and_persistent_d0_d1_scorecard(
    tmp_path: Path,
) -> None:
    day1_meta = _forecast_meta(
        ["2026-12-21", "2026-12-22"],
        "2026-12-21T08:00:00Z",
    )
    day1_meta_path = tmp_path / "forecast_meta.json"
    day1_meta_path.write_text(json.dumps(day1_meta), encoding="utf-8")

    gpu_day1 = extract_gpu_station_forecasts(day1_meta)
    assert len(gpu_day1) == 5 * 2 * 2
    assert {record["icao"] for record in gpu_day1} == {
        station["icao"] for station in METAR_STATIONS
    }
    assert {record["lead_tag"] for record in gpu_day1} == {"D+0", "D+1"}
    assert {
        record["date"] for record in gpu_day1 if record["lead_tag"] == "D+0"
    } == {"2026-12-21"}
    assert {
        record["date"] for record in gpu_day1 if record["lead_tag"] == "D+1"
    } == {"2026-12-22"}

    for icao in ("EGSS", "EGGW"):
        fallback_record = next(
            record
            for record in gpu_day1
            if record["icao"] == icao and record["lead_tag"] == "D+1"
        )
        assert fallback_record["temp_c"] == pytest.approx(11.0)
        assert fallback_record["dewp_c"] == pytest.approx(4.0)
        assert fallback_record["wind10_kt"] == pytest.approx(12.0)
        assert fallback_record["wind10_dir_deg"] == pytest.approx(10.0)
        assert fallback_record["cloudbase_msl_ft"] == pytest.approx(1100.0)

    rasp_day1 = [
        _rasp_record(record, issued_utc="2026-12-21T08:00:00Z")
        for record in gpu_day1
        if record["lead_tag"] == "D+0"
    ]
    rasp_day1_d1 = [
        _rasp_record(record, issued_utc="2026-12-21T08:00:00Z")
        for record in gpu_day1
        if record["lead_tag"] == "D+1"
        and not (
            record["date"] == "2026-12-22"
            and record["hour"] == "1300"
            and record["icao"] == "EGUL"
        )
    ]
    rasp_day1.extend(rasp_day1_d1)
    assert len(rasp_day1_d1) == 9

    scorecard_path = tmp_path / "metar_scorecard.json"
    day1_scorecard = update_and_score_scorecard(
        scorecard_path,
        gpu_day1,
        rasp_day1,
        _observations_for_date("2026-12-21"),
    )
    assert scorecard_path.exists()
    assert day1_scorecard["total_archived_forecasts"] == len(gpu_day1) + len(
        rasp_day1
    )
    assert day1_scorecard["total_archived_observations"] == 10

    day2_meta = copy.deepcopy(day1_meta)
    day2_meta["dates"] = ["2026-12-22", "2026-12-23"]
    day2_meta["generated_utc"] = "2026-12-22T09:00:00Z"
    day2_meta_path = tmp_path / "forecast_meta_day2.json"
    day2_meta_path.write_text(json.dumps(day2_meta), encoding="utf-8")

    gpu_day2 = extract_gpu_station_forecasts(day2_meta)
    day2_d0 = [record for record in gpu_day2 if record["lead_tag"] == "D+0"]
    assert day2_d0
    assert {record["date"] for record in day2_d0} == {"2026-12-22"}
    assert {record["issued_utc"] for record in day2_d0} == {
        "2026-12-22T09:00:00Z"
    }

    rasp_day2 = [
        _rasp_record(record, issued_utc="2026-12-22T09:00:00Z")
        for record in day2_d0
    ]
    scorecard = update_and_score_scorecard(
        scorecard_path,
        gpu_day2,
        rasp_day2,
        _observations_for_date("2026-12-22"),
    )

    preserved_key = "gpu_150m|D+1|2026-12-22|1200|EGSC"
    preserved = scorecard["forecasts"][preserved_key]
    assert preserved["issued_utc"] == "2026-12-21T08:00:00Z"
    assert preserved["temp_c"] == pytest.approx(11.0)
    assert preserved["dewp_c"] == pytest.approx(4.0)
    assert preserved["wind10_kt"] == pytest.approx(12.0)
    assert preserved["wind10_dir_deg"] == pytest.approx(10.0)
    assert preserved["cloudbase_msl_ft"] == pytest.approx(1100.0)

    gpu_d1 = scorecard["by_source_and_lead"]["gpu_150m"]["D+1"]
    rasp_d1 = scorecard["by_source_and_lead"]["rasp_uk2"]["D+1"]
    _assert_expected_metrics(
        gpu_d1,
        n=10,
        temp_error=1.0,
        dewp_error=-1.0,
        wind_speed_error=2.0,
        wind_direction_error=20.0,
        cloudbase_error=100.0,
    )
    _assert_expected_metrics(
        rasp_d1,
        n=9,
        temp_error=-1.0,
        dewp_error=1.0,
        wind_speed_error=-2.0,
        wind_direction_error=-10.0,
        cloudbase_error=-100.0,
    )

    head_gpu_d1 = scorecard["head_to_head"]["D+1"]["gpu_150m"]
    head_rasp_d1 = scorecard["head_to_head"]["D+1"]["rasp_uk2"]
    assert head_gpu_d1["n_matched_hours"] == 9
    assert head_rasp_d1["n_matched_hours"] == 9

    _assert_expected_metrics(
        head_gpu_d1,
        n=9,
        temp_error=1.0,
        dewp_error=-1.0,
        wind_speed_error=2.0,
        wind_direction_error=20.0,
        cloudbase_error=100.0,
    )
    _assert_expected_metrics(
        head_rasp_d1,
        n=9,
        temp_error=-1.0,
        dewp_error=1.0,
        wind_speed_error=-2.0,
        wind_direction_error=-10.0,
        cloudbase_error=-100.0,
    )

    assert _mean_signed_direction_bias(scorecard, "gpu_150m") == pytest.approx(
        20.0, abs=0.1
    )
    assert _mean_signed_direction_bias(scorecard, "rasp_uk2") == pytest.approx(
        -10.0, abs=0.1
    )
