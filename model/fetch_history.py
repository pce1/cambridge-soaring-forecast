"""Download real airport observations and genuine day-ahead forecasts for calibration.

Observations: Iowa Environmental Mesonet METAR archive.
Forecasts: Open-Meteo previous-runs API, *_previous_day1 = value issued ~24 h before it was valid.
Existing cache files are kept; delete one to refresh it.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

CACHE = Path(__file__).parent / "cache"
START, END = "2024-02-01", "2026-12-20"
STATIONS = {
    "EGSS": (51.885, 0.235), "EGSC": (52.205, 0.175), "EGUN": (52.3619, 0.4864),
    "EGGW": (51.8747, -0.3683), "EGUL": (52.4093, 0.561),
}
MODELS = ["ukmo_seamless", "icon_seamless", "gfs_seamless", "ecmwf_ifs025", "meteofrance_seamless"]
VARS = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "cloud_cover_low", "shortwave_radiation"]


def fetch_obs():
    # One request at a time: the archive throttles parallel clients and then returns empty files.
    for icao in STATIONS:
        out = CACHE / f"obs_{icao}.csv"
        if out.exists():
            continue
        y0, m0, d0 = START.split("-")
        y1, m1, d1 = END.split("-")
        r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params={
            "station": icao, "data": ["tmpc", "dwpc", "sknt", "drct", "skyc1", "skyl1"],
            "year1": y0, "month1": m0, "day1": d0, "year2": y1, "month2": m1, "day2": d1,
            "tz": "Etc/UTC", "format": "onlycomma", "latlon": "no", "missing": "empty",
            "trace": "empty", "report_type": [3, 4]}, timeout=60)
        rows = r.text.count("\n") - 1
        print("obs", icao, r.status_code, rows, "rows", flush=True)
        if r.ok and rows > 100:
            out.write_text(r.text, encoding="utf-8")
        time.sleep(3)


def fetch_forecast_chunk(job):
    icao, start, end = job
    out = CACHE / f"fcst_{icao}_{start}.json"
    if out.exists():
        return
    lat, lon = STATIONS[icao]
    for attempt in range(4):
        try:
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", params={
                "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
                "models": ",".join(MODELS), "wind_speed_unit": "kn",
                "hourly": ",".join(f"{v}_previous_day1" for v in VARS)}, timeout=60)
        except requests.RequestException as e:
            print("fcst", icao, start, "retry:", type(e).__name__, flush=True)
            time.sleep(4)
            continue
        print("fcst", icao, start, r.status_code, len(r.content) // 1024, "KB", flush=True)
        if r.ok:
            out.write_text(json.dumps(r.json()["hourly"]), encoding="utf-8")
            return
        time.sleep(20 if r.status_code == 429 else 4)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    chunks = [("2024-02-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", END)]
    jobs = [(icao, a, b) for icao in STATIONS for a, b in chunks]
    with ThreadPoolExecutor(4) as ex:
        obs = ex.submit(fetch_obs)
        list(ex.map(fetch_forecast_chunk, jobs))
        obs.result()
