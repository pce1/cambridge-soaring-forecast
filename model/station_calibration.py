"""Does calibration against real airport readings beat the raw models, 24 h ahead?

Train: Aug 2024 (first archived Met Office runs) - Nov 2025. Test: Dec 2025 - Dec 2026, never used for fitting or model choice.
Daylight hours only (08-18 UTC). Cloudbase is scored on real reported cloud, Apr-Sep, 10-17 UTC.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from fetch_history import CACHE, MODELS, STATIONS

VAL_START, TEST_START = "2025-06-01", "2025-12-01"
OBS = {"temperature_2m": "tmpc", "dew_point_2m": "dwpc", "wind_speed_10m": "sknt"}
# The archive holds no low cloud at all, and Meteo-France wind only from mid 2026
VARS = ["temperature_2m", "dew_point_2m", "wind_speed_10m", "shortwave_radiation"]
AVAILABLE = {v: [m for m in MODELS if (v, m) != ("wind_speed_10m", "meteofrance_seamless")] for v in VARS}
NAMES = {"temperature_2m": "Temperature C", "dew_point_2m": "Dew point C", "wind_speed_10m": "Wind kt"}


def load():
    frames = []
    for icao in STATIONS:
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(CACHE.glob(f"fcst_{icao}_*.json"))]
        f = pd.concat([pd.DataFrame(p, dtype=object) for p in parts])
        f.index = pd.to_datetime(f.pop("time"))
        f.columns = [c.replace("_previous_day1", "") for c in f.columns]
        o = pd.read_csv(CACHE / f"obs_{icao}.csv")
        o["valid"] = pd.to_datetime(o["valid"])
        # Report closest to each hour, within 15 minutes
        o["hour"] = o["valid"].dt.round("h")
        o["gap"] = (o["valid"] - o["hour"]).abs()
        o = o[o["gap"] <= pd.Timedelta("15min")].sort_values("gap").drop_duplicates("hour").set_index("hour")
        d = f.join(o[["tmpc", "dwpc", "sknt", "skyc1", "skyl1"]], how="inner")
        d["station"] = icao
        frames.append(d)
    d = pd.concat(frames).sort_index()
    d = d[(d.index.hour >= 8) & (d.index.hour <= 18)]
    # Drop impossible readings (keying errors), not merely unusual ones
    d.loc[~d["tmpc"].between(-20, 42), "tmpc"] = np.nan
    d.loc[d["dwpc"] > d["tmpc"] + 0.6, "dwpc"] = np.nan
    d.loc[~d["sknt"].between(0, 80), "sknt"] = np.nan
    return d


def features(d):
    x = d[[f"{v}_{m}" for v in VARS for m in AVAILABLE[v]]].astype(float).copy()
    for v in VARS:
        cols = x[[f"{v}_{m}" for m in AVAILABLE[v]]]
        x[f"{v}_mean"], x[f"{v}_spread"] = cols.mean(axis=1), cols.std(axis=1)
    doy, hr = d.index.dayofyear.to_numpy(), d.index.hour.to_numpy()
    x["sin_doy"], x["cos_doy"], x["hour"] = np.sin(2*np.pi*doy/365.25), np.cos(2*np.pi*doy/365.25), hr
    for s in STATIONS:
        x[f"st_{s}"] = (d["station"] == s).astype(float).to_numpy()
    return x


def fit_predict(kind, xtr, ytr, xte, base):
    """Predict the error of the plain model average, then remove it."""
    resid = ytr - xtr[base]
    if kind == "ridge":
        med, sd = xtr.median(), xtr.std().replace(0, 1).fillna(1)
        z = lambda x: ((x.fillna(med) - med) / sd).fillna(0)
        return xte[base] + Ridge(alpha=50).fit(z(xtr), resid).predict(z(xte))
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=250, learning_rate=0.05,
                                      max_leaf_nodes=15, min_samples_leaf=200, random_state=0)
    return xte[base] + m.fit(xtr, resid).predict(xte)


def gain_ci(err_a, err_b, days, n=1000):
    """95% interval for % MAE reduction of b vs a, resampling whole days (hours are correlated)."""
    g = pd.DataFrame({"a": err_a, "b": err_b, "n": 1}).groupby(days).sum().to_numpy()
    idx = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    s = g[idx].sum(axis=1)
    return np.percentile(100 * (1 - s[:, 1] / s[:, 0]), [2.5, 97.5])


def main():
    d = load()
    x = features(d)
    out, pred = [], {}
    is_test, is_val = d.index >= TEST_START, (d.index >= VAL_START) & (d.index < TEST_START)
    for v, ob in OBS.items():
        base, y = f"{v}_mean", d[ob]
        ok = (y.notna() & x[[f"{v}_{m}" for m in AVAILABLE[v]]].notna().all(axis=1)).to_numpy()
        fit, val = ok & (d.index < VAL_START), ok & is_val
        val_mae = {k: (fit_predict(k, x[fit], y[fit], x[val], base) - y[val]).abs().mean() for k in ("ridge", "trees")}
        kind = min(val_mae, key=val_mae.get)
        tr, te = ok & ~is_test, ok & is_test
        p = fit_predict(kind, x[tr], y[tr], x[te], base)
        pred[v] = p.to_numpy(), te
        singles = {m: (x.loc[te, f"{v}_{m}"] - y[te]).abs().mean() for m in AVAILABLE[v]}
        e_mean, e_cal = (x.loc[te, base] - y[te]).abs().to_numpy(), (p - y[te]).abs().to_numpy()
        e_uk = (x.loc[te, f"{v}_ukmo_seamless"] - y[te]).abs().to_numpy()
        days = d.index[te].date
        out.append({"variable": NAMES[v], "method": kind, "n": int(te.sum()), **{k.split("_")[0]: round(e, 3) for k, e in singles.items()},
                    "average": round(e_mean.mean(), 3), "calibrated": round(e_cal.mean(), 3),
                    "vs_ukmo_pct": [round(c, 1) for c in (100*(1-e_cal.mean()/e_uk.mean()), *gain_ci(e_uk, e_cal, days))],
                    "vs_average_pct": [round(c, 1) for c in (100*(1-e_cal.mean()/e_mean.mean()), *gain_ci(e_mean, e_cal, days))]})

    # Convective cloudbase: 400 ft per degree of temperature/dew point gap, against reported cloud height
    tp, dp = pd.Series(np.nan, d.reset_index().index), pd.Series(np.nan, d.reset_index().index)
    tp[pred["temperature_2m"][1]], dp[pred["dew_point_2m"][1]] = pred["temperature_2m"][0], pred["dew_point_2m"][0]
    sel = (is_test & d.index.month.isin(range(4, 10)) & (d.index.hour >= 10) & (d.index.hour <= 17)
           & d["skyc1"].isin(["FEW", "SCT", "BKN"]).to_numpy() & d["skyl1"].between(1500, 7000).to_numpy()
           & tp.notna().to_numpy() & dp.notna().to_numpy())
    y = d["skyl1"].to_numpy()[sel]
    lcl = lambda t, td: 400 * np.clip(t - td, 0, None)
    cands = {"ukmo": lcl(x["temperature_2m_ukmo_seamless"], x["dew_point_2m_ukmo_seamless"]).to_numpy()[sel],
             "average": lcl(x["temperature_2m_mean"], x["dew_point_2m_mean"]).to_numpy()[sel],
             "calibrated": lcl(tp, dp).to_numpy()[sel],
             "measured_T_Td": lcl(d["tmpc"], d["dwpc"]).to_numpy()[sel]}
    base = {k: {"mae_ft": round(float(np.nanmean(abs(c - y)))), "bias_ft": round(float(np.nanmean(c - y)))} for k, c in cands.items()}
    ci = gain_ci(abs(cands["ukmo"] - y), abs(cands["calibrated"] - y), d.index[sel].date)
    result = {"lead": "24 h ahead", "test_period": [TEST_START, str(d.index.max().date())], "stations": list(STATIONS),
              "variables": out, "summer_cloudbase": {"n": int(sel.sum()), "median_observed_ft": float(np.median(y)), **base,
                                                       "calibrated_vs_ukmo_pct_ci": [round(c, 1) for c in ci]}}
    Path(__file__).with_name("station_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
