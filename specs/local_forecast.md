# Spec: local forecast builder (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `soaring_engine/local_forecast.py`. Code ONLY in the FILE block.
The two context files (`soaring_engine/blphysics.py`, `soaring_engine/nwp_fetch.py`) already exist:
import and call them, do not copy their code.

## Allowed imports
`from __future__ import annotations`, `argparse`, `datetime`, `json`, `os`, `re`, `pathlib`,
`typing`, `numpy as np`, `PIL.Image`, `from soaring_engine import blphysics as bp`,
`from soaring_engine import nwp_fetch`. No torch, scipy, rasterio.

## Purpose
Build the 150 m soaring forecast for the Cambridge area on an ordinary PC (CPU only): download two
weather models on a coarse grid, compute boundary-layer physics per grid point with `blphysics`,
interpolate to the 150 m grid, apply terrain and land cover, write data rasters and a metadata JSON
that the existing web viewer reads.

## Inputs on disk
1. `soaring_engine/domain.json` (path = this module's directory / "domain.json"):
   `{"domain": {...}, "hours": ["0800",...,"1700"], "grid_lats": [15 values, NORTH to SOUTH],
   "grid_lons": [15 values, west to east], "sites": [{"name","code","type","lat","lon",...}, ...]}`.
   `domain` has `nx`, `ny` (560), `lat_north`, `lat_south`, `lon_west`, `lon_east`, `dlat`, `dlon`, `dx_m` (150).
2. `{out_dir}/rasters/static_150m.webp`: RGB uint8 image, shape `(ny, nx, 3)`, row 0 = north.
   `dem_m = -15.0 + ch0 / 255.0 * 240.0`; `sens_norm = ch1 / 255.0 * 1.6` (land-cover heating factor, mean about 1).
Fine-grid pixel centres: `lat_i = lat_north - (i + 0.5) * dlat`, `lon_j = lon_west + (j + 0.5) * dlon`.
All hours are UTC.

## Public functions

### `to_fine(field, grid_lats, grid_lons, fine_lats, fine_lons)` -> array `(ny, nx)`
Bilinear interpolation of a coarse `(15, 15)` field (rows follow `grid_lats`, north to south) to
the fine grid, separable with `np.interp` (flip the latitude axis so x is increasing). Points
outside the coarse grid take the edge value. NaN in the coarse field is first replaced by the
nan-mean of the field (if the whole field is NaN the result is all NaN).

### `box_mean(a, size=7)` -> same shape
Mean over a `size x size` window with edge-replicated padding (use a cumulative-sum / integral
image; no Python loop over pixels).

### `model_physics(m, ti, h_up)` -> dict of `(15, 15)` float64 arrays
`m` is a dict returned by `nwp_fetch.fetch_model`, `ti` a time index, `h_up` the sensible heat flux
positive upward `(15,15)`. Level arrays are `m[var][ti]` with shape `(15, 15, L)`.
```
u10, v10     = bp.uv_from_speed_dir(m["wind_speed_10m"][ti], m["wind_direction_10m"][ti])
u_lev, v_lev = bp.uv_from_speed_dir(m["wind_speed"][ti], m["wind_direction"][ti])
bl  = bp.convective_bl(t2, td2, psfc, elev, h_up, t_lev, rh_lev, z_lev, levels)
cl  = bp.cloud_condensation(t2, td2, psfc, elev, bl["zi_m"], t_lev, rh_lev, z_lev, levels)
wnd = bp.bl_wind(u10, v10, u_lev, v_lev, z_lev, elev, bl["zi_m"])
```
with `t2 = temperature_2m`, `td2 = dew_point_2m`, `psfc = surface_pressure`, `elev = m["elevation"]`,
`t_lev = temperature`, `rh_lev = relative_humidity`, `z_lev = geopotential_height`,
`levels = np.array(m["levels"], float)`.
Return keys: `h, zi, wstar, lcl, t2, td2, u10, v10, u_bl, v_bl, shear, rain (= precipitation),
elev, spd10 (= wind_speed_10m)`.

### `build_forecast(out_dir, cache_dir, *, fetch=nwp_fetch.fetch_model, now_utc=None, pace_s=31.0, log=print)` -> dict (the metadata)

Step 1 — load `domain.json` and the static raster. Compute `s_smooth = box_mean(sens_norm, 7)`,
`dem_ft = dem_m * bp.M_TO_FT`, and terrain slopes with central differences (edges: zero):
`dz_dx[:, 1:-1] = (dem[:, 2:] - dem[:, :-2]) / (2*dx_m)` (east positive),
`dz_dy[1:-1, :] = (dem[:-2, :] - dem[2:, :]) / (2*dx_m)` (north positive).

Step 2 — download: `uk = fetch("ukmo_seamless", grid_lats, grid_lons, cache_dir, pace_s=pace_s, log=log)`
and `ic = fetch("icon_seamless", ...)` the same way.

Step 3 — dates = the first 5 distinct dates (`time[:10]`) in `uk["times"]`, in order. For each date and
each hour `HHMM` in domain `hours`: `stamp = f"{date}T{HHMM[:2]}:00"`. Skip the hour (with a log
line) unless `stamp` is in BOTH models' time lists.

Step 4 — heat flux, positive upward (the ICON flux in this API is positive DOWNWARD, so flip it):
```
h_ic = -ic["sensible_heat_flux"][ti_ic]
sw_uk, sw_ic = uk["shortwave_radiation"][ti_uk], ic["shortwave_radiation"][ti_ic]
ratio = where(isfinite(sw_uk) & isfinite(sw_ic) & (sw_ic > 20.0), clip(sw_uk / sw_ic, 0.3, 2.0), 1.0)
h_uk = where(h_ic > 0.0, h_ic * ratio, h_ic)
```
`pu = model_physics(uk, ti_uk, h_uk)`, `pi = model_physics(ic, ti_ic, h_ic)`.
If `h_ic` is entirely NaN, skip the hour with a log line.

Step 5 — blend on the coarse grid: for every key, `blend[key] = np.nanmean(stack([pu[key], pi[key]]), axis=0)`
(suppress the all-NaN warning). Spreads: `sp_t = np.nanstd(stack of t2)`, `sp_w = np.nanstd(stack of spd10)` (ddof 0).
Convergence on the coarse grid (lats in radians, R = 6371000):
`du_dx` = d(u_bl)/d(east metres), `dv_dy` = d(v_bl)/d(north metres) using `np.gradient` with the real
coordinate spacing (remember rows run north to south); `w_conv = -(du_dx + dv_dy) * 0.5 * maximum(zi, 300.0)`.

Step 6 — fine grid (F(x) means `to_fine` of the blended coarse field x):
```
h_f      = F(h)
sfcshf   = clip(h_f, 0, None) * sens_norm                      # W/m2
wstar_f  = F(wstar) * cbrt(clip(s_smooth, 0.3, 2.0))           # m/s
zi_f, lcl_f = F(zi), F(lcl)                                    # m above ground
top_agl  = zi_f * bp.usable_fraction(wstar_f)
use_agl  = minimum(top_agl, lcl_f)
wstar_fpm  = wstar_f * bp.MS_TO_FPM
hglider_ft = (dem_m + use_agl) * bp.M_TO_FT
cubase_ft  = (dem_m + lcl_f) * bp.M_TO_FT
bltop_ft   = (dem_m + zi_f) * bp.M_TO_FT
u10_f, v10_f, ubl_f, vbl_f = F(u10), F(v10), F(u_bl), F(v_bl)
ridge_fpm  = (u10_f * dz_dx + v10_f * dz_dy + F(w_conv)) * bp.MS_TO_FPM
blwind_kt  = hypot(ubl_f, vbl_f) * bp.MS_TO_KT
bsr        = bp.bs_ratio(wstar_f, F(shear))
conf       = clip(94.0 - (14.0 * F(sp_t) + 6.0 * F(sp_w)), 25.0, 98.0)
rain_f     = F(rain)
bse        = 1.0 / (1.0 + exp(-(bsr - 2.2) / 1.5)) * 0.45 + 0.55
stars = clip(1.9 * clip(maximum(wstar_fpm * bse, ridge_fpm) / 380.0, 0, 1.4)
             + 1.6 * clip((hglider_ft - dem_ft) / 3800.0, 0, 1.3)
             + 0.8 * clip(bsr / 8.0, 0, 1)
             - 0.7 * clip((blwind_kt - 16.0) / 15.0, 0, 1.2)
             - 1.8 * clip(rain_f, 0, 1), 0, 5)
temp_f = F(t2) + 0.0065 * (F(elev) - dem_m)
dewp_f = minimum(F(td2), temp_f)
```

Step 7 — rasters. Module constant:
```
RASTER_CHANNELS = {
 "static": [{"key":"terrain","channel":0,"vmin":-15.0,"vmax":225.0},{"key":"thermal_source","channel":1,"vmin":0.0,"vmax":1.6},{"key":"landcover_id","channel":2,"vmin":0,"vmax":255}],
 "A": [{"key":"wstar","channel":0,"vmin":0.0,"vmax":1000.0},{"key":"hglider","channel":1,"vmin":0.0,"vmax":8000.0},{"key":"cubase","channel":2,"vmin":0.0,"vmax":8000.0}],
 "B": [{"key":"ridge_conv","channel":0,"vmin":-200.0,"vmax":200.0},{"key":"sfcshf","channel":1,"vmin":0.0,"vmax":500.0},{"key":"stars","channel":2,"vmin":0.0,"vmax":5.0}],
 "C": [{"key":"blwind_kt","channel":0,"vmin":0.0,"vmax":40.0},{"key":"bsratio","channel":1,"vmin":0.0,"vmax":15.0},{"key":"confidence","channel":2,"vmin":20.0,"vmax":100.0}],
}
```
Fields by key: wstar=wstar_fpm, hglider=hglider_ft, cubase=cubase_ft, ridge_conv=ridge_fpm,
sfcshf, stars, blwind_kt, bsratio=bsr, confidence=conf.
Encode `u8 = clip(rint((x - vmin) / (vmax - vmin) * 255), 0, 255)`, NaN -> 0. For groups A, B, C save
`{out_dir}/rasters/{date}_{HHMM}_{group}.webp` with
`Image.fromarray(rgb, "RGB").save(path, format="WEBP", lossless=True, method=4)`.

Step 8 — site values. For each site: `row = int((lat_north - lat) / dlat)`, `col = int((lon - lon_west) / dlon)`;
drop the site if outside the grid. `timeline[date][HHMM]` =
```
{"wstar": round(wstar_fpm), "ridge_conv": round(ridge_fpm), "hglider": round(hglider_ft),
 "cubase": round(cubase_ft), "bltop": round(bltop_ft), "cu": bool(lcl_f < zi_f),
 "sfcshf": round(sfcshf), "blwind_kt": round(.,1), "blwind_dir": int direction of (ubl_f, vbl_f) via bp.speed_dir_from_uv,
 "temp": round(temp_f,1), "dewpt": round(dewp_f,1), "bsratio": round(bsr,1), "confidence": round(conf),
 "stars": round(stars,1), "rain": round(rain_f,2),
 "cloud_low", "cloud_mid", "cloud_high": whole % (blend of the two models' cloud_cover_low/mid/high), "cape": whole J/kg,
 "profile": {"t_sfc": temp, "td_sfc": dewpt, "t_950","z_950","t_850","z_850","t_700","z_700",
             "levels": [[pressure_hPa, height_m, temp_c, rh_pct], ...]}}
```
all read at `[row, col]` of the fine fields; plain Python floats/ints (JSON-safe; NaN -> null).
The profile comes from the `uk` model at the coarse grid point nearest the site (`t_950` = temperature at
950 hPa, `z_950` = geopotential height at 950 hPa, etc., rounded to 1 decimal / whole metres);
`levels` lists every level whose height is above the coarse point's elevation + 10 m.
Each site dict in the output = its fields from domain.json (with recomputed `row`, `col`) + `"timeline"`.

Step 9 — wind arrows: `barb_grid = {"lats": grid_lats, "lons": grid_lons, "vectors": {date: {HHMM:
{"spd": 15x15 list of blended BL wind speed in kt rounded to 1 decimal, "dir": 15x15 list of int degrees}}}}`.

Step 10 — metadata dict:
`{"generated_utc": now as "YYYY-MM-DDTHH:MM:SSZ" (now_utc or datetime.now(timezone.utc)),
"engine": "local-profile-v2", "models": ["ukmo_seamless","icon_seamless"], "domain": domain,
"dates": [dates with at least one hour written], "hours": hours, "barb_grid": ..., "sites": ...,
"raster_channels": RASTER_CHANNELS}`.
Write AFTER all rasters: `{out_dir}/forecast_meta.json` (UTF-8, `allow_nan=False`, write a temp file
then `os.replace`). Also write `{out_dir}/archive/{generated_utc with ":" removed}.json` containing
`{"generated_utc", "engine", "models", "sites"}` (create the folder).
Then delete files in `{out_dir}/rasters/` whose name matches `^\d{4}-\d{2}-\d{2}_\d{4}_[A-D]\.webp$`
and whose date is not in the new `dates`. Never delete anything else.
If no hour at all was written, raise `RuntimeError` BEFORE touching `forecast_meta.json` or deleting.
Return the metadata dict.

### `main()` and `if __name__ == "__main__": main()`
argparse: `--out` (default `public/soaring_data`), `--cache` (default `model/cache/nwp`),
`--pace` (float, default 31.0). Calls `build_forecast`, then prints, for the first site and each date,
one line with the 1200 values of wstar, hglider, cubase, bltop, sfcshf.

## Rules
- Vectorised numpy; no Python loop over pixels. Wrap numeric sections in `np.errstate(all="ignore")`.
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a docstring.
