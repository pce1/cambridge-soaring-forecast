# Spec: boundary-layer soaring physics (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `soaring_engine/blphysics.py`. Code ONLY in the FILE block.

## Allowed imports
`from __future__ import annotations`, `numpy as np`. Nothing else. No I/O, no printing.

## Purpose
Pure, vectorised numpy functions that turn weather-model output (surface values plus a
temperature / humidity / wind profile on pressure levels) into soaring quantities.
No invented terms: every formula below is to be implemented exactly as written.

## Array conventions (apply to every function)
- "Surface" inputs have any shape `S` (scalars allowed).
- "Level" inputs have shape `S + (L,)`: the LAST axis is the level axis, ordered from the
  HIGHEST pressure (lowest level) to the lowest pressure. `p_lev_hpa` is 1-D, shape `(L,)`.
- All inputs are converted with `np.asarray(x, dtype=np.float64)` and broadcast.
- Outputs have shape `S`, dtype float64. A scalar input gives a 0-d array or numpy float.
- NaN policy: NaN in any surface input gives NaN in every output of that column.
  Level handling is stated per function. Never raise on NaN; suppress numpy warnings with
  `np.errstate(all="ignore")` inside the functions.
- A level is "above ground" when `z_lev_m > zsfc_m + 10.0`. Levels that are not above
  ground are ignored (they lie under the model terrain).

## Constants (module level, exact names and values)
`G = 9.80665`, `RD = 287.05`, `CP = 1004.0`, `KAPPA = 0.2854`, `EPS = 0.622`,
`W_CRIT = 1.143` (m/s, = 225 ft/min), `MS_TO_FPM = 196.85`, `M_TO_FT = 3.28084`,
`MS_TO_KT = 1.94384`, `X_PEAK = 1.0 / 4.4`, `X_TOP = 1.0 / 1.1`.

## Functions

### 1. `sat_vapour_pressure(t_c)` -> hPa
`6.112 * exp(17.67 * t_c / (t_c + 243.5))`

### 2. `mixing_ratio(e_hpa, p_hpa)` -> kg/kg
`EPS * e_hpa / (p_hpa - e_hpa)`

### 3. `theta_v(t_c, r, p_hpa)` -> K
`(t_c + 273.15) * (1000.0 / p_hpa) ** KAPPA * (1.0 + 0.61 * r)`

### 4. `air_density(p_hpa, t_c, r)` -> kg/m3
`p_hpa * 100.0 / (RD * (t_c + 273.15) * (1.0 + 0.61 * r))`

### 5. `lcl_height_m(t_c, r, p_hpa)` -> metres above the parcel start level
```
e    = r * p_hpa / (EPS + r)
ln_e = log(e / 6.112)
td_c = 243.5 * ln_e / (17.67 - ln_e)
t_k  = t_c + 273.15 ; td_k = td_c + 273.15
t_lcl = 1.0 / (1.0 / (td_k - 56.0) + log(t_k / td_k) / 800.0) + 56.0
result = maximum(0.0, (t_k - t_lcl) / 0.00976)
```

### 6. `uv_from_speed_dir(speed, dir_deg)` -> `(u, v)`
Meteorological direction (degrees the wind blows FROM): `u = -speed*sin(rad)`, `v = -speed*cos(rad)`.

### 7. `speed_dir_from_uv(u, v)` -> `(speed, dir_deg)`
`speed = hypot(u, v)`; `dir_deg = (degrees(arctan2(-u, -v))) % 360.0`.

### 8. `convective_bl(t2_c, td2_c, psfc_hpa, zsfc_m, h_wm2, t_lev_c, rh_lev_pct, z_lev_m, p_lev_hpa)` -> dict
Depth of the convective boundary layer by the parcel method, and the convective velocity scale.
`h_wm2` is the surface sensible heat flux, POSITIVE UPWARD (ground heating the air).
Returns a dict of arrays shape `S` with keys `"zi_m"` (depth above ground), `"wstar_ms"`,
`"excess_k"`, `"thv_sfc_k"`, `"q0"`.

```
r_s   = mixing_ratio(sat_vapour_pressure(td2_c), psfc_hpa)
thv_s = theta_v(t2_c, r_s, psfc_hpa)
rho   = air_density(psfc_hpa, t2_c, r_s)
q0    = maximum(h_wm2, 0.0) / (rho * CP)                    # K m/s
r_lev   = mixing_ratio(rh_lev_pct / 100.0 * sat_vapour_pressure(t_lev_c), p_lev_hpa)
thv_lev = theta_v(t_lev_c, r_lev, p_lev_hpa)
```
Node list for the crossing search, bottom to top: node 0 is `(zsfc_m, thv_s)`; nodes 1..L are the
levels. For a level that is NOT above ground, replace its node by `(zsfc_m, thv_s)` (it collapses
onto node 0). If any ABOVE-GROUND level of a column has NaN in `t_lev_c`, `rh_lev_pct` or
`z_lev_m`, every output of that column is NaN.

Iterate exactly 3 times, starting from `zi = 500.0`:
```
wstar  = (G / thv_s * q0 * zi) ** (1.0 / 3.0)
excess = clip(8.5 * q0 / maximum(wstar, 0.3), 0.0, 3.0)
thv_p  = thv_s + excess
zi     = crossing_height(thv_p) - zsfc_m        # then zi = maximum(zi, 0.0)
```
`crossing_height(thv_p)`: find the first node index k >= 1 with `thv_node[k] >= thv_p`. Then
`z = z[k-1] + (thv_p - thv[k-1]) / (thv[k] - thv[k-1]) * (z[k] - z[k-1])`; if
`thv[k] == thv[k-1]` use `z[k]`. If no node satisfies it, `z = z` of the top node (node L).
After the loop recompute `wstar` once more from the final `zi`.
Finally, where `q0 <= 0`: set `zi_m = 0`, `wstar_ms = 0`, `excess_k = 0`.
Must be vectorised (no Python loop over columns; a loop over the L levels or the 3 iterations is fine).

### 9. `cloud_condensation(t2_c, td2_c, psfc_hpa, zsfc_m, zi_m, t_lev_c, rh_lev_pct, z_lev_m, p_lev_hpa)` -> dict
Keys: `"lcl_sfc_m"` and `"lcl_ml_m"` (both heights ABOVE GROUND, metres), `"r_ml"`.
```
r_s       = mixing_ratio(sat_vapour_pressure(td2_c), psfc_hpa)
lcl_sfc_m = lcl_height_m(t2_c, r_s, psfc_hpa)
r_lev     = mixing_ratio(rh_lev_pct / 100.0 * sat_vapour_pressure(t_lev_c), p_lev_hpa)
in_ml     = (z_lev_m > zsfc_m + 10.0) & (z_lev_m <= zsfc_m + zi_m) & isfinite(r_lev)
r_ml      = (r_s + sum(r_lev where in_ml)) / (1 + count(in_ml))      # equal-weight mean incl. surface
lcl_ml_m  = lcl_height_m(t2_c, r_ml, psfc_hpa)
```

### 10. `usable_fraction(wstar_ms)` -> fraction of the boundary-layer depth, in [0, X_TOP]
Thermal-core updraft profile, normalised so its peak equals `wstar`:
`g(x) = x**(1/3) * (1 - 1.1*x) / g_max`, with `g_max = X_PEAK**(1/3) * (1 - 1.1*X_PEAK)`,
where `x = height / zi`. On `[X_PEAK, X_TOP]` g falls monotonically from 1 to 0.
Return the x in `[X_PEAK, X_TOP]` where `g(x) = W_CRIT / wstar_ms`.
- `ratio = W_CRIT / wstar_ms`; where `wstar_ms <= W_CRIT` (ratio >= 1) or `wstar_ms <= 0` return 0.0.
- Implement with a module-level table of 4001 evenly spaced x values on `[X_PEAK, X_TOP]` and
  `np.interp` on the reversed (increasing-g) table. Absolute error must be below 1e-3.

### 11. `bl_wind(u10, v10, u_lev, v_lev, z_lev_m, zsfc_m, zi_m)` -> dict
Keys `"u_bl"`, `"v_bl"` (mean wind in the layer), `"shear_ms"`.
```
d      = maximum(zi_m, 300.0)
in_bl  = (z_lev_m > zsfc_m + 10.0) & (z_lev_m <= zsfc_m + d) & isfinite(u_lev) & isfinite(v_lev)
u_bl   = (u10 + sum(u_lev where in_bl)) / (1 + count(in_bl))      # same for v
```
Wind at the layer top: linear interpolation in height of u and v at `z_top = zsfc_m + d`, using the
nodes `(zsfc_m + 10, u10)` followed by the above-ground levels (a level not above ground collapses
onto the first node, as in function 8). If `z_top` is above the top node use the top node's wind.
`shear_ms = hypot(u_top - u10, v_top - v10)`.

### 12. `bs_ratio(wstar_ms, shear_ms)`
`clip(wstar_ms * 10.0 / (shear_ms + 1.2), 0.0, 25.0)`

## Edge cases to handle
- All levels below ground: `convective_bl` gives `zi_m = 0` (crossing is at the top node = node 0).
- Scalars everywhere with a single 1-D profile must work.
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a docstring.
