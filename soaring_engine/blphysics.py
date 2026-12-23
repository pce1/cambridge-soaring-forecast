from __future__ import annotations

import numpy as np


G = 9.80665
RD = 287.05
CP = 1004.0
KAPPA = 0.2854
EPS = 0.622
W_CRIT = 1.143
MS_TO_FPM = 196.85
M_TO_FT = 3.28084
MS_TO_KT = 1.94384
X_PEAK = 1.0 / 4.4
X_TOP = 1.0 / 1.1


_USABLE_X = np.linspace(X_PEAK, X_TOP, 4001, dtype=np.float64)
_USABLE_G = (
    _USABLE_X ** (1.0 / 3.0) * (1.0 - 1.1 * _USABLE_X)
) / (X_PEAK ** (1.0 / 3.0) * (1.0 - 1.1 * X_PEAK))
_USABLE_G_ASC = _USABLE_G[::-1]
_USABLE_X_DESC = _USABLE_X[::-1]


def _broadcast_surface_levels(
    surface_values: tuple[np.ndarray, ...],
    level_values: tuple[np.ndarray, ...],
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, ...]]:
    """Broadcast surface arrays and level arrays with the level axis last."""
    surfaces = list(np.broadcast_arrays(*surface_values))
    levels = [np.asarray(value, dtype=np.float64) for value in level_values]

    if not levels:
        return surfaces, levels, surfaces[0].shape

    lengths = {level.shape[-1] for level in levels}
    if len(lengths) != 1:
        raise ValueError("All level arrays must have the same number of levels.")

    length = lengths.pop()
    prefixes = [level.shape[:-1] for level in levels]
    output_prefix = np.broadcast_shapes(surfaces[0].shape, *prefixes)

    surfaces = [np.broadcast_to(value, output_prefix) for value in surfaces]
    levels = [
        np.broadcast_to(value, output_prefix + (length,)) for value in levels
    ]
    return surfaces, levels, output_prefix


def _broadcast_pressure(
    p_lev_hpa: np.ndarray,
    output_prefix: tuple[int, ...],
    length: int,
) -> np.ndarray:
    """Broadcast level pressures: one value per level (pressure levels), or a full
    array with one pressure per column and level (height levels)."""
    pressure = np.asarray(p_lev_hpa, dtype=np.float64)
    if pressure.shape[-1:] != (length,):
        raise ValueError("p_lev_hpa must have the level axis (length L) last.")
    return np.broadcast_to(pressure, output_prefix + (length,))


def _crossing_height(
    z_nodes: np.ndarray,
    thv_nodes: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Find the first node crossing of a target virtual potential temperature."""
    result = z_nodes[..., -1].copy()
    found = np.zeros(target.shape, dtype=bool)

    for k in range(1, z_nodes.shape[-1]):
        z_lower = z_nodes[..., k - 1]
        z_upper = z_nodes[..., k]
        thv_lower = thv_nodes[..., k - 1]
        thv_upper = thv_nodes[..., k]
        denominator = thv_upper - thv_lower

        interpolated = z_lower + (
            (target - thv_lower) / denominator * (z_upper - z_lower)
        )
        interpolated = np.where(denominator == 0.0, z_upper, interpolated)

        qualifies = (thv_upper >= target) & (~found)
        result = np.where(qualifies, interpolated, result)
        found = found | qualifies

    return result


def sat_vapour_pressure(t_c: np.ndarray) -> np.ndarray:
    """Return saturation vapour pressure in hPa."""
    with np.errstate(all="ignore"):
        t = np.asarray(t_c, dtype=np.float64)
        return 6.112 * np.exp(17.67 * t / (t + 243.5))


def mixing_ratio(e_hpa: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    """Return the mixing ratio in kg/kg."""
    with np.errstate(all="ignore"):
        e, p = np.broadcast_arrays(
            np.asarray(e_hpa, dtype=np.float64),
            np.asarray(p_hpa, dtype=np.float64),
        )
        return EPS * e / (p - e)


def theta_v(t_c: np.ndarray, r: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    """Return virtual potential temperature in K."""
    with np.errstate(all="ignore"):
        temperature, mixing, pressure = np.broadcast_arrays(
            np.asarray(t_c, dtype=np.float64),
            np.asarray(r, dtype=np.float64),
            np.asarray(p_hpa, dtype=np.float64),
        )
        return (
            (temperature + 273.15)
            * (1000.0 / pressure) ** KAPPA
            * (1.0 + 0.61 * mixing)
        )


def air_density(
    p_hpa: np.ndarray,
    t_c: np.ndarray,
    r: np.ndarray,
) -> np.ndarray:
    """Return moist-air density in kg/m3."""
    with np.errstate(all="ignore"):
        pressure, temperature, mixing = np.broadcast_arrays(
            np.asarray(p_hpa, dtype=np.float64),
            np.asarray(t_c, dtype=np.float64),
            np.asarray(r, dtype=np.float64),
        )
        return pressure * 100.0 / (
            RD * (temperature + 273.15) * (1.0 + 0.61 * mixing)
        )


def lcl_height_m(
    t_c: np.ndarray,
    r: np.ndarray,
    p_hpa: np.ndarray,
) -> np.ndarray:
    """Return the LCL height in metres above the parcel start level."""
    with np.errstate(all="ignore"):
        temperature, mixing, pressure = np.broadcast_arrays(
            np.asarray(t_c, dtype=np.float64),
            np.asarray(r, dtype=np.float64),
            np.asarray(p_hpa, dtype=np.float64),
        )

        e = mixing * pressure / (EPS + mixing)
        ln_e = np.log(e / 6.112)
        td_c = 243.5 * ln_e / (17.67 - ln_e)
        t_k = temperature + 273.15
        td_k = td_c + 273.15
        t_lcl = 1.0 / (
            1.0 / (td_k - 56.0) + np.log(t_k / td_k) / 800.0
        ) + 56.0
        return np.maximum(0.0, (t_k - t_lcl) / 0.00976)


def uv_from_speed_dir(
    speed: np.ndarray,
    dir_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind speed and direction to u and v components."""
    with np.errstate(all="ignore"):
        speed_array, direction = np.broadcast_arrays(
            np.asarray(speed, dtype=np.float64),
            np.asarray(dir_deg, dtype=np.float64),
        )
        radians = np.deg2rad(direction)
        u = -speed_array * np.sin(radians)
        v = -speed_array * np.cos(radians)
        return u, v


def speed_dir_from_uv(
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert u and v wind components to speed and meteorological direction."""
    with np.errstate(all="ignore"):
        u_array, v_array = np.broadcast_arrays(
            np.asarray(u, dtype=np.float64),
            np.asarray(v, dtype=np.float64),
        )
        speed = np.hypot(u_array, v_array)
        direction = (np.degrees(np.arctan2(-u_array, -v_array))) % 360.0
        return speed, direction


def convective_bl(
    t2_c: np.ndarray,
    td2_c: np.ndarray,
    psfc_hpa: np.ndarray,
    zsfc_m: np.ndarray,
    h_wm2: np.ndarray,
    t_lev_c: np.ndarray,
    rh_lev_pct: np.ndarray,
    z_lev_m: np.ndarray,
    p_lev_hpa: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute convective boundary-layer depth and convective velocity scale.

    NaN level heights are treated as invalid above-ground observations, while
    values at clearly below-ground levels are ignored.
    """
    with np.errstate(all="ignore"):
        surface_values, level_values, output_prefix = _broadcast_surface_levels(
            (
                np.asarray(t2_c, dtype=np.float64),
                np.asarray(td2_c, dtype=np.float64),
                np.asarray(psfc_hpa, dtype=np.float64),
                np.asarray(zsfc_m, dtype=np.float64),
                np.asarray(h_wm2, dtype=np.float64),
            ),
            (
                np.asarray(t_lev_c, dtype=np.float64),
                np.asarray(rh_lev_pct, dtype=np.float64),
                np.asarray(z_lev_m, dtype=np.float64),
            ),
        )
        t2, td2, psfc, zsfc, heat_flux = surface_values
        t_lev, rh_lev, z_lev = level_values

        length = z_lev.shape[-1]
        pressure = _broadcast_pressure(p_lev_hpa, output_prefix, length)

        r_s = mixing_ratio(sat_vapour_pressure(td2), psfc)
        thv_s = theta_v(t2, r_s, psfc)
        rho = air_density(psfc, t2, r_s)
        q0 = np.maximum(heat_flux, 0.0) / (rho * CP)

        r_lev = mixing_ratio(
            rh_lev / 100.0 * sat_vapour_pressure(t_lev),
            pressure,
        )
        thv_lev = theta_v(t_lev, r_lev, pressure)

        above_ground = z_lev > zsfc[..., None] + 10.0
        invalid_level = (
            np.isnan(z_lev)
            | (
                above_ground
                & (np.isnan(t_lev) | np.isnan(rh_lev))
            )
        )
        invalid_column = invalid_level.any(axis=-1)

        surface_nan = np.logical_or.reduce(
            [np.isnan(value) for value in surface_values]
        )
        invalid_column = invalid_column | surface_nan

        node_z = np.empty(output_prefix + (length + 1,), dtype=np.float64)
        node_thv = np.empty(output_prefix + (length + 1,), dtype=np.float64)
        node_z[..., 0] = zsfc
        node_thv[..., 0] = thv_s

        for level in range(length):
            use_level = above_ground[..., level]
            node_z[..., level + 1] = np.where(
                use_level,
                z_lev[..., level],
                zsfc,
            )
            node_thv[..., level + 1] = np.where(
                use_level,
                thv_lev[..., level],
                thv_s,
            )

        zi = np.full(output_prefix, 500.0, dtype=np.float64)
        excess = np.zeros(output_prefix, dtype=np.float64)

        for _ in range(3):
            wstar = (G / thv_s * q0 * zi) ** (1.0 / 3.0)
            excess = np.clip(
                8.5 * q0 / np.maximum(wstar, 0.3),
                0.0,
                3.0,
            )
            target = thv_s + excess
            crossing = _crossing_height(node_z, node_thv, target)
            zi = np.maximum(crossing - zsfc, 0.0)

        wstar = (G / thv_s * q0 * zi) ** (1.0 / 3.0)

        no_convection = q0 <= 0.0
        zi = np.where(no_convection, 0.0, zi)
        wstar = np.where(no_convection, 0.0, wstar)
        excess = np.where(no_convection, 0.0, excess)

        zi = np.where(invalid_column, np.nan, zi)
        wstar = np.where(invalid_column, np.nan, wstar)
        excess = np.where(invalid_column, np.nan, excess)
        thv_s = np.where(invalid_column, np.nan, thv_s)
        q0 = np.where(invalid_column, np.nan, q0)

        return {
            "zi_m": zi,
            "wstar_ms": wstar,
            "excess_k": excess,
            "thv_sfc_k": thv_s,
            "q0": q0,
        }


def cloud_condensation(
    t2_c: np.ndarray,
    td2_c: np.ndarray,
    psfc_hpa: np.ndarray,
    zsfc_m: np.ndarray,
    zi_m: np.ndarray,
    t_lev_c: np.ndarray,
    rh_lev_pct: np.ndarray,
    z_lev_m: np.ndarray,
    p_lev_hpa: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute surface and mixing-layer LCL heights and mixing-layer ratio."""
    with np.errstate(all="ignore"):
        surface_values, level_values, output_prefix = _broadcast_surface_levels(
            (
                np.asarray(t2_c, dtype=np.float64),
                np.asarray(td2_c, dtype=np.float64),
                np.asarray(psfc_hpa, dtype=np.float64),
                np.asarray(zsfc_m, dtype=np.float64),
                np.asarray(zi_m, dtype=np.float64),
            ),
            (
                np.asarray(t_lev_c, dtype=np.float64),
                np.asarray(rh_lev_pct, dtype=np.float64),
                np.asarray(z_lev_m, dtype=np.float64),
            ),
        )
        t2, td2, psfc, zsfc, zi = surface_values
        t_lev, rh_lev, z_lev = level_values

        length = z_lev.shape[-1]
        pressure = _broadcast_pressure(p_lev_hpa, output_prefix, length)

        r_s = mixing_ratio(sat_vapour_pressure(td2), psfc)
        lcl_sfc = lcl_height_m(t2, r_s, psfc)

        r_lev = mixing_ratio(
            rh_lev / 100.0 * sat_vapour_pressure(t_lev),
            pressure,
        )
        in_ml = (
            (z_lev > zsfc[..., None] + 10.0)
            & (z_lev <= zsfc[..., None] + zi[..., None])
            & np.isfinite(r_lev)
        )
        count = in_ml.sum(axis=-1)
        r_ml = (r_s + np.sum(np.where(in_ml, r_lev, 0.0), axis=-1)) / (
            1 + count
        )
        lcl_ml = lcl_height_m(t2, r_ml, psfc)

        surface_nan = np.logical_or.reduce(
            [np.isnan(value) for value in surface_values]
        )
        lcl_sfc = np.where(surface_nan, np.nan, lcl_sfc)
        lcl_ml = np.where(surface_nan, np.nan, lcl_ml)
        r_ml = np.where(surface_nan, np.nan, r_ml)

        return {
            "lcl_sfc_m": lcl_sfc,
            "lcl_ml_m": lcl_ml,
            "r_ml": r_ml,
        }


def usable_fraction(wstar_ms: np.ndarray) -> np.ndarray:
    """Return the boundary-layer height fraction usable for soaring."""
    with np.errstate(all="ignore"):
        wstar = np.asarray(wstar_ms, dtype=np.float64)
        ratio = W_CRIT / wstar
        valid = (wstar > W_CRIT) & (wstar > 0.0)

        interpolated = np.interp(
            np.clip(ratio, 0.0, 1.0),
            _USABLE_G_ASC,
            _USABLE_X_DESC,
        )
        result = np.where(valid, interpolated, 0.0)
        return np.where(np.isnan(wstar), np.nan, result)


def bl_wind(
    u10: np.ndarray,
    v10: np.ndarray,
    u_lev: np.ndarray,
    v_lev: np.ndarray,
    z_lev_m: np.ndarray,
    zsfc_m: np.ndarray,
    zi_m: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute mean boundary-layer wind, top wind, and surface-to-top shear.

    The supplied level order is used as the interpolation-node order; levels
    that are not above ground collapse onto the surface-plus-10-metre node.
    """
    with np.errstate(all="ignore"):
        surface_values, level_values, output_prefix = _broadcast_surface_levels(
            (
                np.asarray(u10, dtype=np.float64),
                np.asarray(v10, dtype=np.float64),
                np.asarray(zsfc_m, dtype=np.float64),
                np.asarray(zi_m, dtype=np.float64),
            ),
            (
                np.asarray(u_lev, dtype=np.float64),
                np.asarray(v_lev, dtype=np.float64),
                np.asarray(z_lev_m, dtype=np.float64),
            ),
        )
        u_surface, v_surface, zsfc, zi = surface_values
        u_levels, v_levels, z_levels = level_values

        depth = np.maximum(zi, 300.0)
        in_bl = (
            (z_levels > zsfc[..., None] + 10.0)
            & (z_levels <= zsfc[..., None] + depth[..., None])
            & np.isfinite(u_levels)
            & np.isfinite(v_levels)
        )
        count = in_bl.sum(axis=-1)
        u_bl = (u_surface + np.sum(np.where(in_bl, u_levels, 0.0), axis=-1)) / (
            1 + count
        )
        v_bl = (v_surface + np.sum(np.where(in_bl, v_levels, 0.0), axis=-1)) / (
            1 + count
        )

        above_ground = z_levels > zsfc[..., None] + 10.0
        first_z = zsfc + 10.0
        node_z = np.concatenate(
            (
                first_z[..., None],
                np.where(above_ground, z_levels, first_z[..., None]),
            ),
            axis=-1,
        )
        node_u = np.concatenate(
            (
                u_surface[..., None],
                np.where(above_ground, u_levels, u_surface[..., None]),
            ),
            axis=-1,
        )
        node_v = np.concatenate(
            (
                v_surface[..., None],
                np.where(above_ground, v_levels, v_surface[..., None]),
            ),
            axis=-1,
        )

        z_top = zsfc + depth
        at_or_above = node_z >= z_top[..., None]
        has_bracket = at_or_above.any(axis=-1)
        upper_index = np.argmax(at_or_above, axis=-1)
        lower_index = np.maximum(upper_index - 1, 0)

        z_lower = np.take_along_axis(
            node_z,
            lower_index[..., None],
            axis=-1,
        )[..., 0]
        z_upper = np.take_along_axis(
            node_z,
            upper_index[..., None],
            axis=-1,
        )[..., 0]
        u_lower = np.take_along_axis(
            node_u,
            lower_index[..., None],
            axis=-1,
        )[..., 0]
        u_upper = np.take_along_axis(
            node_u,
            upper_index[..., None],
            axis=-1,
        )[..., 0]
        v_lower = np.take_along_axis(
            node_v,
            lower_index[..., None],
            axis=-1,
        )[..., 0]
        v_upper = np.take_along_axis(
            node_v,
            upper_index[..., None],
            axis=-1,
        )[..., 0]

        denominator = z_upper - z_lower
        fraction = (z_top - z_lower) / denominator
        fraction = np.where(denominator == 0.0, 0.0, fraction)
        u_interpolated = u_lower + fraction * (u_upper - u_lower)
        v_interpolated = v_lower + fraction * (v_upper - v_lower)

        top_u = node_u[..., -1]
        top_v = node_v[..., -1]
        u_top = np.where(has_bracket, u_interpolated, top_u)
        v_top = np.where(has_bracket, v_interpolated, top_v)

        shear = np.hypot(u_top - u_surface, v_top - v_surface)

        surface_nan = np.logical_or.reduce(
            [np.isnan(value) for value in surface_values]
        )
        u_bl = np.where(surface_nan, np.nan, u_bl)
        v_bl = np.where(surface_nan, np.nan, v_bl)
        shear = np.where(surface_nan, np.nan, shear)

        return {
            "u_bl": u_bl,
            "v_bl": v_bl,
            "shear_ms": shear,
        }


def bs_ratio(
    wstar_ms: np.ndarray,
    shear_ms: np.ndarray,
) -> np.ndarray:
    """Return the convection-to-shear ratio."""
    with np.errstate(all="ignore"):
        wstar, shear = np.broadcast_arrays(
            np.asarray(wstar_ms, dtype=np.float64),
            np.asarray(shear_ms, dtype=np.float64),
        )
        return np.clip(wstar * 10.0 / (shear + 1.2), 0.0, 25.0)
