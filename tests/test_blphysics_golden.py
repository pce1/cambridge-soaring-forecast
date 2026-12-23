"""Hand-computed checks of soaring_engine.blphysics (written by the reviewer, not the code generator)."""
import numpy as np
import pytest

from soaring_engine import blphysics as bp

P = np.array([975.0, 950.0, 925.0, 900.0, 850.0, 800.0])
Z = np.array([215.0, 435.0, 660.0, 890.0, 1370.0, 1880.0])
THETA = np.array([293.15, 293.15, 293.15, 293.15, 298.15, 300.0])   # mixed to 890 m, inversion above
T_LEV = THETA * (P / 1000.0) ** 0.2854 - 273.15
RH = np.full(6, 1.0)


def test_lcl_matches_hand_value():
    r = bp.mixing_ratio(bp.sat_vapour_pressure(10.0), 1000.0)
    assert float(bp.lcl_height_m(20.0, r, 1000.0)) == pytest.approx(1252.0, abs=12.0)


def test_wind_components():
    u, v = bp.uv_from_speed_dir(10.0, 270.0)          # westerly blows towards the east
    assert float(u) == pytest.approx(10.0) and float(v) == pytest.approx(0.0, abs=1e-9)
    s, d = bp.speed_dir_from_uv(0.0, -5.0)            # moving south = northerly
    assert float(s) == pytest.approx(5.0) and float(d) % 360.0 == pytest.approx(0.0, abs=1e-6)


def test_convective_bl_summer_case():
    out = bp.convective_bl(20.0, -40.0, 1000.0, 0.0, 200.0, T_LEV, RH, Z, P)
    assert float(out["zi_m"]) == pytest.approx(968.0, abs=30.0)
    assert float(out["wstar_ms"]) == pytest.approx(1.75, abs=0.06)
    assert float(out["excess_k"]) == pytest.approx(0.82, abs=0.06)


def test_no_thermals_without_upward_heat():
    for h in (0.0, -20.0):
        out = bp.convective_bl(20.0, -40.0, 1000.0, 0.0, h, T_LEV, RH, Z, P)
        assert float(out["zi_m"]) == 0.0 and float(out["wstar_ms"]) == 0.0


def test_levels_under_the_ground_are_ignored():
    t = T_LEV.copy(); t[0] = np.nan                    # 975 hPa lies under 300 m terrain
    out = bp.convective_bl(17.0, -40.0, 965.0, 300.0, 200.0, t, RH, Z, P)
    assert np.isfinite(out["zi_m"]) and float(out["zi_m"]) > 100.0
    t = T_LEV.copy(); t[2] = np.nan                    # a level above ground is missing
    assert np.isnan(bp.convective_bl(17.0, -40.0, 965.0, 300.0, 200.0, t, RH, Z, P)["zi_m"])


def test_vectorised_equals_scalar():
    h = np.array([[50.0, 120.0, 300.0], [0.0, 200.0, 400.0]])
    t2 = np.array([[19.0, 20.0, 21.0], [18.0, 20.0, 23.0]])
    lev = lambda a: np.broadcast_to(a, h.shape + (6,))
    grid = bp.convective_bl(t2, -40.0, 1000.0, 0.0, h, lev(T_LEV), lev(RH), lev(Z), P)
    assert grid["zi_m"].shape == h.shape
    for idx in np.ndindex(h.shape):
        one = bp.convective_bl(t2[idx], -40.0, 1000.0, 0.0, h[idx], T_LEV, RH, Z, P)
        assert float(grid["zi_m"][idx]) == pytest.approx(float(one["zi_m"]), rel=1e-9, abs=1e-9)
        assert float(grid["wstar_ms"][idx]) == pytest.approx(float(one["wstar_ms"]), rel=1e-9, abs=1e-9)


def test_usable_fraction_against_bisection():
    g_max = bp.X_PEAK ** (1 / 3) * (1 - 1.1 * bp.X_PEAK)
    for w in (1.2, 1.5, 2.286, 3.0, 5.0):
        lo, hi = bp.X_PEAK, bp.X_TOP
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mid ** (1 / 3) * (1 - 1.1 * mid) / g_max > bp.W_CRIT / w:
                lo = mid
            else:
                hi = mid
        assert float(bp.usable_fraction(w)) == pytest.approx(lo, abs=1e-3)
    assert float(bp.usable_fraction(1.0)) == 0.0 and float(bp.usable_fraction(0.0)) == 0.0
    assert 0.66 < float(bp.usable_fraction(2.286)) < 0.68


def test_bl_wind_mean_and_shear():
    u_lev = np.array([4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    out = bp.bl_wind(2.0, 0.0, u_lev, np.zeros(6), Z, 0.0, 500.0)
    assert float(out["u_bl"]) == pytest.approx(4.0)                    # (2 + 4 + 6) / 3
    assert float(out["shear_ms"]) == pytest.approx(4.578, abs=0.01)    # 6 + 65/225*2 - 2


def test_mixed_layer_is_drier_than_surface():
    rh = np.array([60.0, 55.0, 50.0, 45.0, 20.0, 20.0])
    c = bp.cloud_condensation(20.0, 12.0, 1000.0, 0.0, 900.0, T_LEV, rh, Z, P)
    r_s = bp.mixing_ratio(bp.sat_vapour_pressure(12.0), 1000.0)
    r_lev = bp.mixing_ratio(rh / 100.0 * bp.sat_vapour_pressure(T_LEV), P)
    assert float(c["r_ml"]) == pytest.approx((r_s + r_lev[:4].sum()) / 5.0, rel=1e-9)
    assert float(c["lcl_sfc_m"]) == pytest.approx(1000.0, abs=30.0)    # 125 m per degree of spread
    assert float(c["lcl_ml_m"]) > float(c["lcl_sfc_m"])
