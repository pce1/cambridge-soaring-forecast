"""Three-dimensional Boussinesq LES-lite for the Cambridge soaring domain.

The solver combines terrain-following lee-wave forcing, a low-level sea-breeze
and Fen-front acceleration, a deterministic GPU Boussinesq perturbation model,
spectral incompressibility projection, and soaring diagnostics.

Grid conventions
----------------
* ``x`` increases eastward.
* ``y``/row index increases southward; physical northward derivatives have a
  negative row-index derivative.
* ``z`` increases upward from terrain-following AGL level zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


_GRAVITY = 9.80665
_RHO_AIR = 1.2
_CP_AIR = 1005.0
_LV_WATER = 2.5e6
_FT_PER_M = 3.280839895
_MS_TO_FPM = 196.8503937


@dataclass
class BoundaryForcing3D:
    """Surface and environmental forcing for the Cambridge 3D solver.

    All tensors are expected to be float32 tensors on the same CUDA device.
    The vertical dimensions of the profile tensors are ordered from AGL level
    zero to the upper model boundary.
    """

    dem_m: torch.Tensor
    sensible_flux_wm2: torch.Tensor
    latent_flux_wm2: torch.Tensor
    z0_m: torch.Tensor
    fen_mask: torch.Tensor
    t2m_c: torch.Tensor
    td2m_c: torch.Tensor
    p_sfc_hpa: torch.Tensor
    u_prof_ms: torch.Tensor
    v_prof_ms: torch.Tensor
    theta_env_k: torch.Tensor
    qv_env_gkg: torch.Tensor
    wash_ne_breeze_delta_k: float = 2.5


def _magnus_saturation_vapor_pressure_hpa(temperature_c: torch.Tensor) -> torch.Tensor:
    """Return saturation vapor pressure in hPa using the Magnus formula."""

    temperature_c = temperature_c.clamp(-80.0, 60.0)
    exponent = 17.67 * temperature_c / (temperature_c + 243.5)
    return 6.112 * torch.exp(exponent)


def _specific_humidity_gkg(
    temperature_c: torch.Tensor,
    vapor_pressure_hpa: torch.Tensor,
    pressure_hpa: torch.Tensor,
) -> torch.Tensor:
    """Convert vapor pressure to specific humidity in grams per kilogram."""

    denominator = (pressure_hpa - vapor_pressure_hpa).clamp_min(1.0)
    return 621.97 * vapor_pressure_hpa / denominator


def _interpolate_columns(
    values: torch.Tensor,
    z_levels_m: torch.Tensor,
    target_z_m: torch.Tensor,
) -> torch.Tensor:
    """Linearly interpolate column-wise irregular levels onto target levels.

    Parameters
    ----------
    values:
        Source values with shape ``(L, NY, NX)``.
    z_levels_m:
        Source heights with shape ``(L, NY, NX)``. Each horizontal column may
        have its own ordering.
    target_z_m:
        Target heights with shape ``(NZ,)``.

    Returns
    -------
    torch.Tensor
        Interpolated values with shape ``(NZ, NY, NX)``.
    """

    sorted_z, order = torch.sort(z_levels_m, dim=0)
    sorted_values = torch.gather(values, 0, order)
    targets = target_z_m[:, None, None].expand(
        target_z_m.shape[0], z_levels_m.shape[1], z_levels_m.shape[2]
    )

    result = sorted_values[0:1].expand_as(targets).clone()
    for level in range(sorted_z.shape[0] - 1):
        z0 = sorted_z[level : level + 1]
        z1 = sorted_z[level + 1 : level + 2]
        valid = (z1 - z0).abs() > 1.0e-6
        fraction = (targets - z0) / torch.where(valid, z1 - z0, torch.ones_like(z1))
        fraction = fraction.clamp(0.0, 1.0)
        interpolated = (
            sorted_values[level : level + 1]
            + fraction * (sorted_values[level + 1 : level + 2] - sorted_values[level : level + 1])
        )
        inside = (targets >= z0) & (targets <= z1) & valid
        result = torch.where(inside, interpolated, result)

    above_maximum = targets > sorted_z[-1:]
    result = torch.where(above_maximum, sorted_values[-1:].expand_as(targets), result)
    return result.to(dtype=torch.float32)


def build_3d_profiles_from_levels(
    levels_hpa: list[float],
    z_levels_m: torch.Tensor,
    t_levels_c: torch.Tensor,
    rh_levels_pct: torch.Tensor,
    u_levels_ms: torch.Tensor,
    v_levels_ms: torch.Tensor,
    dem_m: torch.Tensor,
    t2m_c: torch.Tensor,
    td2m_c: torch.Tensor,
    u10_ms: torch.Tensor,
    v10_ms: torch.Tensor,
    nz: int = 32,
    dz: float = 125.0,
) -> dict[str, torch.Tensor]:
    """Build terrain-following atmospheric profiles on the 3D LES grid.

    Temperature, relative humidity, and horizontal wind are interpolated from
    the supplied irregular levels to constant AGL levels. The surface is
    explicitly anchored to the calibrated 2 m temperature/dewpoint and 10 m
    winds. Potential temperature and specific humidity are then diagnosed
    hydrostatically.
    """

    if nz <= 0:
        raise ValueError("nz must be positive")
    if dz <= 0.0:
        raise ValueError("dz must be positive")
    if z_levels_m.ndim != 3 or z_levels_m.shape[0] < 2:
        raise ValueError("z_levels_m must have shape (L, NY, NX) with L >= 2")

    source_shape = z_levels_m.shape
    for name, tensor in (
        ("t_levels_c", t_levels_c),
        ("rh_levels_pct", rh_levels_pct),
        ("u_levels_ms", u_levels_ms),
        ("v_levels_ms", v_levels_ms),
    ):
        if tensor.shape != source_shape:
            raise ValueError(f"{name} must have shape {tuple(source_shape)}")
        if tensor.device != z_levels_m.device:
            raise ValueError(f"{name} must be on the same device as z_levels_m")

    if dem_m.ndim != 2:
        raise ValueError("dem_m must have shape (NY, NX)")
    if any(
        tensor.shape != dem_m.shape
        for tensor in (t2m_c, td2m_c, u10_ms, v10_ms)
    ):
        raise ValueError("Surface fields must have shape (NY, NX)")

    device = dem_m.device
    z_agl_m = torch.arange(nz, device=device, dtype=torch.float32) * float(dz)
    z_msl = dem_m[None, :, :] + z_agl_m[:, None, None]

    z_levels_m = z_levels_m.to(dtype=torch.float32)
    t_levels_c = t_levels_c.to(dtype=torch.float32)
    rh_levels_pct = rh_levels_pct.to(dtype=torch.float32)
    u_levels_ms = u_levels_ms.to(dtype=torch.float32)
    v_levels_ms = v_levels_ms.to(dtype=torch.float32)
    dem_m = dem_m.to(dtype=torch.float32)
    t2m_c = t2m_c.to(dtype=torch.float32)
    td2m_c = td2m_c.to(dtype=torch.float32)
    u10_ms = u10_ms.to(dtype=torch.float32)
    v10_ms = v10_ms.to(dtype=torch.float32)

    temperature_c = _interpolate_columns(t_levels_c, z_levels_m, z_agl_m)
    relative_humidity_pct = _interpolate_columns(rh_levels_pct, z_levels_m, z_agl_m)
    u_prof_ms = _interpolate_columns(u_levels_ms, z_levels_m, z_agl_m)
    v_prof_ms = _interpolate_columns(v_levels_ms, z_levels_m, z_agl_m)

    temperature_c[0] = t2m_c
    u_prof_ms[0] = u10_ms
    v_prof_ms[0] = v10_ms

    pressure_hpa = 1013.25 * torch.exp(-z_msl / 8400.0)
    saturation_hpa = _magnus_saturation_vapor_pressure_hpa(temperature_c)
    vapor_pressure_hpa = saturation_hpa * (relative_humidity_pct.clamp(0.0, 100.0) / 100.0)
    qv_env_gkg = _specific_humidity_gkg(
        temperature_c, vapor_pressure_hpa, pressure_hpa
    )

    dewpoint_saturation_hpa = _magnus_saturation_vapor_pressure_hpa(td2m_c)
    qv_env_gkg[0] = _specific_humidity_gkg(
        t2m_c, dewpoint_saturation_hpa, pressure_hpa[0]
    )

    theta_env_k = (temperature_c + 273.15) * (
        1000.0 / pressure_hpa.clamp_min(1.0)
    ) ** 0.2854

    return {
        "z_agl_m": z_agl_m.to(dtype=torch.float32),
        "u_prof_ms": u_prof_ms.to(dtype=torch.float32),
        "v_prof_ms": v_prof_ms.to(dtype=torch.float32),
        "theta_env_k": theta_env_k.to(dtype=torch.float32),
        "qv_env_gkg": qv_env_gkg.to(dtype=torch.float32),
    }


class Cambridge3DConvectiveSolver:
    """CUDA Boussinesq LES-lite with sea-breeze and lee-wave diagnostics."""

    def __init__(
        self,
        ny: int = 560,
        nx: int = 560,
        nz: int = 32,
        dx: float = 150.0,
        dz: float = 125.0,
        device: str | torch.device = "cuda",
    ) -> None:
        """Initialize the solver and its horizontal spectral wavenumber grid."""

        if ny <= 0 or nx <= 0 or nz <= 0:
            raise ValueError("ny, nx, and nz must be positive")
        if dx <= 0.0 or dz <= 0.0:
            raise ValueError("dx and dz must be positive")

        self.ny = int(ny)
        self.nx = int(nx)
        self.nz = int(nz)
        self.dx = float(dx)
        self.dz = float(dz)
        self.device = torch.device(device)

        kx = (
            torch.fft.rfftfreq(self.nx, d=self.dx, device=self.device)
            * (2.0 * math.pi)
        )
        ky = (
            torch.fft.fftfreq(self.ny, d=self.dx, device=self.device)
            * (2.0 * math.pi)
        )
        self._kx = kx.to(dtype=torch.float32)[None, None, :]
        self._ky = ky.to(dtype=torch.float32)[None, :, None]
        self.k2_xy = (
            self._kx.square() + self._ky.square()
        )[0].to(dtype=torch.float32)

        kz = (
            torch.fft.fftfreq(self.nz, d=self.dz, device=self.device)
            * (2.0 * math.pi)
        )
        self._kz = kz.to(dtype=torch.float32)[:, None, None]
        self._k2_3d = (
            self.k2_xy[None, :, :] + self._kz.square()
        ).to(dtype=torch.float32)

    @staticmethod
    def _central_x(a: torch.Tensor, dx: float) -> torch.Tensor:
        """Return the centered eastward derivative with replicated edges (2D or 3D)."""

        left = torch.roll(a, shifts=1, dims=-1)
        left[..., 0] = a[..., 0]
        right = torch.roll(a, shifts=-1, dims=-1)
        right[..., -1] = a[..., -1]
        return (right - left) / (2.0 * dx)

    @staticmethod
    def _central_north(a: torch.Tensor, dx: float) -> torch.Tensor:
        """Return the centered northward derivative with replicated edges (2D or 3D)."""

        north = torch.roll(a, shifts=1, dims=-2)
        north[..., 0, :] = a[..., 0, :]
        south = torch.roll(a, shifts=-1, dims=-2)
        south[..., -1, :] = a[..., -1, :]
        return (north - south) / (2.0 * dx)

    @staticmethod
    def _central_z(a: torch.Tensor, dz: float) -> torch.Tensor:
        """Return the centered vertical derivative with replicated edges."""

        lower = torch.roll(a, shifts=1, dims=0)
        lower[0, :, :] = a[0, :, :]
        upper = torch.roll(a, shifts=-1, dims=0)
        upper[-1, :, :] = a[-1, :, :]
        gradient = torch.empty_like(a)
        gradient[1:-1] = (upper[1:-1] - lower[1:-1]) / (2.0 * dz)
        gradient[0] = (a[1] - a[0]) / dz
        gradient[-1] = (a[-1] - a[-2]) / dz
        return gradient

    @staticmethod
    def _laplacian_xy(a: torch.Tensor, dx: float) -> torch.Tensor:
        """Return a centered horizontal Laplacian with replicated edges."""

        left = torch.roll(a, shifts=1, dims=-1)
        left[..., 0] = a[..., 0]
        right = torch.roll(a, shifts=-1, dims=-1)
        right[..., -1] = a[..., -1]
        north = torch.roll(a, shifts=1, dims=-2)
        north[..., 0, :] = a[..., 0, :]
        south = torch.roll(a, shifts=-1, dims=-2)
        south[..., -1, :] = a[..., -1, :]
        return (
            left + right + north + south - 4.0 * a
        ) / (dx * dx)

    @staticmethod
    def _laplacian_z(a: torch.Tensor, dz: float) -> torch.Tensor:
        """Return a centered vertical Laplacian with replicated edges."""

        lower = torch.roll(a, shifts=1, dims=0)
        lower[0, :, :] = a[0, :, :]
        upper = torch.roll(a, shifts=-1, dims=0)
        upper[-1, :, :] = a[-1, :, :]
        return (lower + upper - 2.0 * a) / (dz * dz)

    @staticmethod
    def _upwind_x(a: torch.Tensor, speed: torch.Tensor, dx: float) -> torch.Tensor:
        """Return an eastward first-order upwind derivative da/dx."""

        west = torch.roll(a, shifts=1, dims=-1)
        west[..., 0] = a[..., 0]
        east = torch.roll(a, shifts=-1, dims=-1)
        east[..., -1] = a[..., -1]
        return torch.where(
            speed >= 0.0,
            (a - west) / dx,
            (east - a) / dx,
        )

    @staticmethod
    def _upwind_north(
        a: torch.Tensor, speed: torch.Tensor, dx: float
    ) -> torch.Tensor:
        """Return a northward first-order upwind derivative da/dy_north (row 0 is North)."""

        north = torch.roll(a, shifts=1, dims=-2)
        north[..., 0, :] = a[..., 0, :]
        south = torch.roll(a, shifts=-1, dims=-2)
        south[..., -1, :] = a[..., -1, :]
        return torch.where(
            speed >= 0.0,
            (a - south) / dx,
            (north - a) / dx,
        )

    @staticmethod
    def _upwind_z(a: torch.Tensor, speed: torch.Tensor, dz: float) -> torch.Tensor:
        """Return a vertical first-order upwind derivative da/dz."""

        lower = torch.roll(a, shifts=1, dims=0)
        lower[0, :, :] = a[0, :, :]
        upper = torch.roll(a, shifts=-1, dims=0)
        upper[-1, :, :] = a[-1, :, :]
        return torch.where(
            speed >= 0.0,
            (a - lower) / dz,
            (upper - a) / dz,
        )

    def _advect(
        self,
        a: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        """Return the three-dimensional upwind advection tendency -(u da/dx + v da/dy + w da/dz)."""

        return (
            -u * self._upwind_x(a, u, self.dx)
            - v * self._upwind_north(a, v, self.dx)
            - w * self._upwind_z(a, w, self.dz)
        )

    def _project_incompressible(
        self, u: torch.Tensor, v: torch.Tensor, w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project a velocity field onto a horizontally and vertically solenoidal field.

        A mixed three-dimensional Fourier transform is used. The row axis is
        southward, so the northward momentum correction has the opposite
        spectral sign from a conventional south-increasing coordinate.
        """

        u_hat = torch.fft.rfftn(u, dim=(0, 1, 2))
        v_hat = torch.fft.rfftn(v, dim=(0, 1, 2))
        w_hat = torch.fft.rfftn(w, dim=(0, 1, 2))

        divergence_hat = 1j * (
            self._kx * u_hat - self._ky * v_hat + self._kz * w_hat
        )
        pressure_hat = torch.zeros_like(divergence_hat)
        nonzero = self._k2_3d > 0.0
        pressure_hat[nonzero] = -divergence_hat[nonzero] / self._k2_3d[nonzero]

        corrected_u_hat = u_hat - 1j * self._kx * pressure_hat
        corrected_v_hat = v_hat + 1j * self._ky * pressure_hat
        corrected_w_hat = w_hat - 1j * self._kz * pressure_hat

        corrected_u = torch.fft.irfftn(
            corrected_u_hat, s=(self.nz, self.ny, self.nx), dim=(0, 1, 2)
        )
        corrected_v = torch.fft.irfftn(
            corrected_v_hat, s=(self.nz, self.ny, self.nx), dim=(0, 1, 2)
        )
        corrected_w = torch.fft.irfftn(
            corrected_w_hat, s=(self.nz, self.ny, self.nx), dim=(0, 1, 2)
        )
        return (
            corrected_u.to(dtype=torch.float32),
            corrected_v.to(dtype=torch.float32),
            corrected_w.to(dtype=torch.float32),
        )

    def _validate_forcing(self, forcing: BoundaryForcing3D) -> None:
        """Validate forcing dimensions, device, and dtype."""

        horizontal_fields = {
            "dem_m": forcing.dem_m,
            "sensible_flux_wm2": forcing.sensible_flux_wm2,
            "latent_flux_wm2": forcing.latent_flux_wm2,
            "z0_m": forcing.z0_m,
            "fen_mask": forcing.fen_mask,
            "t2m_c": forcing.t2m_c,
            "td2m_c": forcing.td2m_c,
            "p_sfc_hpa": forcing.p_sfc_hpa,
        }
        for name, tensor in horizontal_fields.items():
            if tuple(tensor.shape) != (self.ny, self.nx):
                raise ValueError(
                    f"{name} must have shape {(self.ny, self.nx)}, got {tuple(tensor.shape)}"
                )
            if tensor.device != self.device:
                raise ValueError(f"{name} must be on device {self.device}")
            if tensor.dtype != torch.float32:
                raise TypeError(f"{name} must have dtype torch.float32")

        profile_fields = {
            "u_prof_ms": forcing.u_prof_ms,
            "v_prof_ms": forcing.v_prof_ms,
            "theta_env_k": forcing.theta_env_k,
            "qv_env_gkg": forcing.qv_env_gkg,
        }
        expected_shape = (self.nz, self.ny, self.nx)
        for name, tensor in profile_fields.items():
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
                )
            if tensor.device != self.device:
                raise ValueError(f"{name} must be on device {self.device}")
            if tensor.dtype != torch.float32:
                raise TypeError(f"{name} must have dtype torch.float32")

    def _compute_n2(self, theta_env_k: torch.Tensor) -> torch.Tensor:
        """Compute clamped Brunt-Väisälä frequency squared."""

        dtheta_dz = self._central_z(theta_env_k, self.dz)
        n2 = (_GRAVITY / theta_env_k.clamp_min(1.0)) * dtheta_dz
        return n2.clamp(1.0e-5, 6.0e-4)

    def _compute_wave_velocity(
        self,
        forcing: BoundaryForcing3D,
        n2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute terrain-forced vertical lee-wave velocity."""

        dem = forcing.dem_m
        dz_dx = self._central_x(dem, self.dx)
        dz_dy = self._central_north(dem, self.dx)
        u_low = forcing.u_prof_ms[: min(3, self.nz)].mean(dim=0)
        v_low = forcing.v_prof_ms[: min(3, self.nz)].mean(dim=0)
        w_oro_sfc = u_low * dz_dx + v_low * dz_dy

        z_agl = torch.arange(self.nz, device=self.device, dtype=torch.float32) * self.dz
        u_squared_3d = forcing.u_prof_ms.square() + forcing.v_prof_ms.square()
        u_squared_mean = u_squared_3d.mean(dim=(1, 2))
        n2_mean = n2.mean(dim=(1, 2))
        threshold = (n2_mean / (u_squared_mean + 1.0))[:, None, None]

        difference = self.k2_xy[None, :, :] - threshold
        evanescent = difference > 0.0
        decay = torch.exp(-torch.sqrt(difference.clamp_min(0.0)) * z_agl[:, None, None])

        stable_cap = bool(n2_mean[self.nz // 3 :].mean().item() > 2.0e-5)
        fast_flow = (u_squared_mean > 36.0)[:, None, None]
        resonant = (difference < 0.0) & fast_flow & stable_cap
        phase = torch.sqrt((-difference).clamp_min(0.0))
        resonant_velocity = torch.cos(phase * z_agl[:, None, None]) * torch.exp(
            -z_agl[:, None, None] / 3500.0
        )

        mode_amplitude = torch.where(evanescent, decay, torch.zeros_like(decay))
        mode_amplitude = torch.where(resonant, resonant_velocity, mode_amplitude)

        w_oro_hat = torch.fft.rfft2(w_oro_sfc)
        w_wave_hat = w_oro_hat[None, :, :] * mode_amplitude
        w_wave_3d = torch.fft.irfft2(
            w_wave_hat, s=(self.ny, self.nx), dim=(-2, -1)
        )
        speed_ratio = torch.sqrt(
            (u_squared_3d + 1.0) / (u_squared_mean[:, None, None] + 1.0)
        ).clamp(0.6, 1.5)
        return (w_wave_3d * speed_ratio).to(dtype=torch.float32)

    def _sea_breeze_acceleration(
        self,
        forcing: BoundaryForcing3D,
        theta_perturbation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return low-level Wash/North-Sea sea-breeze and Fen-front acceleration."""

        low_levels = min(6, self.nz)
        fen_weight = forcing.fen_mask.clamp(0.0, 1.0)
        fen_sum = fen_weight.sum().clamp_min(1.0e-6)
        land_sum = (1.0 - fen_weight).sum().clamp_min(1.0e-6)
        fen_temperature = (forcing.t2m_c * fen_weight).sum() / fen_sum
        land_temperature = (forcing.t2m_c * (1.0 - fen_weight)).sum() / land_sum
        thermal_gradient = float((land_temperature - fen_temperature).item())
        onshore_ne_component = bool(
            (forcing.v_prof_ms[:low_levels].mean() < -0.5).item()
            or (forcing.u_prof_ms[:low_levels].mean() < -0.5).item()
        )
        active = (
            onshore_ne_component
            or thermal_gradient > 0.6
            or forcing.wash_ne_breeze_delta_k > 1.0
        )

        if not active or low_levels == 0:
            shape = (0, self.ny, self.nx)
            return (
                torch.zeros(shape, device=self.device, dtype=torch.float32),
                torch.zeros(shape, device=self.device, dtype=torch.float32),
            )

        sensible = forcing.sensible_flux_wm2
        sensible_std = sensible.std(unbiased=False).clamp_min(1.0)
        sensible_anomaly = (sensible - sensible.mean()) / sensible_std
        fen_edge = 1.0 - fen_weight
        contrast_k = max(0.35, min(4.0, 0.35 * max(0.5, forcing.wash_ne_breeze_delta_k)))
        vertical_taper = torch.linspace(
            1.0, 0.25, steps=low_levels, device=self.device, dtype=torch.float32
        )[:, None, None]
        thermal_pattern = vertical_taper * (
            0.25 * sensible_anomaly[None, :, :] * fen_edge[None, :, :]
            + contrast_k * fen_edge[None, :, :]
        )
        theta_low = theta_perturbation[:low_levels] + thermal_pattern

        theta0 = forcing.theta_env_k[:low_levels].mean().clamp_min(1.0)
        sea_breeze_depth_m = 420.0
        scale = (_GRAVITY / theta0) * sea_breeze_depth_m

        acceleration_u = (scale * self._central_x(theta_low, self.dx)).clamp(-0.35, 0.35)
        acceleration_v = (scale * self._central_north(theta_low, self.dx)).clamp(-0.35, 0.35)
        return acceleration_u, acceleration_v

    def _apply_sponge(self, tensor: torch.Tensor) -> None:
        """Apply damping to the upper four model levels in place."""

        first = max(0, self.nz - 4)
        for level in range(first, self.nz):
            distance = self.nz - 1 - level
            factor = math.exp(-12.0 / (120.0 + 80.0 * distance))
            tensor[level].mul_(factor)

    def _compute_wstar(
        self, forcing: BoundaryForcing3D, cap_height_m: torch.Tensor
    ) -> torch.Tensor:
        """Return the Deardorff convective velocity scale in metres per second."""

        temperature_k = (forcing.t2m_c + 273.15).clamp_min(200.0)
        positive_flux = forcing.sensible_flux_wm2.clamp_min(0.0)
        zi_m = cap_height_m.clamp(250.0, 3200.0)
        wstar = (
            _GRAVITY
            * positive_flux
            * zi_m
            / (_RHO_AIR * _CP_AIR * temperature_k)
        ).clamp_min(0.0) ** (1.0 / 3.0)
        return wstar.to(dtype=torch.float32)

    def _cumulus_diagnostics(
        self,
        forcing: BoundaryForcing3D,
        theta_3d_k: torch.Tensor,
        qv_perturbation: torch.Tensor,
        cap_height_m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return parcel LCL height, parcel top height, and condensation base."""

        z_agl = torch.arange(self.nz, device=self.device, dtype=torch.float32) * self.dz
        z_msl = forcing.dem_m[None, :, :] + z_agl[:, None, None]
        pressure_hpa = 1013.25 * torch.exp(-z_msl / 8400.0)
        parcel_temperature_k = theta_3d_k * (
            pressure_hpa.clamp_min(1.0) / 1000.0
        ) ** 0.2854
        saturation_hpa = _magnus_saturation_vapor_pressure_hpa(
            parcel_temperature_k - 273.15
        )
        saturation_qv = _specific_humidity_gkg(
            parcel_temperature_k - 273.15, saturation_hpa, pressure_hpa
        )

        surface_qv = forcing.qv_env_gkg[0] + qv_perturbation[0]
        parcel_qv = surface_qv[None, :, :] + 0.5 * qv_perturbation
        saturated = (parcel_qv >= saturation_qv) & (z_agl[:, None, None] >= 125.0)

        bolton_lcl_m = (
            125.0 * (forcing.t2m_c - forcing.td2m_c).clamp_min(1.0)
        ).clamp(150.0, 4500.0)
        lcl_height = bolton_lcl_m.clone()
        found = torch.zeros_like(forcing.dem_m, dtype=torch.bool)
        for level in range(1, self.nz):
            newly_found = saturated[level] & (~found)
            lcl_height = torch.where(newly_found, z_agl[level], lcl_height)
            found |= saturated[level]

        parcel_top = torch.zeros_like(forcing.dem_m)
        buoyant = theta_3d_k - forcing.theta_env_k
        for level in range(1, self.nz):
            parcel_is_buoyant = (
                found
                & (z_agl[level] >= lcl_height)
                & ((buoyant[level] > -0.15) | (z_agl[level] <= cap_height_m))
                & (z_agl[level] <= cap_height_m + 350.0)
            )
            parcel_top = torch.where(
                parcel_is_buoyant,
                torch.full_like(parcel_top, z_agl[level]),
                parcel_top,
            )

        cloud_base_ft = (
            forcing.dem_m + lcl_height
        ) * _FT_PER_M
        return lcl_height, parcel_top, cloud_base_ft

    def _cloud_street_index(
        self,
        forcing: BoundaryForcing3D,
        w_perturbation: torch.Tensor,
        cap_height_m: torch.Tensor,
        wstar_ms: torch.Tensor,
    ) -> torch.Tensor:
        """Return a normalized horizontal convective roll alignment index."""

        low_levels = min(7, self.nz)
        low_u = forcing.u_prof_ms[:low_levels].mean(dim=0)
        low_v = forcing.v_prof_ms[:low_levels].mean(dim=0)
        low_speed = torch.sqrt(low_u.square() + low_v.square())

        top_level = max(0, low_levels - 1)
        top_u = forcing.u_prof_ms[top_level]
        top_v = forcing.v_prof_ms[top_level]
        top_speed = torch.sqrt(top_u.square() + top_v.square())
        use_top = top_speed > 1.0
        shear_u = torch.where(use_top, top_u, low_u)
        shear_v = torch.where(use_top, top_v, low_v)
        shear_speed = torch.sqrt(shear_u.square() + shear_v.square())
        directional_cosine = (
            low_u * shear_u + low_v * shear_v
        ) / (low_speed * shear_speed).clamp_min(1.0e-6)
        directional_gate = (directional_cosine >= math.cos(math.radians(30.0))).to(
            torch.float32
        )
        wind_gate = (low_speed >= 5.0).to(torch.float32)

        theta0 = forcing.theta_env_k[0].clamp_min(1.0)
        surface_theta = (forcing.t2m_c + 273.15) * (
            1000.0 / forcing.p_sfc_hpa.clamp_min(1.0)
        ) ** 0.2854
        delta_theta = (theta0 - surface_theta).clamp_min(0.1)
        sensible_flux = forcing.sensible_flux_wm2.clamp_min(1.0)
        obukhov_length_m = (
            theta0 * sensible_flux / (_RHO_AIR * _CP_AIR * _GRAVITY * delta_theta)
        ).abs().clamp_min(1.0)
        instability_parameter = -cap_height_m / obukhov_length_m
        instability_gate = (
            (instability_parameter >= 3.0) & (instability_parameter <= 25.0)
        ).to(torch.float32)

        w_bl = w_perturbation[:low_levels]
        mean_u = float(w_bl.new_tensor(low_u.mean()).item())
        mean_v = float(w_bl.new_tensor(low_v.mean()).item())
        axis = 2 if abs(mean_u) >= abs(mean_v) else 1
        flat = w_bl.mean(dim=0)
        centered = flat - flat.mean()
        denominator = torch.sqrt(
            centered.square().sum() * centered.square().sum()
        ).clamp_min(1.0e-6)
        best_correlation = 0.0
        for shift in range(1, 7):
            shifted = torch.roll(centered, shifts=shift, dims=axis)
            correlation = (centered * shifted).sum() / denominator
            best_correlation = max(best_correlation, float(correlation.item()))
        longitudinal_coherence = max(0.0, best_correlation)

        activity = w_bl.abs().amax(dim=0)[None, None]
        pooled_activity = F.avg_pool2d(
            F.pad(activity, (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        )[0, 0]
        mean_activity = pooled_activity.mean().clamp_min(1.0e-6)
        local_activity = (pooled_activity / mean_activity).clamp(0.0, 1.0)

        index = (
            longitudinal_coherence
            * directional_gate
            * wind_gate
            * instability_gate
            * (0.35 + 0.65 * local_activity)
        )
        return index.clamp(0.0, 1.0).to(dtype=torch.float32)

    def solve_timestep(
        self,
        forcing: BoundaryForcing3D,
        n_steps: int = 18,
        dt: float = 12.0,
    ) -> dict[str, torch.Tensor]:
        """Run the deterministic 3D perturbation solver and derive diagnostics.

        Parameters
        ----------
        forcing:
            Surface and environmental forcing tensors.
        n_steps:
            Number of Boussinesq integration steps.
        dt:
            Integration time step in seconds.

        Returns
        -------
        dict[str, torch.Tensor]
            Two-dimensional and three-dimensional soaring diagnostics.
        """

        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        self._validate_forcing(forcing)

        with torch.no_grad():
            n2 = self._compute_n2(forcing.theta_env_k)
            w_wave_3d = self._compute_wave_velocity(forcing, n2)

            u_p = torch.zeros(
                (self.nz, self.ny, self.nx),
                device=self.device,
                dtype=torch.float32,
            )
            v_p = torch.zeros_like(u_p)
            w_p = torch.zeros_like(u_p)
            theta_p = torch.zeros_like(u_p)
            qv_p = torch.zeros_like(u_p)

            z_roughness_std = forcing.z0_m.std(unbiased=False).clamp_min(1.0e-6)
            sensible_std = forcing.sensible_flux_wm2.std(unbiased=False).clamp_min(1.0)
            roughness_anomaly = (
                forcing.z0_m - forcing.z0_m.mean()
            ) / z_roughness_std
            sensible_anomaly = (
                forcing.sensible_flux_wm2 - forcing.sensible_flux_wm2.mean()
            ) / sensible_std
            heterogeneity = (
                1.0
                + 0.08 * roughness_anomaly
                + 0.06 * sensible_anomaly
            ).clamp(0.65, 1.35)

            max_bg_wind = float(
                (
                    forcing.u_prof_ms.abs().amax()
                    + forcing.v_prof_ms.abs().amax()
                ).item()
            )
            max_safe_dt = 0.40 * self.dx / max(1.0, max_bg_wind + 6.0)
            if dt > max_safe_dt:
                sub_factor = int(math.ceil(dt / max_safe_dt))
                dt_step = dt / sub_factor
                total_steps = n_steps * sub_factor
            else:
                dt_step = float(dt)
                total_steps = int(n_steps)

            for _ in range(total_steps):
                sensible_increment = (
                    forcing.sensible_flux_wm2.clamp_min(-40.0)
                    / (_RHO_AIR * _CP_AIR * self.dz)
                    * heterogeneity
                )
                latent_increment = (
                    forcing.latent_flux_wm2.clamp_min(-20.0)
                    / (_RHO_AIR * _LV_WATER)
                    * 1000.0
                    / self.dz
                    * heterogeneity
                )
                theta_p[0].add_(dt_step * sensible_increment)
                qv_p[0].add_(dt_step * latent_increment)

                u_flow = forcing.u_prof_ms + 0.5 * u_p
                v_flow = forcing.v_prof_ms + 0.5 * v_p
                w_flow = w_p.clamp(-12.0, 12.0)

                u_advection = self._advect(u_p, u_flow, v_flow, w_flow)
                v_advection = self._advect(v_p, u_flow, v_flow, w_flow)
                w_advection = self._advect(w_p, u_flow, v_flow, w_flow)
                theta_advection = self._advect(theta_p, u_flow, v_flow, w_flow)
                qv_advection = self._advect(qv_p, u_flow, v_flow, w_flow)

                du_dz = self._central_z(u_p, self.dz)
                dv_dz = self._central_z(v_p, self.dz)
                shear = torch.sqrt(
                    self._central_x(u_p, self.dx).square()
                    + self._central_north(u_p, self.dx).square()
                    + du_dz.square()
                    + self._central_x(v_p, self.dx).square()
                    + self._central_north(v_p, self.dx).square()
                    + dv_dz.square()
                )
                positive_buoyancy = theta_p.clamp_min(0.0)
                k_h = (
                    18.0
                    + 0.5 * shear * self.dz
                    + 40.0 * positive_buoyancy
                ).clamp(5.0, 180.0)
                k_z = (
                    1.5
                    + 0.2 * shear * self.dz
                    + 20.0 * positive_buoyancy
                ).clamp(1.0, 80.0)

                u_p.add_(
                    dt_step
                    * (
                        u_advection
                        + k_h * self._laplacian_xy(u_p, self.dx)
                        + k_z * self._laplacian_z(u_p, self.dz)
                    )
                )
                v_p.add_(
                    dt_step
                    * (
                        v_advection
                        + k_h * self._laplacian_xy(v_p, self.dx)
                        + k_z * self._laplacian_z(v_p, self.dz)
                    )
                )
                theta_p.add_(
                    dt_step
                    * (
                        theta_advection
                        + k_h * self._laplacian_xy(theta_p, self.dx)
                        + k_z * self._laplacian_z(theta_p, self.dz)
                    )
                )
                qv_p.add_(
                    dt_step
                    * (
                        qv_advection
                        + k_h * self._laplacian_xy(qv_p, self.dx)
                        + k_z * self._laplacian_z(qv_p, self.dz)
                    )
                )

                buoyancy_acceleration = _GRAVITY * (
                    theta_p / forcing.theta_env_k.clamp_min(1.0)
                    + 0.00061 * qv_p
                )
                w_p.add_(
                    dt_step
                    * (
                        w_advection
                        + k_h * self._laplacian_xy(w_p, self.dx)
                        + k_z * self._laplacian_z(w_p, self.dz)
                        + buoyancy_acceleration
                    )
                )

                sea_acceleration_u, sea_acceleration_v = self._sea_breeze_acceleration(
                    forcing, theta_p
                )
                u_p[: sea_acceleration_u.shape[0]].add_(
                    dt_step * sea_acceleration_u
                )
                v_p[: sea_acceleration_v.shape[0]].add_(
                    dt_step * sea_acceleration_v
                )

                u_p, v_p, w_p = self._project_incompressible(u_p, v_p, w_p)

                self._apply_sponge(u_p)
                self._apply_sponge(v_p)
                self._apply_sponge(w_p)
                self._apply_sponge(theta_p)
                self._apply_sponge(qv_p)
                w_p[0].zero_()

            theta_3d_k = forcing.theta_env_k + theta_p
            z_agl = torch.arange(self.nz, device=self.device, dtype=torch.float32) * self.dz

            theta_vertical_gradient = self._central_z(theta_3d_k, self.dz)
            cap_height_m = torch.full_like(forcing.dem_m, 1400.0)
            cap_found = torch.zeros_like(forcing.dem_m, dtype=torch.bool)
            for level in range(2, self.nz):
                inversion = (
                    (theta_vertical_gradient[level] > 0.0022)
                    & (~cap_found)
                )
                cap_height_m = torch.where(
                    inversion,
                    torch.full_like(cap_height_m, z_agl[level]),
                    cap_height_m,
                )
                cap_found |= inversion

            wstar_ms = self._compute_wstar(forcing, cap_height_m)

            lcl_height_m, parcel_top_m, cubase_ft = self._cumulus_diagnostics(
                forcing, theta_3d_k, qv_p, cap_height_m
            )
            cu_depth_m = (parcel_top_m - lcl_height_m).clamp_min(0.0)

            zi_scale = cap_height_m.clamp(300.0, 3200.0)[None, :, :]
            z_norm = (z_agl[:, None, None] / zi_scale).clamp(0.0, 1.5)
            lenschow_profile = (
                1.8 * (z_norm.clamp_min(1.0e-4) ** (1.0 / 3.0)) * ((1.0 - 0.8 * z_norm).clamp_min(0.0))
            )
            subgrid_core = wstar_ms[None, :, :] * lenschow_profile
            total_w_ms = w_p + w_wave_3d + subgrid_core

            resolved_updraft = w_p[1 : min(14, self.nz)].amax(dim=0).clamp_min(0.0)
            wstar_fpm = ((wstar_ms + 0.45 * resolved_updraft) * _MS_TO_FPM).clamp(0.0, 700.0)

            divergence_u = self._central_x(u_p, self.dx)
            divergence_v = self._central_north(v_p, self.dx)
            divergence = divergence_u + divergence_v
            convergence_integral = (
                -divergence[2 : min(7, self.nz)].mean(dim=0) * 100.0
            ).clamp_min(0.0)
            resolved_band = w_p[2 : min(7, self.nz)].mean(dim=0)
            wave_band = w_wave_3d[2 : min(7, self.nz)].mean(dim=0)
            seabreeze_conv_fpm = (
                (0.5 * resolved_band + convergence_integral + wave_band)
                * _MS_TO_FPM
            ).clamp(-250.0, 300.0)

            cloud_street_idx = self._cloud_street_index(
                forcing, w_p, cap_height_m, wstar_ms
            )

            wave_band_upper = w_wave_3d[12:min(29, self.nz)]
            if wave_band_upper.shape[0] == 0:
                wave_lift_fpm = torch.zeros_like(forcing.dem_m)
            else:
                wave_lift_fpm = (
                    wave_band_upper.amax(dim=0) * _MS_TO_FPM
                ).clamp(-300.0, 400.0)

            threshold_ms = 150.0 / _MS_TO_FPM
            thermalling_ceiling_m = torch.zeros_like(forcing.dem_m)
            valid_level = z_agl[:, None, None] <= cap_height_m[None, :, :]
            valid_level &= z_agl[:, None, None] <= lcl_height_m[None, :, :]
            usable = (total_w_ms > threshold_ms) & valid_level
            for level in range(self.nz):
                thermalling_ceiling_m = torch.where(
                    usable[level],
                    torch.full_like(thermalling_ceiling_m, z_agl[level]),
                    thermalling_ceiling_m,
                )
            hglider_ft = (
                forcing.dem_m + thermalling_ceiling_m
            ) * _FT_PER_M

            outputs = {
                "wstar_fpm": wstar_fpm,
                "seabreeze_conv_fpm": seabreeze_conv_fpm,
                "cloud_street_idx": cloud_street_idx,
                "wave_lift_fpm": wave_lift_fpm,
                "hglider_ft": hglider_ft,
                "cubase_ft": cubase_ft,
                "cu_depth_m": cu_depth_m,
                "w_3d_fpm": total_w_ms * _MS_TO_FPM,
                "theta_3d_k": theta_3d_k,
            }

            for name, tensor in outputs.items():
                outputs[name] = torch.nan_to_num(
                    tensor, nan=0.0, posinf=0.0, neginf=0.0
                ).to(dtype=torch.float32)

            return outputs
