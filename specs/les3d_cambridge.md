# Spec: 32-Level 3D GPU Boussinesq LES-Lite, Sea-Breeze & Cloud-Street Solver (`soaring_engine/les3d_cambridge.py`)

Emit ONLY `### FILE: soaring_engine/__init__.py` and `### FILE: soaring_engine/les3d_cambridge.py`.

## Purpose
Upgrade the Cambridge 150m (`NY=560, NX=560, DX=150.0m`, `84km x 84km` centered on `52.2053N, 0.1218E`) diagnostic soaring model to a **32-level 3D PyTorch CUDA Atmospheric Boundary-Layer, Sea-Breeze Convergence, Cloud-Street Roll & Lee-Wave Solver** (`NZ=32` vertical levels from `z=0m` to `z=3875m` AGL, `DZ=125.0m`, `10,035,200` 3D voxels).

## Required Imports
`math`, ` dataclasses`, `typing`, `numpy as np`, `torch`, `torch.nn.functional as F`.

## Data Contract & Classes

1. `@dataclass class BoundaryForcing3D`:
   - `dem_m: torch.Tensor` — `(NY, NX)` float32 terrain elevation ASL (m).
   - `sensible_flux_wm2: torch.Tensor` — `(NY, NX)` float32 surface sensible heat flux `H` (W/m²).
   - `latent_flux_wm2: torch.Tensor` — `(NY, NX)` float32 surface latent heat flux `LE` (W/m²).
   - `z0_m: torch.Tensor` — `(NY, NX)` float32 aerodynamic roughness length (m).
   - `fen_mask: torch.Tensor` — `(NY, NX)` float32 `[0..1]` Fenland / Wash / marine moisture influence mask.
   - `t2m_c: torch.Tensor` — `(NY, NX)` float32 calibrated 2m temperature (°C).
   - `td2m_c: torch.Tensor` — `(NY, NX)` float32 calibrated 2m dewpoint (°C).
   - `p_sfc_hpa: torch.Tensor` — `(NY, NX)` float32 surface pressure (hPa).
   - `u_prof_ms: torch.Tensor` — `(NZ, NY, NX)` float32 background mesoscale eastward wind profile `U(z,y,x)` (m/s) interpolated from 10m, 80m, 950hPa, 925hPa, 850hPa, 700hPa.
   - `v_prof_ms: torch.Tensor` — `(NZ, NY, NX)` float32 background mesoscale northward wind profile `V(z,y,x)` (m/s).
   - `theta_env_k: torch.Tensor` — `(NZ, NY, NX)` float32 environmental potential temperature profile `Theta_env(z,y,x)` (K).
   - `qv_env_gkg: torch.Tensor` — `(NZ, NY, NX)` float32 specific humidity profile (g/kg).
   - `wash_ne_breeze_delta_k: float = 2.5` — land-sea temperature contrast relative to The Wash / North Sea coast (NE/N sector).

2. `def build_3d_profiles_from_levels(levels_hpa: list[float], z_levels_m: torch.Tensor, t_levels_c: torch.Tensor, rh_levels_pct: torch.Tensor, u_levels_ms: torch.Tensor, v_levels_ms: torch.Tensor, dem_m: torch.Tensor, t2m_c: torch.Tensor, td2m_c: torch.Tensor, u10_ms: torch.Tensor, v10_ms: torch.Tensor, nz: int = 32, dz: float = 125.0) -> dict[str, torch.Tensor]`:
   - `z_levels_m`, `t_levels_c`, `rh_levels_pct`, `u_levels_ms`, `v_levels_ms` each have shape `(L, NY, NX)` on GPU (`device = dem_m.device`).
   - Builds `z_agl = torch.arange(nz, device=device, dtype=torch.float32) * dz` (`0 .. 3875m`, shape `(NZ,)`), and `z_msl = dem_m[None, :, :] + z_agl[:, None, None]`.
   - Linearly interpolates temperature, wind `(u, v)`, and specific humidity `qv` onto the `NZ=32` terrain-following `z_agl` levels, anchored at `z_agl=0` by `t2m_c, td2m_c, u10_ms, v10_ms`.
   - Computes potential temperature `theta_env_k = (T_c + 273.15) * (1000.0 / p_z_hpa) ** 0.2854` where `p_z_hpa = 1013.25 * torch.exp(-z_msl / 8400.0)`.
   - Computes `qv_env_gkg` via Magnus saturation vapor pressure from interpolated temperature and RH (anchored by `td2m_c` at `z_agl=0`).
   - Returns `{"z_agl_m": z_agl, "u_prof_ms": ..., "v_prof_ms": ..., "theta_env_k": ..., "qv_env_gkg": ...}` all float32 on `device`.

3. `class Cambridge3DConvectiveSolver`:
   - `__init__(self, ny: int = 560, nx: int = 560, nz: int = 32, dx: float = 150.0, dz: float = 125.0, device: str | torch.device = "cuda")`:
     - Precomputes 2D horizontal FFT wavenumber squared grid `k2_xy = kx^2 + ky^2` (`torch.fft.rfftfreq(nx, d=dx) * 2 * pi`, `torch.fft.fftfreq(ny, d=dx) * 2 * pi`) on `device` for fast spectral pressure-Poisson projection & Scorer-parameter lee-wave dispersion!
   - `solve_timestep(self, forcing: BoundaryForcing3D, n_steps: int = 18, dt: float = 12.0) -> dict[str, torch.Tensor]`:
     - Runs a stable, physically grounded **3D Boussinesq Perturbation + Spectral Pressure-Projection + Sea-Breeze Front + Convective Roll Street + Linear/Nonlinear Scorer Wave** integration on GPU (`(NZ, NY, NX)` tensors, using `torch.no_grad()`):
     - **A. Terrain-Following Orographic & Lee-Wave Vertical Velocity `w_wave_3d (NZ, NY, NX)`**:
       - Compute terrain gradient `dz_dx`, `dz_dy` (note row 0 is North, row NY-1 is South -> `dy` northward is `-(dem[r+1]-dem[r-1])/(2*dx)`).
       - Surface kinematic boundary condition `w_oro_sfc = u_low * dz_dx + v_low * dz_dy`.
       - Compute Brunt-Väisälä frequency squared `N2 = (9.80665 / theta_env_k) * d(theta_env_k)/dz` clamped to `[1e-5, 6e-4]`.
       - In 2D horizontal Fourier space (`rfft2`), propagate `w_oro_sfc` upward across all `NZ` levels using vertical decay/trapped lee-wave phase `m2 = N2_mean(z) / (U_mag(z)^2 + 1.0) - k2_xy`:
         - For `k2_xy > N2/U^2` (evanescent small hills): exponential decay `exp(-sqrt(k2_xy - N2/U^2) * z)`.
         - For resonant lee-wave band (`k2_xy < N2/U^2` when `U_mag > 6 m/s` and stable capping layer above BL): trapped wave oscillation `cos(sqrt(N2/U^2 - k2_xy) * z) * exp(-z / 3500.0)`.
     - **B. Wash / North Sea & Fenland Density-Current Sea-Breeze Convergence Front**:
       - When northern/northeastern background wind component or land-Fen thermal gradient `(T_upland - T_fen > 1.0°C)` exists, compute horizontal virtual potential temperature gradient `grad(theta_v)` across the 150m grid, creating baroclinic solenoidal inflow acceleration `du_sb/dt = -g/theta0 * H_sb * d(theta_pert)/dx`, `dv_sb/dt = -g/theta0 * H_sb * d(theta_pert)/dy` in the lowest `6` levels (`0..750m`), sharpening frontogenesis convergence `- (du/dx + dv/dy)` along the Ely Fen-edge / Newmarket / Cambridge line!
     - **C. 3D Boussinesq Thermal Plume & Horizontal Convective Roll (Cloud Street) Stepping (`n_steps` steps of `dt` seconds)**:
       - State perturbations: `u_p, v_p, w_p, th_p, qv_p` of shape `(NZ, NY, NX)` initialized at zero (with surface flux injection into `z=0,1`).
       - At each step:
         1. Inject surface sensible heat `H / (rho * cp * dz)` into `th_p[0]` and latent heat moisture flux into `qv_p[0]`, plus deterministic micro-scale heterogeneity from `z0_m` and `sensible_flux_wm2` spatial anomalies (no unseeded random noise unless `torch.Generator` seeded at 42 so runs are reproducible!).
         2. Semi-Lagrangian or upwind/central horizontal advection + vertical subgrid turbulent diffusion (`K_h`, `K_z` Smagorinsky-Deardorff eddy diffusivity proportional to local shear & buoyancy).
         3. Buoyancy acceleration: `dw = dt * 9.80665 * (th_p / forcing.theta_env_k + 0.00061 * qv_p)`.
         4. **3D Spectral Incompressibility / Pressure-Poisson Projection** (via 2D horizontal `rfft2` + tridiagonal / vertical cumulative continuity + `irfft2`, or Helmholtz spectral projection) so horizontal convergence `- (du_p/dx + dv_p/dy)` directly drives organized updraft plumes & **cloud-street roll bands** aligned with the BL wind shear vector!
         5. Sponge damping in top 4 levels (`z > 3300m`) and `w_p[0] = 0` at ground.
     - **D. Output 2D & 3D Soaring Diagnostics (all float32 tensors on `device`)**:
       - Combine resolved 3D LES vertical velocity + subgrid Deardorff convective plume core scale + wave/orographic velocity into comprehensive pilot fields:
       - `"wstar_fpm"`: `(NY, NX)` peak convective thermal updraft velocity in BL (ft/min, `0..700`).
       - `"seabreeze_conv_fpm"`: `(NY, NX)` dedicated **Sea-Breeze, Fen-Front & Ridge Convergence Lift** at `250–750m` AGL (ft/min, `-250..+300`).
       - `"cloud_street_idx"`: `(NY, NX)` **Horizontal Convective Roll / Cloud-Street Alignment Index** `[0.0 .. 1.0]` computed from BL wind-aligned longitudinal roll coherence & Weckwerth instability parameter (`-zi / L_obukhov` in `[3..25]` + BL wind `>= 5 m/s` + directional shear `< 30°`).
       - `"wave_lift_fpm"`: `(NY, NX)` **Upper-Level Trapped Lee-Wave Lift** at `1,500–3,500m` (`5,000–11,500 ft`) in ft/min (`-300..+400`).
       - `"hglider_ft"`: `(NY, NX)` 3D-resolved usable thermalling ceiling (ft MSL) where total upward climb exceeds `150 fpm` below capping inversion & LCL.
       - `"cubase_ft"`: `(NY, NX)` 3D-resolved LCL / cumulus condensation base (ft MSL) where rising 3D parcel `qv` reaches saturation `q_sat(T_parcel, p_z)`.
       - `"cu_depth_m"`: `(NY, NX)` cumulus cloud vertical thickness `max(0, z_top_parcel - z_lcl)` (m) — flags blue thermals (`0`), prime Cu (`150..900m`), and overdevelopment/spreadout risk (`>1200m`).
       - `"w_3d_fpm"`: `(NZ, NY, NX)` full 32-level 3D vertical velocity cube (ft/min) for vertical cross-sections and point soundings!
       - `"theta_3d_k"`: `(NZ, NY, NX)` full 32-level potential temperature cube (K).
