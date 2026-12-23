# Spec: Colab L4 GPU 32-Level 3D Soaring Pipeline & Data-Cube Exporter (`soaring_engine/run_colab_3d.py`)

Emit ONLY ONE file block: `### FILE: soaring_engine/run_colab_3d.py` wrapped in a ```python ... ``` fenced code block.

## Purpose
Run the complete **Option A 32-Level 3D Cambridge 150m GPU Atmospheric Boundary-Layer, Wash/Fen Sea-Breeze, Cloud-Street Roll & Scorer Lee-Wave Pipeline** (`560 x 560 x 32 = 10,035,200` voxels per timestep) on Google Colab GPU (`NVIDIA L4` or `Tesla T4`), validate against `.igc` glider flight thermals via `soaring_engine.igc_verifier`, and export the full backward-compatible + 3D-enriched `forecast_meta.json` and `201` WebP rasters (`static_150m.webp` + 50 timesteps x 4 RGB groups `A, B, C, D`).

## Required Imports
`os`, `io`, `math`, `json`, `time`, `zipfile`, `datetime`, `concurrent.futures.ThreadPoolExecutor`, `numpy as np`, `requests`, `PIL.Image`, `torch`, `torch.nn.functional as F`, `rasterio`, `rasterio.windows.from_bounds`, `rasterio.enums.Resampling`, plus:
- `from soaring_engine.les3d_cambridge import BoundaryForcing3D, build_3d_profiles_from_levels, Cambridge3DConvectiveSolver`
- `from soaring_engine.igc_verifier import generate_synthetic_cambridge_igc_flight, parse_igc_text, extract_thermals, verify_forecast_against_thermals`

## Requirements & Architecture (`def run_cambridge_3d_gpu_pipeline(out_dir="/content/cambridge_150m_3d/data_pack", existing_meta_path=None) -> str`)

1. **CUDA Verification & 150m Domain Setup**:
   - Require `torch.cuda.is_available()`, print `torch.cuda.get_device_name(0)` and VRAM.
   - Exact domain matching `colab_t4_soaring_engine.py`:
     - `CENTER_LAT, CENTER_LON = 52.2053, 0.1218`
     - `GRID_NX, GRID_NY, NZ, DX_M, DZ_M = 560, 560, 32, 150.0, 125.0`
     - `dlat = DX_M / 111271.0`, `dlon = DX_M / (111271.0 * math.cos(math.radians(CENTER_LAT)))`
     - Row `0` is `LAT_NORTH`, row `559` is `LAT_SOUTH`; col `0` is `LON_WEST`, col `559` is `LON_EAST`.

2. **24m AWS Terrarium DEM + 10m ESA WorldCover COG on GPU**:
   - Same exact 24m Terrarium `z=12` tile mosaic -> Gaussian-filtered `dem_150m`, `dz_dx`, `dz_dy`, `tpi_150m`, `delta_elev`.
   - Same exact 10m ESA WorldCover COG window read (`N51W003` + `N51E000`) -> `bowen_150m`, `sensible_eff_norm`, `z0_150m`, `albedo_150m`, `fen_factor`, `chalk_upland`, `edge_trigger_150m`, `dom_lc`.
   - Save `rasters/static_150m.webp` (`lossless=True`).

3. **Live East Anglia METAR Kalman Bias Assimilation**:
   - Query `https://aviationweather.gov/api/data/metar?ids=EGSC,EGUN,EGUL,EGSS,EGGW&format=json` (with safe `try/except` fallback so transient aviationweather outage never crashes the GPU run).
   - Compute `bias_temp_c` and `bias_dewp_c` (clamped to `[-2.5, +2.5]`) and keep `metar_stations` list.

4. **36-Node Multi-Model 3D Pressure-Level NWP Ensemble (`ukmo_seamless`, `icon_seamless`, `gfs_seamless`)**:
   - `6 x 6 = 36` anchor grid across the `84km x 84km` domain.
   - Fetch surface + 5 pressure levels (`1000hPa, 950hPa, 925hPa, 850hPa, 700hPa`) from `https://api.open-meteo.com/v1/forecast` (`forecast_days=5`, `wind_speed_unit="ms"`):
     - Surface hourly vars: `temperature_2m,dew_point_2m,surface_pressure,cloud_cover_low,precipitation,shortwave_radiation,direct_radiation,wind_speed_10m,wind_direction_10m,wind_speed_80m,wind_direction_80m,boundary_layer_height,soil_moisture_0_to_1cm`
     - Pressure-level hourly vars for `p` in `[1000, 950, 925, 850, 700]`: `temperature_{p}hPa,relative_humidity_{p}hPa,wind_speed_{p}hPa,wind_direction_{p}hPa,geopotential_height_{p}hPa`
     - Note: Use sequential requests with retry/backoff and `timeout=45` so Open-Meteo never rate-limits; if a model omits a pressure-level variable (e.g. `ukmo_seamless` missing `soil_moisture_0_to_1cm`), gracefully fall back to `icon_seamless`/`gfs_seamless` or standard hydrostatic height!

5. **32-Level 3D GPU Boussinesq LES + Sea-Breeze + Lee-Wave Execution (`50` Daylight Timesteps: 5 Days x `0800..1700`)**:
   - Instantiate `solver = Cambridge3DConvectiveSolver(ny=560, nx=560, nz=32, dx=150.0, dz=125.0, device=device)`.
   - For each date in `unique_dates[:5]` and hour `hr` in `range(8, 18)`:
     - Bicubic-upsample calibrated multi-model surface & 5 pressure-level fields (`L=5`) onto `(560, 560)` on GPU, applying METAR bias correction and 150m microscale surface energy balance (`H_150` sensible heat flux, `LE_150 = H_150 / bowen_150m` latent heat flux, `T2m`, `Td2m`, `u10_f`, `v10_f`).
     - Convert pressure-level geopotential heights `z_msl_levels` (`(5, 560, 560)`) to AGL `z_agl_levels = (z_msl_levels - dem_150m[None, :, :]).clamp_min(10.0)`.
     - Call `prof3d = build_3d_profiles_from_levels([1000, 950, 925, 850, 700], z_agl_levels, t_levels_c, rh_levels_pct, u_levels_ms, v_levels_ms, dem_150m, T2m, Td2m, u10_f, v10_f, nz=32, dz=125.0)`.
     - Estimate `wash_delta_k = float(max(0.5, (T2m.mean() - T2m[:80, :].mean()).item() + 1.5))`.
     - Build `forcing = BoundaryForcing3D(dem_m=dem_150m, sensible_flux_wm2=H_150, latent_flux_wm2=LE_150, z0_m=z0_150m, fen_mask=fen_factor, t2m_c=T2m, td2m_c=Td2m, p_sfc_hpa=p_sfc, u_prof_ms=prof3d["u_prof_ms"], v_prof_ms=prof3d["v_prof_ms"], theta_env_k=prof3d["theta_env_k"], qv_env_gkg=prof3d["qv_env_gkg"], wash_ne_breeze_delta_k=wash_delta_k)`.
     - Run `les = solver.solve_timestep(forcing, n_steps=14, dt=10.0)` on the GPU!
     - Extract & fuse 3D fields:
       - `ws_fpm`: blend 3D `les["wstar_fpm"]` with `edge_trigger_150m` and `exp(-0.45 * rain_g)` damping, clamped `[0, 500]`.
       - `seabreeze_fpm = les["seabreeze_conv_fpm"]` (`[-250, 300]`), and keep `ridge_fpm = torch.clamp(seabreeze_fpm, -200.0, 200.0)` for Group B backward compatibility.
       - `street_pct = (les["cloud_street_idx"] * 100.0).clamp(0.0, 100.0)` (`0..100%`).
       - `wave_fpm = les["wave_lift_fpm"].clamp(-300.0, 400.0)`.
       - `cu_ft = les["cubase_ft"].clamp(400.0, 5500.0)`.
       - `hg_ft = torch.maximum(les["hglider_ft"], dem_150m * 3.28084 + 150.0).clamp(300.0, 5000.0)`.
       - `cu_depth_m = les["cu_depth_m"].clamp(0.0, 3000.0)`.
     - Save **4 RGB WebP cubes** (`quality=80, method=4`) per timestep:
       - `{d_str}_{hr:02d}00_A.webp`: `[to_u8(ws_fpm, 0, 500), to_u8(hg_ft, 0, 5000), to_u8(cu_ft, 0, 5500)]`
       - `{d_str}_{hr:02d}00_B.webp`: `[to_u8(ridge_fpm, -200, 200), to_u8(H_150, 0, 250), to_u8(stars, 0, 5)]`
       - `{d_str}_{hr:02d}00_C.webp`: `[to_u8(bl_spd * 1.94384, 0, 40), to_u8(bsr, 0, 15), to_u8(conf, 20, 100)]`
       - `{d_str}_{hr:02d}00_D.webp`: `[to_u8(seabreeze_fpm, -250, 300), to_u8(street_pct, 0, 100), to_u8(wave_fpm, -300, 400)]`
     - Record per-site timeline dict for all `16` `LANDMARKS` (exact same `LANDMARKS` list and per-site fields as `forecast_meta.json`: `wstar, ridge_conv, seabreeze_conv, cloud_street, wave_lift, cu_depth_m, hglider, cubase, sfcshf, blwind_kt, blwind_dir, temp, dewpt, bsratio, confidence, stars, rain, profile`, PLUS `w_3d_fpm`: 16-element list `[round(float(les["w_3d_fpm"][k, r, c].item()), 1) for k in range(0, 32, 2)]` corresponding to `z_agl_3d_m = [0, 250, ..., 3750]`), plus `15x15` `barb_grid`.

6. **IGC Glider Flight Verification (`igc_verification` in `forecast_meta.json`)**:
   - Pick the best convective forecast date among `unique_dates` (highest 1300Z Gransden Lodge `wstar`), generate `igc_text = generate_synthetic_cambridge_igc_flight(best_date, 12)`, parse & extract thermals (`parse_igc_text`, `extract_thermals`), and run `verify_forecast_against_thermals` using a lookup closure querying the 3D GPU grids at `(lat, lon, hour)`!
   - Store `igc_verification` in `forecast_meta.json` including `date`, `pilot`, `glider`, `n_thermals`, `climb_mae_fpm`, `climb_bias_fpm`, `ceiling_mae_ft`, `wind_mae_kt`, `thermals`, `sample_igc_text: igc_text`, and decimated `track` (`[[round(f.lat, 5), round(f.lon, 5), round(f.alt_gnss_m * 3.28084)] for f in parsed["fixes"][::10]]`).

7. **Metadata & Zip Bundle**:
   - Preserve the 4-year multi-season `calibration_mae`, `training_summary` (updating `gpu_device` with actual GPU name + `"32-Level 3D Boussinesq LES + 4-Yr Gated ResNet"` and adding `"les3d_grid": "560x560x32 (10.04M voxels, dx=150m, dz=125m)"`), and `seasonal_mae` (load from `existing_meta_path` if provided, else use the verified 4-year constants).
   - Include palettes & `raster_channels` for `static, A, B, C, D` (adding `seabreeze_conv`, `cloud_street`, `wave_lift` to `palettes`).
   - Write `forecast_meta.json` and bundle `forecast_meta.json` + `rasters/*.webp` into `{out_dir}_bundle.zip`, printing total runtime, voxel throughput, and zip size in MB.
