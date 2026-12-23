"""GPU atmospheric physics and IGC flight-verification components."""

from .igc_verifier import (
    IgcFix,
    ThermalClimb,
    extract_thermals,
    generate_synthetic_cambridge_igc_flight,
    parse_igc_text,
    verify_forecast_against_thermals,
)
from .metar_scorecard import (
    METAR_STATIONS,
    MetarObs,
    circular_angle_diff_deg,
    extract_gpu_station_forecasts,
    fetch_rasp_station_forecasts,
    lonlat_to_rasp_uk2_ij,
    parse_metar_json,
    parse_rasp_grid_text,
    run_daily_metar_verification,
    sample_bilinear,
    sample_bilinear_circular_deg,
    update_and_score_scorecard,
)

__all__ = [
    "IgcFix",
    "ThermalClimb",
    "extract_thermals",
    "generate_synthetic_cambridge_igc_flight",
    "parse_igc_text",
    "verify_forecast_against_thermals",
    "METAR_STATIONS",
    "MetarObs",
    "circular_angle_diff_deg",
    "extract_gpu_station_forecasts",
    "fetch_rasp_station_forecasts",
    "lonlat_to_rasp_uk2_ij",
    "parse_metar_json",
    "parse_rasp_grid_text",
    "run_daily_metar_verification",
    "sample_bilinear",
    "sample_bilinear_circular_deg",
    "update_and_score_scorecard",
]

try:
    from .les3d_cambridge import (
        BoundaryForcing3D,
        Cambridge3DConvectiveSolver,
        build_3d_profiles_from_levels,
    )

    __all__.extend(
        [
            "BoundaryForcing3D",
            "Cambridge3DConvectiveSolver",
            "build_3d_profiles_from_levels",
        ]
    )
except ImportError:
    pass
