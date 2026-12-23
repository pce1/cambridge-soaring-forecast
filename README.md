# Cambridge Soaring Forecast

An experimental thermal-soaring forecast for the 84 km square around Cambridge, UK, drawn on a 150 m grid.

**Live map: https://pce1.github.io/cambridge-soaring-forecast/** (rebuilt every morning at about 06:40 UK time, covering today and the next four days).

> **Experimental.** Thermal strength, usable height and the 150 m detail have never been checked against real flights. Do not use this for flight-safety decisions. Use official aviation weather products for those.

## What it shows
Thermal strength, usable height, cumulus cloudbase, wind in the thermal layer, ridge lift, ground heating and model agreement, hour by hour from 08:00 to 17:00 UTC. Click anywhere on the map for a day chart and a temperature sounding. You can also draw a task or open your own IGC flight log to compare it with the forecast.

## How it works
1. `soaring_engine/ukv_native.py` reads the Met Office UKV model straight from the Met Office's open-data archive, at its full 2 km grid: its own surface heat flux, cloud layers, and temperature and wind on 50 height levels up to 4 km. It reads only the Cambridge square of each file, and covers roughly the next two days.
   `soaring_engine/nwp_fetch.py` downloads DWD ICON-D2 (and a coarser copy of the Met Office model for the later days) through the Open-Meteo API, on a 15 x 15 grid about 6 km apart.
2. `soaring_engine/blphysics.py` works out, for each grid point and hour:
   - the depth of the convective layer, by lifting a surface parcel through the model's temperature profile;
   - thermal strength (the convective velocity scale W*) from that depth and the model's own surface heat flux. If the ground is not heating the air, thermals are zero;
   - cloudbase, from the lifting condensation level of the mixed-layer air.
3. `soaring_engine/local_forecast.py` averages the two models, interpolates to 150 m, adjusts ground heating by land cover (ESA WorldCover) and heights by terrain, and writes the map images.
4. The viewer in `src/` is a React and Leaflet page that reads those images.

It needs no GPU. A run takes about 8 minutes on a desktop PC, nearly all of it the rate-limited download.

## What has been checked, and what has not
- **Checked:** a statistical correction of temperature, dew point and wind was trained on real airport reports (5 airports) and scored on a year it had not seen, a day ahead. It cut the average error by 16 to 22% compared with the Met Office model alone; most of that gain comes from simply averaging several models. Results are in `model/station_results.json`. **The map does not use this correction yet.**
- **Checked:** the physics module has hand-computed tests (`tests/test_blphysics_golden.py`).
- **Not checked:** thermal strength, usable height, ridge lift, and all detail finer than the weather models. There is no comparison with flights yet.
- The Met Office model is used at 2 km for about the first two days. The German model, and all later days, are sampled every 6 km.
- "Usable height" equal to the ground height means there are no usable thermals.

## Run it yourself
Needs Python 3.12 with `numpy`, `pillow`, `requests`, `h5py`, `fsspec`, `aiohttp` and `pyproj`, and Node.js for the viewer.

```
python -m soaring_engine.local_forecast     # builds the forecast into public/soaring_data
npm install
npm run dev -- --port 5180                  # opens the viewer at http://127.0.0.1:5180
python -m pytest tests                      # runs the tests
```

`specs/` holds the written specifications the code was generated from. Most of the engine code was written by an AI code generator from those specifications and then reviewed and tested. `colab_t4_soaring_engine.py` and `soaring_engine/run_colab_3d.py` are an earlier approach that is no longer used.

## Data sources and credits
- Weather data: the UK Met Office UKV model from the [Met Office open-data archive on AWS](https://registry.opendata.aws/met-office-uk-deterministic/) (Crown copyright, Met Office, CC BY-SA 4.0), and the DWD ICON-D2 model (Deutscher Wetterdienst) through [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).
- Land cover: ESA WorldCover 2021 (CC BY 4.0). Contains modified Copernicus Sentinel data processed by the ESA WorldCover consortium.
- Terrain: Terrain Tiles on AWS (Mapzen).
- Base map: © OpenStreetMap contributors. Map library: Leaflet.
- Airport reports used for testing: Iowa Environmental Mesonet METAR archive.

The Open-Meteo free service is for non-commercial use. No licence has been chosen for the code in this repository yet.
