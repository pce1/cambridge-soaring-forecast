import datetime, json, math, os
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'public' / 'soaring_data'

# Build RASP UK2 2km reprojected comparison JSON for public/soaring_data/rasp_uk2_comparison.json
# Maps the RASP UK2 Lambert Conformal 2km grid onto our Cambridge 84km x 84km domain (at 84x84 = 1km comparison lattice + exact 16 gliding site values!)
with open(HERE / 'cambridge_rasp_uk2.json', 'r') as f:
    rasp = json.load(f)
with open(DATA / 'forecast_meta.json', 'r', encoding='utf-8') as f:
    meta = json.load(f)

# Exact Lambert Conformal Conic forward projection (spherical Earth R=6,370,000m, truelat1=truelat2=60.0, lat0=54.3988, lon0=17.0, center=(-3.3901, 54.3988))
R_E = 6370000.0
phi1 = math.radians(60.0)
phi0 = math.radians(54.3988)
lam0 = math.radians(17.0)
n_lcc = math.sin(phi1)
F_lcc = (math.cos(phi1) * (math.tan(math.pi/4.0 + phi1/2.0) ** n_lcc)) / n_lcc
rho0 = R_E * F_lcc / (math.tan(math.pi/4.0 + phi0/2.0) ** n_lcc)

def lonlat_to_lcc(lon_deg, lat_deg):
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    rho = R_E * F_lcc / (math.tan(math.pi/4.0 + phi/2.0) ** n_lcc)
    theta = n_lcc * (lam - lam0)
    x = rho * math.sin(theta)
    y = rho0 - rho * math.cos(theta)
    return x, y

rcx, rcy = lonlat_to_lcc(-3.3901, 54.3988)
IX0, IY0 = rasp['ix0'], rasp['iy0']

def sample_rasp_bilinear(mat67, lat_deg, lon_deg):
    x, y = lonlat_to_lcc(lon_deg, lat_deg)
    ix = (x - rcx) / 2000.0 + 305.0 / 2.0 - IX0
    iy = (y - rcy) / 2000.0 + 485.0 / 2.0 - IY0
    if ix < 0 or ix >= 66 or iy < 0 or iy >= 66:
        ix = max(0.0, min(65.999, ix))
        iy = max(0.0, min(65.999, iy))
    x0, y0 = int(ix), int(iy)
    fx, fy = ix - x0, iy - y0
    v00 = mat67[y0][x0] or 0.0
    v10 = mat67[y0][x0+1] or 0.0
    v01 = mat67[y0+1][x0] or 0.0
    v11 = mat67[y0+1][x0+1] or 0.0
    return (1-fx)*(1-fy)*v00 + fx*(1-fy)*v10 + (1-fx)*fy*v01 + fx*fy*v11

dom = meta['domain']
# Resample RASP UK2 2km onto a 70x70 regular lat/lon grid (1.2km display cells, nearest/blocky or bilinear to show RASP's native 2km resolution!)
N_CMP = 56  # 56x56 = 1.5km cells (10x coarser than our 560x560 150m grid!)
cmp_lats = [dom['lat_north'] - (i + 0.5) * (dom['lat_north'] - dom['lat_south']) / N_CMP for i in range(N_CMP)]
cmp_lons = [dom['lon_west']  + (j + 0.5) * (dom['lon_east']  - dom['lon_west'])  / N_CMP for j in range(N_CMP)]

# Map day0 -> meta['dates'][0], day1 -> meta['dates'][1]
# Use the date written in each RASP file, not our own first two dates: RASP may still be showing yesterday's run
day_map = {dk: d for dk, d in rasp['dates'].items() if d in meta['dates']}

def utc_hour(date_str, local_hhmm):
    # RASP hours are UK local time; our hours are UTC (they differ by one hour in summer)
    local = datetime.datetime.strptime(date_str + local_hhmm, '%Y-%m-%d%H%M').replace(tzinfo=ZoneInfo('Europe/London'))
    return local.astimezone(datetime.timezone.utc).strftime('%H%M')

cmp_out = {
    'nx': N_CMP,
    'ny': N_CMP,
    'native_res_m': 2000,
    'gpu_res_m': 150,
    'resolution_gain_factor': round((2000.0 / 150.0) ** 2, 1),
    'days': {},
    'sites': {}
}

CMP_PARAMS = ['wstar', 'hglider', 'hbl', 'sfcshf', 'blwindspd', 'zsfclcl', 'stars']
for dk, date_str in day_map.items():
    cmp_out['days'][date_str] = {}
    for hr, pdict in rasp['data'][dk].items():
        hr = utc_hour(date_str, hr)
        cmp_out['days'][date_str][hr] = {}
        for p in CMP_PARAMS:
            mat = pdict.get(p)
            if not mat:
                continue
            grid_56 = []
            for lat_v in cmp_lats:
                row_v = [round(sample_rasp_bilinear(mat, lat_v, lon_v), 1) for lon_v in cmp_lons]
                grid_56.append(row_v)
            cmp_out['days'][date_str][hr][p] = grid_56

# Also extract exact RASP UK2 2km values at all 16 Cambridgeshire sites for direct point-by-point comparison in meteograms!
for site in meta['sites']:
    scode = site['code']
    cmp_out['sites'][scode] = {}
    for dk, date_str in day_map.items():
        cmp_out['sites'][scode][date_str] = {}
        for hr, pdict in rasp['data'][dk].items():
            s_vals = {}
            for p in ['wstar', 'hglider', 'hbl', 'sfcshf', 'sfctemp', 'sfcdewpt', 'blwindspd', 'blwinddir', 'zsfclcl', 'stars']:
                mat = pdict.get(p)
                if mat:
                    s_vals[p] = round(sample_rasp_bilinear(mat, site['lat'], site['lon']), 1)
            cmp_out['sites'][scode][date_str][utc_hour(date_str, hr)] = s_vals

out_path = DATA / 'rasp_uk2_comparison.json'
with open(out_path, 'w') as f:
    json.dump(cmp_out, f, separators=(',', ':'))
print('Saved RASP UK2 2km comparison dataset:', round(os.path.getsize(out_path)/1024, 1), 'KB')
