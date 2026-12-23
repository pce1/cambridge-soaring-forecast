import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CrossSection, DayChart, Sounding } from './charts.jsx';
import { bandColor, decode, diffLayer, distanceKm, fmt, LANDCOVER, LAYER_GROUPS, LAYERS, loadPixels, PRESET_TASKS } from './layers.js';
import ThermalChart from './ThermalChart.jsx';
import { extractThermalsBrowser, parseIgcBrowser } from './utils/igcBrowserParser.js';
import { daySummary } from './xc.js';

const L = window.L;
const DATA = `${import.meta.env.BASE_URL}soaring_data`;
const OUR = 'var(--blue)';
const RASP = 'var(--orange)';
const TABS = [['spot', 'Forecast'], ['sounding', 'Sounding'], ['task', 'Task'], ['flight', 'Flight log'], ['accuracy', 'Accuracy']];

const shortName = (s) => s.code === 'GRW' ? 'Grafham Water' : (s.name.match(/\((?![A-Z]{4}\))([^)]+)\)/)?.[1] || s.name)
  .replace(/ \([A-Z]{4}\)| Gliding Club| City Airport| Airfield| \/.*| Chalk Hills| Heath.*| Cathedral|RAF /g, '');
const longDay = (d) => new Date(`${d}T12:00Z`).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
const getJson = async (file) => {
  const r = await fetch(`${DATA}/${file}`);
  if (!r.ok) throw new Error(`${file}: ${r.status}`);
  return r.json();
};

function cellAt(domain, lat, lon) {
  const row = Math.floor((domain.lat_north - lat) / domain.dlat);
  const col = Math.floor((lon - domain.lon_west) / domain.dlon);
  return row >= 0 && row < domain.ny && col >= 0 && col < domain.nx ? row * domain.nx + col : null;
}

export default function SoaringViewer() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [day, setDay] = useState('');
  const [hour, setHour] = useState('1300');
  const [layerKey, setLayerKey] = useState('wstar');
  const [source, setSource] = useState('ours'); // ours | rasp | diff
  const [cube, setCube] = useState(null);
  const [opacity, setOpacity] = useState(0.85);
  const [showWind, setShowWind] = useState(true);
  const [showSites, setShowSites] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [tab, setTab] = useState('spot');
  const [spot, setSpot] = useState({ code: 'GRL' });
  const [hover, setHover] = useState(null);
  const [addPoints, setAddPoints] = useState(false);
  const [task, setTask] = useState([]);
  const [flight, setFlight] = useState(null);

  const mapDiv = useRef(null);
  const map = useRef(null);
  const groups = useRef({});
  const overlay = useRef(null);
  const cubes = useRef({});
  const live = useRef({});

  useEffect(() => {
    let off = false;
    (async () => {
      try {
        const meta = await getJson('forecast_meta.json');
        // The forecast file states which value range is packed into each raster channel
        for (const [raster, channels] of Object.entries(meta.raster_channels ?? {})) {
          for (const c of channels) {
            const l = Object.values(LAYERS).find((x) => x.raster === raster && x.ch === c.channel);
            if (l) Object.assign(l, { min: c.vmin, max: c.vmax });
          }
        }
        const [ground, rasp, metar, stations] = await Promise.all([
          loadPixels(`${DATA}/rasters/static_150m.webp`, meta.domain.nx, meta.domain.ny),
          getJson('rasp_uk2_comparison.json').catch(() => null),
          getJson('metar_scorecard.json').catch(() => null),
          getJson('station_results.json').catch(() => null),
        ]);
        if (off) return;
        // Sites beyond the map edge only hold values copied from the nearest edge cell
        const sites = meta.sites.filter((s) => cellAt(meta.domain, s.lat, s.lon) != null).map((s) => ({ ...s, label: shortName(s) }));
        const today = new Date().toISOString().slice(0, 10);
        setData({ meta, ground, rasp, metar, stations, sites, today });
        setDay(meta.dates.includes(today) ? today : meta.dates[0]);
      } catch (e) {
        if (!off) setError(e.message);
      }
    })();
    return () => { off = true; };
  }, []);

  useEffect(() => {
    if (!data || !day) return undefined;
    const key = `${day}_${hour}`;
    let off = false;
    const { nx, ny } = data.meta.domain;
    const get = (g) => loadPixels(`${DATA}/rasters/${key}_${g}.webp`, nx, ny);
    cubes.current[key] ||= Promise.all([get('A'), get('B'), get('C'),
      data.meta.raster_channels?.D ? get('D').catch(() => null) : null]).then(([A, B, C, D]) => ({ A, B, C, D }));
    cubes.current[key].then((c) => { if (!off) setCube({ ...c, static: data.ground }); })
      .catch((e) => { delete cubes.current[key]; if (!off) setError(e.message); });
    return () => { off = true; };
  }, [data, day, hour]);

  useEffect(() => {
    if (!playing || !data) return undefined;
    const t = setInterval(() => setHour((h) => data.meta.hours[(data.meta.hours.indexOf(h) + 1) % data.meta.hours.length]), 1100);
    return () => clearInterval(t);
  }, [playing, data]);

  const layer = LAYERS[layerKey];
  const raspGrid = layer.rasp ? data?.rasp?.days?.[day]?.[hour]?.[layer.rasp] : null;
  const mode = raspGrid ? source : 'ours';
  const drawn = mode === 'diff' ? diffLayer(layer) : layer;

  const read = useCallback((key, idx) => {
    const l = LAYERS[key];
    return cube?.[l.raster] ? decode(l, cube[l.raster][idx * 4 + l.ch]) : null;
  }, [cube]);

  useEffect(() => { live.current = { read, addPoints }; }, [read, addPoints]);

  // Map, created once
  useEffect(() => {
    if (!data || !mapDiv.current) return undefined;
    const { domain } = data.meta;
    const bounds = [[domain.lat_south, domain.lon_west], [domain.lat_north, domain.lon_east]];
    const m = L.map(mapDiv.current, { minZoom: 8, maxZoom: 14, zoomSnap: 0.25 }).fitBounds(bounds);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { attribution: '&copy; OpenStreetMap contributors', className: 'base-tiles' }).addTo(m);
    // Multiply keeps roads and place names readable through the colour
    m.createPane('weather').style.cssText += 'z-index:350;mix-blend-mode:multiply;pointer-events:none';
    overlay.current = L.imageOverlay('data:image/gif;base64,R0lGODlhAQABAAAAACw=', bounds, { pane: 'weather', className: 'weather-image' }).addTo(m);
    L.rectangle(bounds, { color: '#666', weight: 1, fill: false, interactive: false }).addTo(m);
    ['wind', 'task', 'flight', 'sites', 'pin'].forEach((g) => { groups.current[g] = L.layerGroup().addTo(m); });
    m.on('mousemove', ({ latlng }) => {
      const idx = cellAt(domain, latlng.lat, latlng.lng);
      setHover(idx == null ? null : idx);
    });
    m.on('mouseout', () => setHover(null));
    m.on('click', ({ latlng }) => {
      const idx = cellAt(domain, latlng.lat, latlng.lng);
      if (idx == null) return;
      if (live.current.addPoints) setTask((t) => [...t, { name: `Point ${t.length + 1}`, lat: latlng.lat, lon: latlng.lng }]);
      else setSpot({ lat: latlng.lat, lon: latlng.lng });
    });
    map.current = m;
    return () => { m.remove(); map.current = null; };
  }, [data]);

  useEffect(() => {
    if (!data || !cube || !overlay.current) return;
    const { nx, ny } = data.meta.domain;
    const src = cube[layer.raster];
    if (!src) return;
    const cv = document.createElement('canvas');
    cv.width = nx;
    cv.height = ny;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(nx, ny);
    const rgb = Object.fromEntries(drawn.colors.map((c) => [c, [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16))]));
    const n = data.rasp?.nx;
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++) {
        const p = (r * nx + c) * 4;
        let v = decode(layer, src[p + layer.ch]);
        if (mode !== 'ours') {
          const rv = raspGrid[Math.floor((r / ny) * n)][Math.floor((c / nx) * n)];
          v = mode === 'rasp' ? rv : v - rv;
        }
        img.data.set(rgb[bandColor(drawn, v)], p);
        img.data[p + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    overlay.current.setUrl(cv.toDataURL());
  }, [data, cube, layer, drawn, mode, raspGrid]);

  useEffect(() => { overlay.current?.setOpacity(opacity); }, [opacity, data]);

  useEffect(() => {
    const g = groups.current.wind;
    if (!g || !data) return;
    g.clearLayers();
    const grid = data.meta.barb_grid;
    const v = grid?.vectors?.[day]?.[hour];
    if (!showWind || !v) return;
    for (let i = 1; i < grid.lats.length; i += 3) {
      for (let j = 1; j < grid.lons.length; j += 3) {
        const html = `<div class="wind"><svg viewBox="0 0 24 24" style="transform:rotate(${v.dir[i][j] + 180}deg)"><path d="M12 21V4M7 9l5-6 5 6" /></svg><span>${Math.round(v.spd[i][j])}</span></div>`;
        L.marker([grid.lats[i], grid.lons[j]], { interactive: false, icon: L.divIcon({ className: '', iconSize: [40, 22], html }) }).addTo(g);
      }
    }
  }, [data, day, hour, showWind]);

  useEffect(() => {
    const g = groups.current.sites;
    if (!g || !data) return;
    g.clearLayers();
    if (!showSites) return;
    data.sites.forEach((s) => {
      const main = s.type === 'gliding';
      const on = s.code === spot.code;
      const mk = L.circleMarker([s.lat, s.lon], { radius: main || on ? 7 : 5, weight: 2, color: '#fff', fillOpacity: 1, fillColor: on ? '#257de0' : main ? '#191919' : '#666' }).addTo(g);
      mk.bindTooltip(s.label, { permanent: main || on, direction: 'top', offset: [0, -6], className: 'site-label' });
      mk.on('click', (e) => {
        L.DomEvent.stopPropagation(e);
        if (live.current.addPoints) setTask((t) => [...t, { name: s.label, lat: s.lat, lon: s.lon }]);
        else setSpot({ code: s.code });
      });
    });
  }, [data, showSites, spot]);

  useEffect(() => {
    const g = groups.current.pin;
    if (!g) return;
    g.clearLayers();
    if (spot.lat) L.circleMarker([spot.lat, spot.lon], { radius: 8, weight: 3, color: '#fff', fillColor: '#257de0', fillOpacity: 1, interactive: false }).addTo(g);
  }, [spot, data]);

  useEffect(() => {
    const g = groups.current.task;
    if (!g) return;
    g.clearLayers();
    if (task.length > 1) {
      const pts = task.map((p) => [p.lat, p.lon]);
      L.polyline(pts, { color: '#fff', weight: 6, interactive: false }).addTo(g);
      L.polyline(pts, { color: '#191919', weight: 3, interactive: false }).addTo(g);
    }
    task.forEach((p) => L.circleMarker([p.lat, p.lon], { radius: 5, color: '#191919', weight: 2, fillColor: '#fff', fillOpacity: 1, interactive: false }).addTo(g));
  }, [task, data]);

  useEffect(() => {
    const g = groups.current.flight;
    if (!g) return;
    g.clearLayers();
    if (!flight?.fixes) return;
    L.polyline(flight.fixes.filter((_, i) => i % 5 === 0).map((f) => [f.lat, f.lon]), { color: '#6a4ce2', weight: 2.5, interactive: false }).addTo(g);
    flight.climbs.forEach((c) => L.circleMarker([c.lat, c.lon], { radius: 6, color: '#fff', weight: 2, fillColor: '#6a4ce2', fillOpacity: 1 })
      .bindTooltip(`Climbed at ${c.observed_climb_fpm} ft/min to ${c.observed_ceiling_ft.toLocaleString('en-GB')} ft`).addTo(g));
  }, [flight, data]);

  const place = useMemo(() => {
    if (!data) return null;
    const site = data.sites.find((s) => s.code === spot.code);
    if (site) return { ...site, idx: cellAt(data.meta.domain, site.lat, site.lon), near: site };
    const near = data.sites.reduce((a, b) => (distanceKm(spot, b) < distanceKm(spot, a) ? b : a));
    return { ...spot, idx: cellAt(data.meta.domain, spot.lat, spot.lon), near, label: `${distanceKm(spot, near).toFixed(1)} km from ${near.label}`, picked: true };
  }, [data, spot]);

  const profile = useMemo(() => {
    if (!data || !cube || task.length < 2) return null;
    const samples = [];
    let km = 0;
    let outside = false;
    task.slice(1).forEach((b, leg) => {
      const a = task[leg];
      const len = distanceKm(a, b);
      for (let i = 0; i <= 30; i++) {
        const f = i / 30;
        const idx = cellAt(data.meta.domain, a.lat + f * (b.lat - a.lat), a.lon + f * (b.lon - a.lon));
        if (idx == null) { outside = true; continue; }
        samples.push({ km: km + f * len, ground: read('terrain', idx) * 3.28084, hglider: read('hglider', idx), cubase: read('cubase', idx), wstar: read('wstar', idx) });
      }
      km += len;
    });
    if (!samples.length) return null;
    const mean = (k) => samples.reduce((s, x) => s + x[k], 0) / samples.length;
    return { samples, km, outside, wstar: mean('wstar'), hglider: mean('hglider') };
  }, [data, cube, task, read]);

  if (error) return <div className="splash"><strong>The forecast could not be loaded.</strong><span>{error}</span></div>;
  if (!data) return <div className="splash">Loading forecast…</div>;

  const { meta, rasp, metar, stations, sites, today } = data;
  const last = meta.dates.at(-1);
  const hasRasp = Object.keys(rasp?.days ?? {}).length > 0;
  const expired = last < today;
  const now = place.near.timeline[day][hour];
  const series = meta.hours.map((h) => place.near.timeline[day][h]);
  const raspDay = rasp?.sites?.[place.near.code]?.[day];
  // Theoretical cross-country distance per day at the chosen site
  const xc = Object.fromEntries(meta.dates.map((d) => [d, daySummary(place.near.timeline[d], meta.hours, place.near.elev_ft)]));
  const raspVals = (k) => meta.hours.map((h) => raspDay?.[h]?.[k] ?? null);
  const at = (key) => (place.picked ? read(key, place.idx) : now[key]);
  const readout = hover == null || !cube ? null : hover;

  const openFlight = async (file) => {
    if (!file) return;
    const parsed = parseIgcBrowser(await file.text());
    if (parsed.fixes.length < 20) { setFlight({ name: file.name, problem: 'No usable position records were found in this file.' }); return; }
    setFlight({ name: file.name, ...parsed, climbs: extractThermalsBrowser(parsed.fixes) });
    map.current.fitBounds(L.latLngBounds(parsed.fixes.map((f) => [f.lat, f.lon])), { padding: [30, 30] });
  };

  return (
    <div className="app">
      <header>
        <div className="brand"><h1>Cambridge Soaring Forecast</h1><span>Experimental 150 m forecast. Not for flight-safety decisions</span></div>
        <div className="seg" role="group" aria-label="Day">
          {meta.dates.map((d) => <button key={d} className={d === day ? 'on' : ''} onClick={() => setDay(d)} title={`Theoretical cross-country distance at ${place.near.label}`}>{d === today ? 'Today' : longDay(d)}<small>{xc[d].km} km</small></button>)}
        </div>
        <div className="hours">
          <button className="play" onClick={() => setPlaying((p) => !p)}>{playing ? 'Pause' : 'Play'}</button>
          <div className="seg" role="group" aria-label="Hour, UTC">
            {meta.hours.map((h) => <button key={h} className={h === hour ? 'on' : ''} onClick={() => { setPlaying(false); setHour(h); }}>{h.slice(0, 2)}</button>)}
          </div>
          <span>UTC</span>
        </div>
      </header>

      {expired && (
        <div className="expired" role="alert">
          <strong>⚠ Out of date.</strong> This forecast covers {longDay(meta.dates[0])} to {longDay(last)} and was made on {longDay(meta.generated_utc.slice(0, 10))}. Do not plan a flight with it.
        </div>
      )}

      <main>
        <nav>
          {LAYER_GROUPS.map((g) => {
            const keys = g.keys.filter((k) => LAYERS[k].raster !== 'D' || cube?.D);
            return (
              <section key={g.title}>
                <h2>{g.title}</h2>
                {keys.map((k) => <button key={k} className={k === layerKey ? 'on' : ''} onClick={() => setLayerKey(k)}>{LAYERS[k].name}<span>{LAYERS[k].unit}</span></button>)}
              </section>
            );
          })}
          <section>
            <h2>Map</h2>
            <label><input type="checkbox" checked={showWind} onChange={(e) => setShowWind(e.target.checked)} /> Wind arrows (kt)</label>
            <label><input type="checkbox" checked={showSites} onChange={(e) => setShowSites(e.target.checked)} /> Sites</label>
            <label className="range">Colour strength<input type="range" min="0.3" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
          </section>
          <p className="note credits">Not checked against flights. Weather data: Met Office (open-data archive) and DWD via Open-Meteo. Land cover: ESA WorldCover. Terrain: Terrain Tiles on AWS.</p>
        </nav>

        <div className="map">
          <div ref={mapDiv} className="leaflet-host" />
          {hasRasp && <div className="source seg" role="group" aria-label="Forecast shown">
            {[['ours', 'Our 150 m'], ['rasp', 'RASP 2 km'], ['diff', 'Difference']].map(([k, n]) => (
              <button key={k} className={mode === k ? 'on' : ''} disabled={k !== 'ours' && !raspGrid} title={k !== 'ours' && !raspGrid ? 'RASP has no data for this layer, day or hour' : ''} onClick={() => setSource(k)}>{n}</button>
            ))}
          </div>}
          <div className="legend">
            <div><strong>{layer.name}</strong>{mode === 'rasp' && ', RASP'}{mode === 'diff' && ', ours minus RASP'} <span>{layer.unit}</span></div>
            <div className="bands">{drawn.colors.map((c) => <i key={c} style={{ background: c }} />)}</div>
            <div className="edges">{drawn.edges.map((e) => <span key={e}>{mode === 'diff' && e > 0 ? '+' : ''}{e.toLocaleString('en-GB')}</span>)}</div>
            <div className="readout">
              {readout == null ? 'Point at the map to read values' : <><b>{fmt(layer, read(layerKey, readout))} {layer.unit}</b> ours · {LANDCOVER[Math.min(6, data.ground[readout * 4 + 2])]}, {fmt(LAYERS.terrain, read('terrain', readout))} m</>}
            </div>
          </div>
        </div>

        <aside>
          <div className="tabs" role="tablist">{TABS.map(([k, n]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{n}</button>)}</div>
          <div className="panel">
            {(tab === 'spot' || tab === 'sounding') && (
              <div className="place">
                <select value={place.picked ? '' : place.code} onChange={(e) => setSpot({ code: e.target.value })} aria-label="Site">
                  {place.picked && <option value="">{place.label}</option>}
                  {sites.map((s) => <option key={s.code} value={s.code}>{s.label}</option>)}
                </select>
                <span>{longDay(day)}, {hour.slice(0, 2)}:00 UTC</span>
              </div>
            )}

            {tab === 'spot' && <>
              <dl className="tiles">
                {['wstar', 'hglider', 'cubase', 'blwind_kt'].map((k) => {
                  const rv = raspDay?.[hour]?.[LAYERS[k].rasp];
                  return <div key={k}><dt>{LAYERS[k].name}</dt><dd>{fmt(LAYERS[k], Math.round(at(k)))} <small>{LAYERS[k].unit}{k === 'blwind_kt' && ` from ${String(Math.round(now.blwind_dir)).padStart(3, '0')}°`}</small></dd>{hasRasp && <small>{rv == null ? 'No RASP value' : `RASP ${fmt(LAYERS[k], Math.round(rv))}`}</small>}</div>;
                })}
              </dl>
              {place.picked && <p className="note">RASP values and the charts below are for {place.near.label}, the nearest site.</p>}
              <p className="daysum"><b>{xc[day].km} km</b> theoretical cross-country distance{xc[day].km > 0 && <>, soarable {xc[day].soarable[0].slice(0, 2)}:00 to {Number(xc[day].soarable.at(-1).slice(0, 2)) + 1}:00 UTC, best average climb {xc[day].bestClimbKt} kt, climbs usable to {(Math.round((Math.max(...xc[day].perHour.map((h) => h.topFtAgl)) + place.near.elev_ft) / 100) * 100).toLocaleString('en-GB')} ft</>}</p>
              <ThermalChart hours={meta.hours} rows={series} elevFt={place.near.elev_ft} hour={hour} onHour={setHour} />
              <DayChart title="Thermal strength" unit="ft/min" bars floor={200} hours={meta.hours} hour={hour} onHour={setHour}
                series={[{ name: 'Ours', color: OUR, values: series.map((s) => s.wstar) }, ...(raspDay ? [{ name: 'RASP', color: RASP, values: raspVals('wstar') }] : [])]} />
              <DayChart title="Cloudbase" unit="ft AMSL" floor={2000} hours={meta.hours} hour={hour} onHour={setHour}
                series={[{ name: 'Ours', color: OUR, values: series.map((s) => s.cubase) }, ...(raspDay ? [{ name: 'RASP', color: RASP, values: raspVals('zsfclcl') }] : [])]} />
              <p className="note">Thermals are worked out from the ground heating and the temperature profiles in the Met Office and German 2 km models. Zero means the ground is not warming the air. The distance is theory for a Standard-class glider on an out-and-return: an hour counts when lift reaches 3,000 ft above the ground and the average climb is at least 1.5 kt. Not yet checked against flights.</p>
            </>}

            {tab === 'sounding' && (now.profile
              ? <><Sounding now={now} elevFt={place.near.elev_ft} />{place.picked && <p className="note">Shown for {place.near.label}, the nearest site.</p>}
                <p className="note">A thermal keeps rising while it is warmer than the air around it. Cloud forms at cloudbase if it gets that far.</p></>
              : <p className="note">This forecast has no sounding data.</p>)}

            {tab === 'task' && <>
              <div className="row">
                {PRESET_TASKS.map((t) => <button key={t.name} className="btn" onClick={() => setTask(t.points)}>{t.name}</button>)}
                <button className={`btn ${addPoints ? 'on' : ''}`} onClick={() => setAddPoints((v) => !v)}>{addPoints ? 'Done adding points' : 'Add points on the map'}</button>
                {task.length > 0 && <button className="btn" onClick={() => setTask([])}>Clear task</button>}
              </div>
              {profile ? <>
                <dl className="tiles">
                  <div><dt>Distance</dt><dd>{profile.km.toFixed(0)} <small>km</small></dd></div>
                  <div><dt>Average usable height</dt><dd>{fmt(LAYERS.hglider, profile.hglider)} <small>ft</small></dd></div>
                  <div><dt>Average thermal strength</dt><dd>{fmt(LAYERS.wstar, profile.wstar)} <small>ft/min</small></dd></div>
                </dl>
                <CrossSection samples={profile.samples} totalKm={profile.km} />
                {profile.outside && <p className="note">Part of this task is outside the forecast area and is left out.</p>}
              </> : <p className="note">Choose a task or add at least two points to see heights along the way.</p>}
            </>}

            {tab === 'flight' && <>
              <label className="drop" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); openFlight(e.dataTransfer.files[0]); }}>
                <input type="file" accept=".igc" onChange={(e) => openFlight(e.target.files[0])} />
                <strong>Open an IGC flight log</strong><span>Click, or drop a file here. It stays on this computer.</span>
              </label>
              {flight?.problem && <p className="note warn">⚠ {flight.problem}</p>}
              {flight?.climbs && <>
                <p className="note">{flight.name}: {flight.date ? longDay(flight.date) : 'no date'}, {flight.climbs.length} circling climbs found.{' '}
                  {meta.dates.includes(flight.date) ? 'Forecast values are for the nearest hour on that day.' : 'The loaded forecast does not cover that day, so there is nothing to compare with.'}</p>
                <table><thead><tr><th>Time (UTC)</th><th>Climb, ft/min</th><th>Top, ft</th><th>Forecast, ft/min</th></tr></thead>
                  <tbody>{flight.climbs.map((c) => {
                    const h = `${String(Math.round(c.start_s / 3600)).padStart(2, '0')}00`;
                    const idx = cellAt(meta.domain, c.lat, c.lon);
                    const loaded = flight.date === day && h === hour && idx != null;
                    return <tr key={c.start_s}><td>{new Date(c.start_s * 1000).toISOString().slice(11, 16)}</td><td>{c.observed_climb_fpm}</td><td>{fmt(LAYERS.hglider, c.observed_ceiling_ft)}</td>
                      <td>{loaded ? fmt(LAYERS.wstar, read('wstar', idx)) : meta.dates.includes(flight.date) && meta.hours.includes(h) ? <button className="link" onClick={() => { setDay(flight.date); setHour(h); }}>Show {h.slice(0, 2)}:00</button> : '–'}</td></tr>;
                  })}</tbody></table>
              </>}
            </>}

            {tab === 'accuracy' && <>
              {stations && <section>
                <h3>Tested on real airport readings, a day ahead</h3>
                <p className="note">Average error over {longDay(stations.test_period[0])} {stations.test_period[0].slice(0, 4)} to {longDay(stations.test_period[1])} {stations.test_period[1].slice(0, 4)} at 5 airports. None of this period was used for training.</p>
                <table><thead><tr><th></th><th>Met Office alone</th><th>Average of all models</th><th>Calibrated</th></tr></thead>
                  <tbody>{stations.variables.map((v) => <tr key={v.variable}><td>{v.variable.replace(/ C$/, ', °C').replace(/ kt$/, ', kt')}</td><td>{v.ukmo.toFixed(2)}</td><td>{v.average.toFixed(2)}</td><td><b>{v.calibrated.toFixed(2)}</b></td></tr>)}
                    <tr><td>Summer cloudbase, ft</td><td>{stations.summer_cloudbase.ukmo.mae_ft}</td><td>{stations.summer_cloudbase.average.mae_ft}</td><td><b>{stations.summer_cloudbase.calibrated.mae_ft}</b></td></tr></tbody></table>
                <p className="note warn"><strong>⚠ The map does not use this calibration yet.</strong> It shows the plain average of the Met Office and German 2 km models.</p>
              </section>}
              {metar?.by_source_and_lead?.rasp_uk2 && <section>
                <h3>Daily check against RASP</h3>
                <p className="note">{metar.head_to_head?.ALL?.gpu_150m?.n_matched_hours
                  ? `${metar.head_to_head.ALL.gpu_150m.n_matched_hours} hours compared so far.`
                  : `Nothing to compare yet: ${metar.total_archived_forecasts} RASP forecasts are saved, but none of ours for the same hours.`}</p>
              </section>}
              <section>
                <h3>Not tested</h3>
                <p className="note">Thermal strength, usable height, ridge lift and all detail finer than the weather models have never been checked against flights.</p>
              </section>
            </>}
          </div>
        </aside>
      </main>
    </div>
  );
}
