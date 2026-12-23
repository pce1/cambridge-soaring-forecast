// Client-side FAI .igc Flight Log Parser, Circling Thermal Detector & 150m 3D Forecast Verifier

const EARTH_R_M = 6371000.0;
const FT_PER_M = 3.28084;
const MS_TO_FPM = 196.8504;
const MS_TO_KT = 1.94384;

function parseBCoord(raw, degDigits) {
  const deg = parseInt(raw.slice(0, degDigits), 10);
  const min = parseInt(raw.slice(degDigits, degDigits + 2), 10);
  const thou = parseInt(raw.slice(degDigits + 2, degDigits + 5), 10);
  return deg + (min * 1000 + thou) / 60000.0;
}

export function parseIgcBrowser(text) {
  let date = null;
  let pilot = 'Glider Pilot';
  let glider = 'Sailplane';
  const fixes = [];
  let prevTs = null;
  let dayOffset = 0;

  const lines = (text || '').split(/\r?\n/);
  for (const raw of lines) {
    const line = raw.trim();
    if (!date && line.startsWith('HFDTE')) {
      const m = line.match(/(\d{2})(\d{2})(\d{2})/);
      if (m) date = `20${m[3]}-${m[2]}-${m[1]}`;
    } else if (line.startsWith('HFPLTPILOTINCHARGE:')) {
      pilot = line.slice(19).trim() || pilot;
    } else if (line.startsWith('HFGTYGLIDERTYPE:')) {
      glider = line.slice(16).trim() || glider;
    } else if (line.length >= 35 && line[0] === 'B') {
      const hh = parseInt(line.slice(1, 3), 10);
      const mm = parseInt(line.slice(3, 5), 10);
      const ss = parseInt(line.slice(5, 7), 10);
      if (Number.isNaN(hh) || Number.isNaN(mm) || Number.isNaN(ss)) continue;
      const rawTs = hh * 3600 + mm * 60 + ss;
      if (prevTs !== null && rawTs < prevTs) dayOffset += 86400;
      prevTs = rawTs;

      const ns = line[14];
      const ew = line[23];
      if ((ns !== 'N' && ns !== 'S') || (ew !== 'E' && ew !== 'W')) continue;
      let lat = parseBCoord(line.slice(7, 14), 2);
      if (ns === 'S') lat = -lat;
      let lon = parseBCoord(line.slice(15, 23), 3);
      if (ew === 'W') lon = -lon;

      const pAlt = parseInt(line.slice(25, 30), 10) || 0;
      const gAlt = parseInt(line.slice(30, 35), 10) || 0;
      const altM = gAlt > 0 ? gAlt : pAlt;
      fixes.push({ ts: dayOffset + rawTs, lat, lon, altM });
    }
  }
  return { date, pilot, glider, fixes };
}

export function extractThermalsBrowser(fixes, minDurS = 45, minGainM = 55) {
  if (!fixes || fixes.length < 20) return [];
  const lat0Rad = (fixes[0].lat * Math.PI) / 180;
  const n = fixes.length;
  const xE = new Float64Array(n);
  const yN = new Float64Array(n);
  const smAlt = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    xE[i] = EARTH_R_M * (((fixes[i].lon - fixes[0].lon) * Math.PI) / 180) * Math.cos(lat0Rad);
    yN[i] = EARTH_R_M * (((fixes[i].lat - fixes[0].lat) * Math.PI) / 180);
    let s = 0;
    let c = 0;
    for (let k = Math.max(0, i - 2); k <= Math.min(n - 1, i + 2); k++) {
      s += fixes[k].altM;
      c++;
    }
    smAlt[i] = s / c;
  }

  const hdg = new Float64Array(n);
  const turn = new Float64Array(n);
  for (let i = 0; i < n - 1; i++) {
    hdg[i] = (Math.atan2(xE[i + 1] - xE[i], yN[i + 1] - yN[i]) * 180) / Math.PI;
  }
  hdg[n - 1] = hdg[n - 2];
  for (let i = 1; i < n - 1; i++) {
    let dh = ((hdg[i] - hdg[i - 1] + 540) % 360) - 180;
    const dt = Math.max(1, fixes[i + 1].ts - fixes[i - 1].ts);
    turn[i] = Math.abs(dh) / (dt * 0.5);
  }

  const circling = new Uint8Array(n);
  let j = 0;
  for (let i = 0; i < n - 1; i++) {
    while (j < n - 1 && fixes[j].ts < fixes[i].ts + 25) j++;
    const dt = fixes[j].ts - fixes[i].ts;
    if (dt < 15) continue;
    let sumTurn = 0;
    let pathLen = 0;
    for (let k = i; k < j; k++) {
      sumTurn += turn[k];
      pathLen += Math.hypot(xE[k + 1] - xE[k], yN[k + 1] - yN[k]);
    }
    const meanTurn = sumTurn / Math.max(1, j - i);
    const netDisp = Math.hypot(xE[j] - xE[i], yN[j] - yN[i]);
    const vz = (smAlt[j] - smAlt[i]) / dt;
    if ((meanTurn >= 5.0 || netDisp / Math.max(1, pathLen) < 0.45) && vz > 0.15) {
      for (let k = i; k <= j; k++) circling[k] = 1;
    }
  }

  const thermals = [];
  let idx = 0;
  while (idx < n) {
    if (!circling[idx]) {
      idx++;
      continue;
    }
    const sIdx = idx;
    while (idx < n && circling[idx]) idx++;
    const eIdx = idx - 1;
    const dur = fixes[eIdx].ts - fixes[sIdx].ts;
    const gain = fixes[eIdx].altM - fixes[sIdx].altM;
    if (dur >= minDurS && gain >= minGainM) {
      const avgMs = gain / dur;
      const uDrift = (xE[eIdx] - xE[sIdx]) / dur;
      const vDrift = (yN[eIdx] - yN[sIdx]) / dur;
      const driftKt = Math.hypot(uDrift, vDrift) * MS_TO_KT;
      const driftDir = ((Math.atan2(-uDrift, -vDrift) * 180) / Math.PI + 360) % 360;
      thermals.push({
        start_s: fixes[sIdx].ts,
        end_s: fixes[eIdx].ts,
        duration_s: dur,
        lat: (fixes[sIdx].lat + fixes[eIdx].lat) * 0.5,
        lon: (fixes[sIdx].lon + fixes[eIdx].lon) * 0.5,
        base_alt_ft: Math.round(fixes[sIdx].altM * FT_PER_M),
        top_alt_ft: Math.round(fixes[eIdx].altM * FT_PER_M),
        observed_climb_fpm: Math.round(avgMs * MS_TO_FPM),
        observed_ceiling_ft: Math.round(fixes[eIdx].altM * FT_PER_M),
        observed_wind_kt: Number(driftKt.toFixed(1)),
        drift_dir_deg: Math.round(driftDir),
      });
    }
  }
  return thermals;
}

export function generateDemoCambridgeIgc(dateStr = '2026-12-17') {
  const [yyyy, mm, dd] = (dateStr || '2026-12-17').split('-');
  const dte = `${dd || '17'}${mm || '12'}${(yyyy || '2026').slice(2)}`;
  const lat0 = 52.1858;
  const lon0 = -0.1147;
  const cosLat = Math.cos((lat0 * Math.PI) / 180);

  let east = 0;
  let north = 0;
  let altFt = 2500;
  let ts = 12 * 3600 + 900;
  const lines = [
    'ACAM001 Cambridge Gliding Centre 3D Verifier',
    `HFDTE${dte}`,
    'HFPLTPILOTINCHARGE:CGC Gransden 98km Verification',
    'HFGTYGLIDERTYPE:ASW-27B (15m)',
  ];

  const fmtCoord = (val, dg) => {
    const hem = dg === 2 ? (val >= 0 ? 'N' : 'S') : val >= 0 ? 'E' : 'W';
    const tot = Math.round(Math.abs(val) * 60000);
    const d = Math.floor(tot / 60000);
    const m = Math.floor((tot % 60000) / 1000);
    const t = tot % 1000;
    return `${String(d).padStart(dg, '0')}${String(m).padStart(2, '0')}${String(t).padStart(3, '0')}${hem}`;
  };

  const pushFix = () => {
    const lat = lat0 + ((north / EARTH_R_M) * 180) / Math.PI;
    const lon = lon0 + ((east / (EARTH_R_M * cosLat)) * 180) / Math.PI;
    const hh = String(Math.floor(ts / 3600) % 24).padStart(2, '0');
    const mi = String(Math.floor((ts % 3600) / 60)).padStart(2, '0');
    const sc = String(ts % 60).padStart(2, '0');
    const am = String(Math.max(0, Math.round(altFt / FT_PER_M))).padStart(5, '0');
    lines.push(`B${hh}${mi}${sc}${fmtCoord(lat, 2)}${fmtCoord(lon, 3)}A${am}${am}`);
  };

  const thermal = (climbMs, durS, windKt = 16, windFrom = 285) => {
    const omega = (18 * Math.PI) / 180;
    const r = 24 / omega;
    const cx0 = east;
    const cy0 = north - r;
    const base = altFt;
    const wRad = ((windFrom + 180) * Math.PI) / 180;
    const ux = (windKt / MS_TO_KT) * Math.sin(wRad);
    const uy = (windKt / MS_TO_KT) * Math.cos(wRad);
    for (let t = 2; t <= durS; t += 2) {
      east = cx0 + ux * t + r * Math.sin(omega * t);
      north = cy0 + uy * t + r * Math.cos(omega * t);
      altFt = base + climbMs * t * FT_PER_M;
      ts += 2;
      pushFix();
    }
  };

  const glideTo = (tLat, tLon) => {
    const tx = EARTH_R_M * (((tLon - lon0) * Math.PI) / 180) * cosLat;
    const ty = EARTH_R_M * (((tLat - lat0) * Math.PI) / 180);
    const dist = Math.hypot(tx - east, ty - north);
    const steps = Math.max(2, Math.round(dist / 68));
    const sx = east;
    const sy = north;
    for (let s = 1; s <= steps; s++) {
      east = sx + (s / steps) * (tx - sx);
      north = sy + (s / steps) * (ty - sy);
      altFt = Math.max(1150, altFt - 1.52 * FT_PER_M);
      ts += 2;
      pushFix();
    }
  };

  pushFix();
  thermal(1.15, 240);
  glideTo(52.0435, -0.0410); // Royston Chalk Ridge
  thermal(1.32, 260);
  glideTo(52.0908, 0.1319); // Duxford
  thermal(1.25, 240);
  glideTo(52.2415, 0.3760); // Newmarket Heath
  thermal(1.38, 250);
  glideTo(lat0, lon0); // Return to Gransden Lodge
  return lines.join('\n');
}
