import { useState } from 'react';

const W = 350;
const L = 42;
const R = 10;
const path = (pts) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
const num = (v) => Math.round(v).toLocaleString('en-GB');

function niceMax(v, floor) {
  const m = Math.max(v, floor);
  const step = 10 ** Math.floor(Math.log10(m)) / 2;
  return Math.ceil(m / step) * step;
}

/* One measure through the day. Our forecast is the bars or first line, RASP the comparison line. */
export function DayChart({ title, unit, hours, series, bars, floor, hour, onHour }) {
  const [hover, setHover] = useState(null);
  const H = 150;
  const T = 10;
  const B = 22;
  const max = niceMax(Math.max(...series.flatMap((s) => s.values.filter((v) => v != null))), floor);
  const slot = (W - L - R) / hours.length;
  const x = (i) => L + slot * (i + 0.5);
  const y = (v) => H - B - (Math.max(0, v) / max) * (H - T - B);
  const at = hover ?? hours.indexOf(hour);
  return (
    <figure className="chart">
      <figcaption>
        <strong>{title}</strong> <span>{unit}</span>
        <div className="key">
          {series.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name} <b>{s.values[at] == null ? '–' : num(s.values[at])}</b></span>)}
          <span className="at">{hours[at]?.slice(0, 2)}:00 UTC</span>
        </div>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} by hour`} onMouseLeave={() => setHover(null)}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} x2={W - R} y1={y(max * f)} y2={y(max * f)} className={f ? 'grid' : 'axis'} />
            <text x={L - 6} y={y(max * f) + 3.5} textAnchor="end">{num(max * f)}</text>
          </g>
        ))}
        <rect x={L + slot * at} y={T} width={slot} height={H - T - B} className="cursor" />
        {series.map((s, k) => (bars && k === 0
          ? s.values.map((v, i) => v > 0 && <path key={i} fill={s.color}
            d={`M${x(i) - 8},${y(0)} V${Math.min(y(0), y(v) + 4)} Q${x(i) - 8},${y(v)} ${x(i) - 4},${y(v)} H${x(i) + 4} Q${x(i) + 8},${y(v)} ${x(i) + 8},${Math.min(y(0), y(v) + 4)} V${y(0)} Z`} />)
          : <path key={s.name} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round"
            d={path(s.values.map((v, i) => [x(i), v == null ? null : y(v)]).filter((p) => p[1] != null))} />))}
        {hours.map((h, i) => (
          <g key={h} onMouseEnter={() => setHover(i)} onClick={() => onHour(h)} style={{ cursor: 'pointer' }}>
            <rect x={L + slot * i} y="0" width={slot} height={H} fill="transparent" />
            <text x={x(i)} y={H - 6} textAnchor="middle" className={h === hour ? 'on' : ''}>{h.slice(0, 2)}</text>
          </g>
        ))}
      </svg>
    </figure>
  );
}

/* Air temperature with height, and the path of a rising thermal. */
export function Sounding({ now, elevFt }) {
  const p = now.profile;
  const H = 300;
  const T = 12;
  const B = 28;
  const M = 3.28084;
  const env = [[now.temp, elevFt], [p.t_950, p.z_950 * M], [p.t_850, p.z_850 * M], [p.t_700, p.z_700 * M]];
  const t0 = Math.floor((Math.min(...env.map((e) => e[0]), now.dewpt) - 2) / 5) * 5;
  const t1 = Math.ceil((now.temp + 3) / 5) * 5;
  const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const y = (ft) => H - B - (Math.min(10000, ft) / 10000) * (H - T - B);
  const base = now.cubase;
  const ticks = [];
  for (let t = t0; t <= t1; t += 5) ticks.push(t);
  return (
    <figure className="chart">
      <figcaption>
        <strong>Temperature with height</strong> <span>°C, height in ft</span>
        <div className="key"><span><i style={{ background: 'var(--orange)' }} />Air</span><span><i style={{ background: 'var(--blue)' }} />Rising thermal</span></div>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Temperature sounding">
        {[0, 2000, 4000, 6000, 8000, 10000].map((ft) => (
          <g key={ft}><line x1={L} x2={W - R} y1={y(ft)} y2={y(ft)} className={ft ? 'grid' : 'axis'} /><text x={L - 6} y={y(ft) + 3.5} textAnchor="end">{num(ft)}</text></g>
        ))}
        {ticks.map((t) => <text key={t} x={x(t)} y={H - 9} textAnchor="middle">{t}</text>)}
        <line x1={L} x2={W - R} y1={y(base)} y2={y(base)} className="mark" />
        <text x={W - R} y={y(base) - 5} textAnchor="end" className="on">Cloudbase {num(base)} ft</text>
        <line x1={L} x2={W - R} y1={y(now.hglider)} y2={y(now.hglider)} className="mark" />
        <text x={L + 4} y={y(now.hglider) - 5} className="on">Usable to {num(now.hglider)} ft</text>
        <path d={path(env.map(([t, f]) => [x(t), y(f)]))} fill="none" stroke="var(--orange)" strokeWidth="2" />
        <path d={path([[x(now.temp + 0.8), y(elevFt)], [x(now.temp + 0.8 - ((base - elevFt) / M / 1000) * 9.8), y(base)]])} fill="none" stroke="var(--blue)" strokeWidth="2" />
      </svg>
    </figure>
  );
}

/* Heights along a planned task. */
export function CrossSection({ samples, totalKm }) {
  const H = 190;
  const T = 10;
  const B = 24;
  const max = niceMax(Math.max(...samples.map((s) => Math.max(s.cubase, s.hglider))), 2000);
  const x = (d) => L + (d / totalKm) * (W - L - R);
  const y = (v) => H - B - (v / max) * (H - T - B);
  const line = (k) => path(samples.map((s) => [x(s.km), y(s[k])]));
  return (
    <figure className="chart">
      <figcaption>
        <strong>Heights along the task</strong> <span>ft</span>
        <div className="key"><span><i style={{ background: 'var(--blue)' }} />Cloudbase</span><span><i style={{ background: 'var(--orange)' }} />Usable height</span><span><i style={{ background: '#a48a64' }} />Ground</span></div>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Task cross-section">
        {[0, 0.5, 1].map((f) => <g key={f}><line x1={L} x2={W - R} y1={y(max * f)} y2={y(max * f)} className={f ? 'grid' : 'axis'} /><text x={L - 6} y={y(max * f) + 3.5} textAnchor="end">{num(max * f)}</text></g>)}
        <path d={`${path(samples.map((s) => [x(s.km), y(Math.max(0, s.ground))]))} L${x(totalKm)},${y(0)} L${L},${y(0)} Z`} fill="#a48a64" />
        <path d={line('cubase')} fill="none" stroke="var(--blue)" strokeWidth="2" />
        <path d={line('hglider')} fill="none" stroke="var(--orange)" strokeWidth="2" />
        <text x={L} y={H - 7}>0 km</text><text x={W - R} y={H - 7} textAnchor="end">{Math.round(totalKm)} km</text>
      </svg>
    </figure>
  );
}
