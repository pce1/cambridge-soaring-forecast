import { useState } from 'react';
import { BAND_FT, ceilingFt, climbBands, hourSummary } from './xc.js';

const W = 350;
const L = 42;
const R = 10;
const PT = 44;
const PB = 214;
const H = 284;

const CLIMB_EDGES = [1, 2, 3, 4, 5, 6];
const CLIMB_COLORS = [
  '#ffeee3',
  '#ffd6b8',
  '#ffb78a',
  '#fb9458',
  '#ee7426',
  '#c94d12',
  '#8f310b',
];
const CLIMB_LABELS = ['<1', '1', '2', '3', '4', '5', '6+'];

const CLOUD_ROWS = [
  { key: 'cloud_high', label: 'High', y: 4 },
  { key: 'cloud_mid', label: 'Mid', y: 15 },
  { key: 'cloud_low', label: 'Low', y: 26 },
];

function climbColor(kt) {
  const index = CLIMB_EDGES.filter((edge) => edge <= kt).length;
  return CLIMB_COLORS[index];
}

export default function ThermalChart({ hours, rows, elevFt, hour, onHour }) {
  const [hover, setHover] = useState(null);

  const perHour = hours.map((h, i) => {
    const row = rows[i];
    return {
      hour: h,
      row,
      bands: climbBands(row, elevFt, BAND_FT),
      summary: hourSummary(row, elevFt),
    };
  });

  const maxCeil = perHour.reduce((maximum, item) => {
    const ceiling = ceilingFt(item.row);
    if (ceiling === null || !Number.isFinite(ceiling)) {
      return maximum;
    }
    return maximum === null ? ceiling : Math.max(maximum, ceiling);
  }, null) ?? 0;

  const yMax = Math.min(
    12000,
    Math.max(
      4000,
      Math.ceil((Math.max(maxCeil, elevFt + 3000) + 500) / 1000) * 1000,
    ),
  );

  const slot = hours.length ? (W - L - R) / hours.length : 0;
  const x0 = (i) => L + slot * i;
  const centre = (i) => x0(i) + slot / 2;
  const y = (ft) => PB - (ft / yMax) * (PB - PT);
  const gridStep = yMax <= 6000 ? 1000 : 2000;
  const grid = Array.from(
    { length: Math.floor(yMax / gridStep) },
    (_, i) => (i + 1) * gridStep,
  );
  const selectedIndex = hours.indexOf(hour);
  const hasRain = perHour.some((item) => item.row != null && item.row.rain >= 0.1);
  const hasBands = perHour.some((item) => item.bands.length > 0);

  // Fixed-height bands are interpreted as half-open intervals: [lo, hi).
  const hoveredBand = hover
    ? perHour[hover.i]?.bands.find(
      (band) => hover.ft >= band.lo && hover.ft < band.hi,
    )
    : undefined;

  const summaryReadout = (item) => {
    if (!item) {
      return '';
    }
    if (item.bands.length === 0) {
      return `${item.hour.slice(0, 2)}:00 · no thermals`;
    }
    return `${item.hour.slice(0, 2)}:00 · ${item.summary.climbKt.toFixed(1)} kt average · ${Math.round(item.summary.km)} km`;
  };

  let readout = summaryReadout(perHour[selectedIndex]);
  if (hover && perHour[hover.i]) {
    const item = perHour[hover.i];
    if (hoveredBand) {
      readout = `${item.hour.slice(0, 2)}:00 · ${hoveredBand.lo.toLocaleString('en-GB')}–${hoveredBand.hi.toLocaleString('en-GB')} ft · ${hoveredBand.kt.toFixed(1)} kt`;
    } else {
      readout = summaryReadout(item);
    }
  }

  return (
    <figure className="chart thermal-chart">
      <figcaption>
        <strong>Thermal chart</strong>{' '}
        <span>climb in knots, height in ft AMSL</span>
        <div className="key">
          <span className="climb-key">
            {CLIMB_COLORS.map((color, i) => (
              <span key={CLIMB_LABELS[i]}>
                <i style={{ background: color }} />
                {CLIMB_LABELS[i]}
              </span>
            ))}
          </span>
          <span className="at">{readout}</span>
        </div>
      </figcaption>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Expected climb rate by height and hour"
      >
        {hours.map((h, i) => (
          h === hour ? (
            <rect
              key={`selected-${h}`}
              x={x0(i)}
              y="0"
              width={slot}
              height={H - 12}
              fill="#efefec"
            />
          ) : null
        ))}

        {grid.map((ft) => (
          <g key={`grid-${ft}`}>
            <line
              x1={L}
              x2={W - R}
              y1={y(ft)}
              y2={y(ft)}
              stroke="#e2e2df"
            />
            <text x={L - 6} y={y(ft) + 3.5} textAnchor="end">
              {ft.toLocaleString('en-GB')}
            </text>
          </g>
        ))}

        {CLOUD_ROWS.map((cloud) => (
          <text
            key={cloud.key}
            x={L - 6}
            y={cloud.y + 8}
            textAnchor="end"
          >
            {cloud.label}
          </text>
        ))}

        {perHour.map((item) =>
          CLOUD_ROWS.map((cloud) => {
            const cover = item.row?.[cloud.key];
            const hasCover = Number.isFinite(cover) && cover >= 5;
            return (
              <rect
                key={`${item.hour}-${cloud.key}`}
                x={x0(hours.indexOf(item.hour)) + 1}
                y={cloud.y}
                width={slot - 2}
                height="9"
                rx="2"
                fill={hasCover ? '#6b7785' : 'none'}
                fillOpacity={hasCover ? cover / 100 * 0.9 : undefined}
                stroke="#e2e2df"
              />
            );
          }),
        )}

        {perHour.map((item) => {
          const i = hours.indexOf(item.hour);
          return item.bands.map((band) => (
            <rect
              key={`${item.hour}-band-${band.lo}`}
              x={x0(i) + 1}
              y={y(band.hi)}
              width={slot - 2}
              height={Math.max(1, y(band.lo) - y(band.hi) - 1)}
              fill={climbColor(band.kt)}
            />
          ));
        })}

        {perHour.map((item) => {
          if (item.bands.length === 0) {
            return null;
          }
          const i = hours.indexOf(item.hour);
          if (item.row.cu) {
            const ceilingY = y(item.row.cubase);
            return (
              <g key={`${item.hour}-ceiling`}>
                <line
                  x1={x0(i) + 1}
                  x2={x0(i) + slot - 1}
                  y1={ceilingY}
                  y2={ceilingY}
                  stroke="#191919"
                  strokeWidth="2"
                />
                <circle
                  cx={centre(i) - 4}
                  cy={ceilingY - 3}
                  r="3.2"
                  fill="#ffffff"
                  stroke="#6b7785"
                  strokeWidth="1"
                />
                <circle
                  cx={centre(i)}
                  cy={ceilingY - 5}
                  r="4.2"
                  fill="#ffffff"
                  stroke="#6b7785"
                  strokeWidth="1"
                />
                <circle
                  cx={centre(i) + 4}
                  cy={ceilingY - 3}
                  r="3.2"
                  fill="#ffffff"
                  stroke="#6b7785"
                  strokeWidth="1"
                />
              </g>
            );
          }
          return (
            <line
              key={`${item.hour}-ceiling`}
              x1={x0(i) + 1}
              x2={x0(i) + slot - 1}
              y1={y(item.row.bltop)}
              y2={y(item.row.bltop)}
              stroke="#5f5f5f"
              strokeWidth="1.5"
              strokeDasharray="3 2"
            />
          );
        })}

        <rect
          x={L}
          y={y(elevFt)}
          width={W - L - R}
          height={PB - y(elevFt)}
          fill="#a48a64"
        />
        <line
          x1={L}
          x2={W - R}
          y1={PB}
          y2={PB}
          stroke="#c2c2c2"
        />

        {perHour.map((item) => {
          if (
            item.row == null
            || !Number.isFinite(item.row.blwind_kt)
            || !Number.isFinite(item.row.blwind_dir)
          ) {
            return null;
          }
          const i = hours.indexOf(item.hour);
          return (
            <g key={`${item.hour}-wind`}>
              <g
                transform={`translate(${centre(i)} 229) rotate(${item.row.blwind_dir + 180})`}
              >
                <path
                  d="M0 6V-6M-3 -2l3 -4 3 4"
                  fill="none"
                  stroke="#191919"
                  strokeWidth="1.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </g>
              <text x={centre(i)} y="247" textAnchor="middle">
                {Math.round(item.row.blwind_kt)}
              </text>
            </g>
          );
        })}
        <text x={L - 6} y="247" textAnchor="end">kt</text>

        {hasRain ? (
          <>
            {perHour.map((item) => {
              if (item.row == null || !(item.row.rain >= 0.1)) {
                return null;
              }
              const i = hours.indexOf(item.hour);
              return (
                <text
                  key={`${item.hour}-rain`}
                  x={centre(i)}
                  y="261"
                  textAnchor="middle"
                  fill="#1757ac"
                >
                  {item.row.rain.toFixed(1)}
                </text>
              );
            })}
            <text x={L - 6} y="261" textAnchor="end">mm</text>
          </>
        ) : null}

        {hours.map((h, i) => (
          <text
            key={h}
            x={centre(i)}
            y="277"
            textAnchor="middle"
            className={h === hour ? 'on' : ''}
          >
            {h.slice(0, 2)}
          </text>
        ))}

        {!hasBands ? (
          <text
            x={(L + W - R) / 2}
            y={(PT + PB) / 2}
            textAnchor="middle"
            className="on"
          >
            No usable thermals
          </text>
        ) : null}

        {hoveredBand && hover ? (
          <rect
            x={x0(hover.i) + 1}
            y={y(hoveredBand.hi)}
            width={slot - 2}
            height={Math.max(1, y(hoveredBand.lo) - y(hoveredBand.hi) - 1)}
            stroke="#191919"
            strokeWidth="1"
            fill="none"
          />
        ) : null}

        {hours.map((h, i) => (
          <rect
            key={`hit-${h}`}
            x={x0(i)}
            y="0"
            width={slot}
            height={H}
            fill="transparent"
            style={{ cursor: 'pointer' }}
            onClick={() => onHour(h)}
            onMouseMove={(event) => {
              const svg = event.currentTarget.ownerSVGElement;
              if (!svg) {
                return;
              }
              const rect = svg.getBoundingClientRect();
              if (!rect.height) {
                return;
              }
              const ySvg = (event.clientY - rect.top) * (H / rect.height);
              const ft = (PB - ySvg) / (PB - PT) * yMax;
              setHover({ i, ft });
            }}
            onMouseLeave={() => setHover(null)}
          />
        ))}
      </svg>
    </figure>
  );
}
