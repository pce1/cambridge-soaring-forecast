# Spec: time-by-height thermal chart component (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `src/ThermalChart.jsx`. Code ONLY in the FILE block (use a ```jsx fence).
React 19 function component, plain JavaScript (no TypeScript), no new dependencies, inline SVG only.
Allowed imports: `import { useState } from 'react';` and
`import { BAND_FT, ceilingFt, climbBands, hourSummary } from './xc.js';`
The context files `src/xc.js` (the maths, already written) and `src/charts.jsx` (the existing charts: match
their conventions) are for reference. Do not modify them.

## Purpose
One chart that tells a glider pilot how the day develops at one site: for every forecast hour, the expected
climb rate at each height (coloured cells), the cloudbase, the cloud layers above, the wind and any rain.

## Export
`export default function ThermalChart({ hours, rows, elevFt, hour, onHour })`
- `hours`: array of hour strings, e.g. `["0800", ..., "1700"]` (UTC).
- `rows`: array, same order and length; each item is a forecast row or undefined. Fields used:
  `wstar, bltop, cubase, cu, blwind_kt, blwind_dir, rain, cloud_low, cloud_mid, cloud_high` (cloud values are
  percent 0-100; any field may be null).
- `elevFt`: site elevation, ft AMSL. `hour`: the selected hour string. `onHour(h)`: call when a column is clicked.

## Markup
```
<figure className="chart thermal-chart">
  <figcaption>
    <strong>Thermal chart</strong> <span>climb in knots, height in ft AMSL</span>
    <div className="key"> ...legend swatches...  <span className="at">{readout}</span></div>
  </figcaption>
  <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="..."> ... </svg>
</figure>
```
The existing CSS already styles `.chart`, `figcaption`, `.key`, `.key i` (10 px swatch), `.key .at`, and
`.chart text` (11 px, grey) / `.chart text.on` (dark, bold). Use those classes; use inline `fill`/`stroke`
attributes for colours. Never set a font-size larger than 11.

## Geometry (module constants)
`W = 350`, `L = 42` (left margin for axis labels), `R = 10`. Column width `slot = (W - L - R) / hours.length`;
column i spans `x0 = L + slot * i` to `x0 + slot`.
Vertical layout, top to bottom (y in px):
- Cloud rows: three rows of height 9 with 2 gaps, at y = 4 (High), 15 (Mid), 26 (Low). Left labels
  "High", "Mid", "Low" right-aligned at x = L - 6 (textAnchor end), baseline y + 8.
- Height plot: from `PT = 44` to `PB = 214` (170 px tall).
- Wind row: arrow centre at y = 229, speed text baseline at y = 247.
- Rain row: text baseline at y = 261.
- Hour labels: baseline at y = 277. `H = 284`.

## Height axis
`maxCeil` = the largest finite `ceilingFt(row)` over the day (0 if none).
`yMax = Math.min(12000, Math.max(4000, Math.ceil((Math.max(maxCeil, elevFt + 3000) + 500) / 1000) * 1000))`.
`y(ft) = PB - (ft / yMax) * (PB - PT)` (0 ft at the bottom).
Grid: a horizontal line and a left label (e.g. `2,000`, `toLocaleString('en-GB')`) every 1000 ft when
`yMax <= 6000`, otherwise every 2000 ft; lines `stroke="#e2e2df"`, from x = L to W - R. No label at 0.

## Drawing order inside the svg
1. Selected column: `<rect>` over the full height (y 0 to H - 12) of the column whose hour === `hour`, `fill="#efefec"`.
2. Grid lines and height labels.
3. Cloud rows: for each hour and each of high/mid/low, a rect `x0 + 1`, width `slot - 2`, height 9, `rx 2`:
   `fill="#6b7785"` with `fillOpacity = cover / 100 * 0.9` when cover is finite and >= 5; otherwise
   `fill="none"`; always `stroke="#e2e2df"`.
4. Climb cells: for each hour, for each band of `climbBands(row, elevFt)`: rect at `x0 + 1`, width `slot - 2`,
   from `y(band.hi)` to `y(band.lo)` minus 1 px gap (height = y(lo) - y(hi) - 1, min 1), `fill = climbColor(band.kt)`.
   `climbColor(kt)`: `CLIMB_COLORS[i]` where i = number of `CLIMB_EDGES` that are <= kt;
   `CLIMB_EDGES = [1, 2, 3, 4, 5, 6]`,
   `CLIMB_COLORS = ['#ffeee3', '#ffd6b8', '#ffb78a', '#fb9458', '#ee7426', '#c94d12', '#8f310b']`.
5. Ceiling marks, for hours with at least one climb band:
   - if `row.cu`: a 2 px line `stroke="#191919"` across the column (x0 + 1 to x0 + slot - 1) at `y(row.cubase)`,
     and above it a small cloud glyph centred on the column: three overlapping white circles (r 3.2, 4.2, 3.2 at
     dx -4, 0, +4; dy -3, -5, -3 relative to the line) with `stroke="#6b7785"` strokeWidth 1, then a white rect
     hiding the circles' lower halves is NOT needed (keep it simple: circles only).
   - else: a 1.5 px dashed line (`strokeDasharray="3 2"`, `stroke="#5f5f5f"`) at `y(row.bltop)` (a blue thermal: no cloud).
6. Ground: `<rect>` from `y(elevFt)` down to `PB`, x = L to W - R, `fill="#a48a64"`; then the axis line at PB, `stroke="#c2c2c2"`.
7. Wind row: for each hour with finite `blwind_kt` and `blwind_dir`: an arrow showing where the wind blows TO:
   `<g transform={`translate(${cx} 229) rotate(${row.blwind_dir + 180})`}><path d="M0 6V-6M-3 -2l3 -4 3 4" fill="none" stroke="#191919" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round"/></g>`
   (cx = column centre), and the speed `Math.round(blwind_kt)` as centred text at y = 247. Left label "kt" at x = L - 6, y = 247 (textAnchor end).
8. Rain row: for each hour with `rain >= 0.1`: centred text `rain.toFixed(1)` at y = 261 with `fill="#1757ac"`.
   Left label "mm" at x = L - 6, y = 261. If no hour has rain >= 0.1, omit the whole rain row including its label.
9. Hour labels: `hours[i].slice(0, 2)` centred at y = 277; add `className="on"` for the selected hour.
10. If no hour has any climb band: centred text "No usable thermals" at x = (L + W - R) / 2, y = (PT + PB) / 2, `className="on"`.
11. Hit areas (last, on top): for each hour one transparent rect over the whole column (y 0 to H) with
    `style={{ cursor: 'pointer' }}`, `onClick={() => onHour(hours[i])}`, `onMouseMove` and `onMouseLeave`.

## Hover readout
State: `const [hover, setHover] = useState(null)` holding `{ i, ft }` or null. On mouse move over a column's hit
area, compute the height under the pointer: use `e.currentTarget.ownerSVGElement`, its `getBoundingClientRect()`
and the viewBox scale (`H / rect.height`) to convert `e.clientY` to svg y, then `ft = (PB - ySvg) / (PB - PT) * yMax`.
The readout text (in `.key .at`):
- hovering a column whose band contains `ft`: `` `${HH}:00 · ${lo}–${hi} ft · ${kt.toFixed(1)} kt` `` (numbers with `toLocaleString('en-GB')`);
- hovering a column elsewhere: `` `${HH}:00 · ${s.climbKt.toFixed(1)} kt average · ${Math.round(s.km)} km` `` where `s = hourSummary(row, elevFt)`,
  or `` `${HH}:00 · no thermals` `` when the column has no bands;
- not hovering: the same sentence for the selected `hour`.
Also draw a 1 px outline (`stroke="#191919"`, `fill="none"`) around the hovered band cell.

## Legend (inside `.key`, before the readout)
One `<span>` per colour: `<i style={{ background: color }} />` followed by the label; labels:
`<1`, `1`, `2`, `3`, `4`, `5`, `6+` (the lower edge of each class). Keep it on one line: wrap the swatches in a
`<span className="climb-key">` container.

## Rules
- Compute `climbBands` once per hour (not once per cell render) — build the per-hour data at the top of the component.
- Every list item needs a stable `key`.
- `aria-label`: e.g. "Expected climb rate by height and hour".
- No `console.log`. Must pass eslint with react-hooks rules (no conditional hooks, no unused variables).
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a comment.
