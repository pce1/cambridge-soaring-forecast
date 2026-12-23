# Spec: cross-country soaring maths for the viewer (IMPLEMENTATION ONLY — NO TESTS)

Produce EXACTLY this file: `src/xc.js`. Code ONLY in the FILE block (use a ```js fence).
Plain modern JavaScript ES module. No imports, no DOM, no React, no TypeScript. Named exports only.
Every function is pure. Use JSDoc comments.

## Purpose
Turn one site's hourly forecast rows into what a glider pilot wants: expected climb rate at each
height, and a theoretical cross-country distance for the day (classic MacCready speed-to-fly theory).

## Input row (one forecast hour at one site)
`{ wstar, bltop, cubase, cu, blwind_kt, rain }` where `wstar` = convective velocity scale in ft/min,
`bltop` = top of the convective layer in ft AMSL, `cubase` = condensation level in ft AMSL,
`cu` = true when cumulus forms (cloudbase is below the layer top), `blwind_kt` = wind in the layer in knots,
`rain` = mm in the hour. Any field may be null/undefined/NaN: treat the row as "no thermals".
`elevFt` is the site elevation in ft AMSL.

## Exported constants (exact names and values)
`FPM_PER_MS = 196.85`, `KT_PER_MS = 1.94384`, `SINK_MS = 1.0` (glider sink while circling),
`X_PEAK = 1 / 4.4`, `X_TOP = 1 / 1.1`, `BAND_FT = 500`, `MIN_TOP_FT_AGL = 3000`, `MIN_CLIMB_KT = 1.5`,
`PILOT_FACTOR = 1.0`, `RAIN_LIMIT_MM = 0.2`,
`POLAR_POINTS = [[22.2, 0.62], [36.1, 1.02], [47.2, 2.0]]` (airspeed m/s, sink m/s; a Standard-class glider).

## Exported functions

### `coreUpdraft(wstarMs, x)` -> m/s
Updraft in a thermal core at relative height `x = height above ground / layer depth`.
`g(x) = cbrt(x) * (1 - 1.1 * x) / G_MAX` with `G_MAX = cbrt(X_PEAK) * (1 - 1.1 * X_PEAK)`; result `wstarMs * g(x)`.
Return 0 when `x <= 0`, `x >= X_TOP`, `wstarMs <= 0`, or any argument is not finite.
(So `coreUpdraft(w, X_PEAK) === w` to within 1e-12.)

### `ceilingFt(row)` -> ft AMSL or null
The top of usable lift: `row.cu ? Math.min(row.bltop, row.cubase) : row.bltop`. null if `bltop` is not finite,
or (when `cu`) `cubase` is not finite.

### `climbAt(row, elevFt, heightFt)` -> knots or null
Net climb of a circling glider at `heightFt` AMSL.
- null if `ceilingFt(row)` is null, `row.wstar` is not finite or <= 0, `row.bltop <= elevFt`,
  `heightFt <= elevFt`, or `heightFt > ceilingFt(row)`.
- `net = coreUpdraft(row.wstar / FPM_PER_MS, (heightFt - elevFt) / (row.bltop - elevFt)) - SINK_MS`
- return `net > 0 ? net * KT_PER_MS : null`.

### `climbBands(row, elevFt, bandFt = BAND_FT)` -> array of `{ lo, hi, kt }`
Height bands `[lo, hi)` in ft AMSL, aligned to multiples of `bandFt`, from the band containing `elevFt`
up to the band containing `ceilingFt(row)`. `kt = climbAt(row, elevFt, (lo + hi) / 2)`. Keep only bands whose
`kt` is not null. Ascending order. Empty array when there is no usable climb.

### `polarSink(v)` -> m/s
The quadratic through the three `POLAR_POINTS` (Lagrange interpolation), evaluated at airspeed `v` m/s.

### `crossCountrySpeed(climbMs)` -> m/s
MacCready average speed: the maximum over `v` from 22 to 60 m/s in steps of 0.25 of
`v * climbMs / (climbMs + polarSink(v))`. Return 0 if `climbMs` is not finite or <= 0.

### `hourSummary(row, elevFt)` -> `{ topFtAgl, climbKt, speedKmh, km }`
```
bands    = climbBands(row, elevFt)
topFtAgl = bands.length ? bands[bands.length - 1].hi - elevFt : 0
climbKt  = bands.length ? mean of bands' kt : 0
```
`km = 0` and `speedKmh = 0` if the lift layer is shallow (`ceilingFt(row) - elevFt < MIN_TOP_FT_AGL`, or ceiling null), or `climbKt < MIN_CLIMB_KT`, or
`row.rain >= RAIN_LIMIT_MM`. Otherwise:
```
v    = crossCountrySpeed(climbKt / KT_PER_MS) * PILOT_FACTOR        // m/s, still air
wind = (finite row.blwind_kt ? row.blwind_kt : 0) / KT_PER_MS      // m/s
vEff = wind < v ? (v * v - wind * wind) / v : 0                     // out-and-return average
speedKmh = vEff * 3.6 ; km = speedKmh                               // one hour
```
A null/undefined `row` gives `{ topFtAgl: 0, climbKt: 0, speedKmh: 0, km: 0 }`.

### `daySummary(dayRows, hours, elevFt)` -> object
`dayRows` is an object keyed by hour string (e.g. `"1200"`), `hours` the ordered list of hour strings.
Returns
```
{ km:        sum of hourSummary().km over the hours, rounded to the nearest 5,
  bestClimbKt: the largest hourly climbKt (0 if none), rounded to 1 decimal,
  topFt:     the largest ceilingFt(row) among hours with at least one climb band, rounded to the nearest 100 (null if none),
  soarable:  array of the hour strings whose km > 0 (in order),
  perHour:   array of hourSummary results in the order of `hours` }
```
Missing rows count as no thermals.

## Edge cases
- All numeric checks use `Number.isFinite`.
- Ambiguity rule: choose the simplest interpretation consistent with this spec and note it in a comment.
