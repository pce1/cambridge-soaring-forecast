export const FPM_PER_MS = 196.85;
export const KT_PER_MS = 1.94384;
export const SINK_MS = 1.0;
export const X_PEAK = 1 / 4.4;
export const X_TOP = 1 / 1.1;
export const BAND_FT = 500;
export const MIN_TOP_FT_AGL = 3000;
export const MIN_CLIMB_KT = 1.5;
export const PILOT_FACTOR = 1.0;
export const RAIN_LIMIT_MM = 0.2;
export const POLAR_POINTS = [
  [22.2, 0.62],
  [36.1, 1.02],
  [47.2, 2.0],
];

const G_MAX = Math.cbrt(X_PEAK) * (1 - 1.1 * X_PEAK);

/**
 * Return the updraft speed in the core of a thermal at relative height x.
 *
 * @param {number} wstarMs Convective velocity scale in metres per second.
 * @param {number} x Height above ground divided by the thermal depth.
 * @returns {number} Updraft speed in metres per second, or zero outside the core.
 */
export function coreUpdraft(wstarMs, x) {
  if (
    !Number.isFinite(wstarMs) ||
    !Number.isFinite(x) ||
    wstarMs <= 0 ||
    x <= 0 ||
    x >= X_TOP
  ) {
    return 0;
  }

  return wstarMs * ((Math.cbrt(x) * (1 - 1.1 * x)) / G_MAX);
}

/**
 * Return the top of usable lift for a forecast row.
 *
 * @param {{wstar?: number, bltop?: number, cubase?: number, cu?: boolean}|null|undefined} row Forecast row.
 * @returns {number|null} Ceiling in feet AMSL, or null when it cannot be determined.
 */
export function ceilingFt(row) {
  if (!row || !Number.isFinite(row.bltop)) {
    return null;
  }

  if (row.cu) {
    if (!Number.isFinite(row.cubase)) {
      return null;
    }
    return Math.min(row.bltop, row.cubase);
  }

  return row.bltop;
}

/**
 * Return the net circling climb rate at a height.
 *
 * @param {{wstar?: number, bltop?: number, cubase?: number, cu?: boolean}|null|undefined} row Forecast row.
 * @param {number} elevFt Site elevation in feet AMSL.
 * @param {number} heightFt Height in feet AMSL.
 * @returns {number|null} Net climb rate in knots, or null when there is no usable climb.
 */
export function climbAt(row, elevFt, heightFt) {
  if (!row || !Number.isFinite(elevFt) || !Number.isFinite(heightFt)) {
    return null;
  }

  const top = ceilingFt(row);
  if (top === null) {
    return null;
  }

  if (
    !Number.isFinite(row.wstar) ||
    row.wstar <= 0 ||
    !Number.isFinite(row.bltop) ||
    row.bltop <= elevFt ||
    heightFt <= elevFt ||
    heightFt > top
  ) {
    return null;
  }

  const relativeHeight = (heightFt - elevFt) / (row.bltop - elevFt);
  const netMs = coreUpdraft(row.wstar / FPM_PER_MS, relativeHeight) - SINK_MS;

  return netMs > 0 ? netMs * KT_PER_MS : null;
}

/**
 * Return usable climb bands aligned to a fixed height interval.
 *
 * @param {{wstar?: number, bltop?: number, cubase?: number, cu?: boolean}|null|undefined} row Forecast row.
 * @param {number} elevFt Site elevation in feet AMSL.
 * @param {number} [bandFt] Band height in feet.
 * @returns {{lo: number, hi: number, kt: number}[]} Usable bands in ascending order.
 */
export function climbBands(row, elevFt, bandFt = BAND_FT) {
  const top = ceilingFt(row);
  if (
    top === null ||
    !Number.isFinite(elevFt) ||
    !Number.isFinite(bandFt) ||
    bandFt <= 0
  ) {
    return [];
  }

  const firstBand = Math.floor(elevFt / bandFt);
  const lastBand = Math.floor(top / bandFt);
  const bands = [];

  // Ambiguity: because bands are half-open, an aligned ceiling belongs to the
  // next band; that candidate is naturally rejected when its midpoint is above the ceiling.
  for (let index = firstBand; index <= lastBand; index += 1) {
    const lo = index * bandFt;
    const hi = lo + bandFt;
    const kt = climbAt(row, elevFt, (lo + hi) / 2);

    if (kt !== null) {
      bands.push({ lo, hi, kt });
    }
  }

  return bands;
}

/**
 * Evaluate the glider polar sink rate by quadratic interpolation.
 *
 * @param {number} v Airspeed in metres per second.
 * @returns {number} Sink rate in metres per second.
 */
export function polarSink(v) {
  const [v1, sink1] = POLAR_POINTS[0];
  const [v2, sink2] = POLAR_POINTS[1];
  const [v3, sink3] = POLAR_POINTS[2];

  return (
    (sink1 * ((v - v2) * (v - v3))) / ((v1 - v2) * (v1 - v3)) +
    (sink2 * ((v - v1) * (v - v3))) / ((v2 - v1) * (v2 - v3)) +
    (sink3 * ((v - v1) * (v - v2))) / ((v3 - v1) * (v3 - v2))
  );
}

/**
 * Return the best discrete MacCready cross-country speed.
 *
 * @param {number} climbMs MacCready climb rate in metres per second.
 * @returns {number} Cross-country speed in metres per second.
 */
export function crossCountrySpeed(climbMs) {
  if (!Number.isFinite(climbMs) || climbMs <= 0) {
    return 0;
  }

  let best = 0;

  for (let step = 0; step <= 152; step += 1) {
    const v = 22 + step * 0.25;
    const speed = (v * climbMs) / (climbMs + polarSink(v));

    if (speed > best) {
      best = speed;
    }
  }

  return best;
}

/**
 * Summarize the cross-country potential of one forecast hour.
 *
 * @param {{wstar?: number, bltop?: number, cubase?: number, cu?: boolean, blwind_kt?: number, rain?: number}|null|undefined} row Forecast row.
 * @param {number} elevFt Site elevation in feet AMSL.
 * @returns {{topFtAgl: number, climbKt: number, speedKmh: number, km: number}} Hour summary.
 */
export function hourSummary(row, elevFt) {
  if (!row) {
    return { topFtAgl: 0, climbKt: 0, speedKmh: 0, km: 0 };
  }

  const bands = climbBands(row, elevFt);
  const topFtAgl = bands.length ? bands[bands.length - 1].hi - elevFt : 0;
  const climbKt = bands.length
    ? bands.reduce((sum, band) => sum + band.kt, 0) / bands.length
    : 0;

  // Ambiguity: non-finite rain is treated as zero rain, consistent with the
  // explicit threshold comparison and the specified fallback for non-finite wind.
  const rainMm = Number.isFinite(row.rain) ? row.rain : 0;
  // The height test uses the whole lift layer (ground to cloudbase or layer top), not only the part with net climb
  const ceiling = ceilingFt(row);
  const layerFtAgl = ceiling === null ? 0 : ceiling - elevFt;

  if (
    layerFtAgl < MIN_TOP_FT_AGL ||
    climbKt < MIN_CLIMB_KT ||
    rainMm >= RAIN_LIMIT_MM
  ) {
    return { topFtAgl, climbKt, speedKmh: 0, km: 0 };
  }

  const v = crossCountrySpeed(climbKt / KT_PER_MS) * PILOT_FACTOR;
  const wind = (Number.isFinite(row.blwind_kt) ? row.blwind_kt : 0) / KT_PER_MS;
  const vEff = wind < v ? (v * v - wind * wind) / v : 0;
  const speedKmh = vEff * 3.6;

  return {
    topFtAgl,
    climbKt,
    speedKmh,
    km: speedKmh,
  };
}

/**
 * Summarize the cross-country potential of an ordered forecast day.
 *
 * @param {Record<string, object>|null|undefined} dayRows Forecast rows keyed by hour.
 * @param {string[]} hours Ordered hour keys.
 * @param {number} elevFt Site elevation in feet AMSL.
 * @returns {{km: number, bestClimbKt: number, topFt: number|null, soarable: string[], perHour: object[]}} Day summary.
 */
export function daySummary(dayRows, hours, elevFt) {
  const rows = dayRows && typeof dayRows === "object" ? dayRows : {};
  const orderedHours = Array.isArray(hours) ? hours : [];
  const perHour = [];
  const soarable = [];

  let totalKm = 0;
  let bestClimbKt = 0;
  let topCeilingFt = null;

  for (const hour of orderedHours) {
    const row = rows[hour];
    const summary = hourSummary(row, elevFt);
    perHour.push(summary);
    totalKm += summary.km;

    if (summary.km > 0) {
      soarable.push(hour);
    }

    if (summary.climbKt > bestClimbKt) {
      bestClimbKt = summary.climbKt;
    }

    if (row && climbBands(row, elevFt).length > 0) {
      const ceiling = ceilingFt(row);
      if (ceiling !== null && (topCeilingFt === null || ceiling > topCeilingFt)) {
        topCeilingFt = ceiling;
      }
    }
  }

  // Positive values use Math.round's conventional nearest-value rounding,
  // with midpoint ties rounded upward.
  return {
    km: Math.round(totalKm / 5) * 5,
    bestClimbKt: Math.round(bestClimbKt * 10) / 10,
    topFt: topCeilingFt === null ? null : Math.round(topCeilingFt / 100) * 100,
    soarable,
    perHour,
  };
}
