// Each layer: where its value sits in the rasters, and the 7 bands it is drawn in (6 edges).
const WARM = ['#ffeee3', '#ffd6b8', '#ffb78a', '#fb9458', '#ee7426', '#c94d12', '#8f310b'];
const BLUE = ['#eef5fe', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#1b64be', '#0e3d7e'];
const EARTH = ['#f6f3ee', '#e8dfd1', '#d6c6ad', '#bfa886', '#a48a64', '#836a47', '#5f4a2f'];
const DIVERGING = ['#1757ac', '#519ced', '#b6d5f8', '#efefef', '#f8c9c5', '#ec7f7c', '#b82e30'];

export const LAYER_GROUPS = [
  { title: 'Thermals', keys: ['wstar', 'hglider', 'cubase', 'stars', 'sfcshf'] },
  { title: 'Wind', keys: ['blwind_kt', 'bsratio', 'ridge_conv', 'seabreeze_conv', 'cloud_street', 'wave_lift'] },
  { title: 'Ground and certainty', keys: ['confidence', 'thermal_source', 'terrain'] },
];

export const LAYERS = {
  wstar: { name: 'Thermal strength', unit: 'ft/min', raster: 'A', ch: 0, min: 0, max: 500, rasp: 'wstar', colors: WARM, edges: [50, 100, 200, 300, 400, 500], diff: [-150, -75, -25, 25, 75, 150] },
  hglider: { name: 'Usable height', unit: 'ft AMSL', raster: 'A', ch: 1, min: 0, max: 5000, rasp: 'hglider', colors: BLUE, edges: [1000, 2000, 3000, 4000, 5000, 6000], diff: [-1000, -500, -200, 200, 500, 1000] },
  cubase: { name: 'Cumulus cloudbase', unit: 'ft AMSL', raster: 'A', ch: 2, min: 0, max: 5500, rasp: 'zsfclcl', colors: BLUE, edges: [1000, 2000, 3000, 4000, 5000, 6000], diff: [-600, -300, -100, 100, 300, 600] },
  stars: { name: 'Task rating', unit: '0–5', raster: 'B', ch: 2, min: 0, max: 5, rasp: 'stars', digits: 1, colors: WARM, edges: [0.5, 1, 1.5, 2, 3, 4], diff: [-2, -1, -0.5, 0.5, 1, 2] },
  sfcshf: { name: 'Ground heating', unit: 'W/m²', raster: 'B', ch: 1, min: 0, max: 250, rasp: 'sfcshf', colors: WARM, edges: [25, 50, 100, 150, 200, 300], diff: [-75, -40, -15, 15, 40, 75] },
  blwind_kt: { name: 'Wind in the thermal layer', unit: 'kt', raster: 'C', ch: 0, min: 0, max: 40, rasp: 'blwindspd', colors: BLUE, edges: [5, 10, 15, 20, 25, 30], diff: [-9, -6, -2, 2, 6, 9] },
  bsratio: { name: 'Thermals vs wind shear', unit: 'ratio', raster: 'C', ch: 1, min: 0, max: 15, digits: 1, colors: WARM, edges: [2, 4, 6, 8, 10, 12] },
  ridge_conv: { name: 'Ridge lift and convergence', unit: 'ft/min', raster: 'B', ch: 0, min: -200, max: 200, colors: DIVERGING, edges: [-100, -50, -20, 20, 50, 100] },
  seabreeze_conv: { name: 'Sea-breeze convergence', unit: 'ft/min', raster: 'D', ch: 0, min: -250, max: 300, colors: DIVERGING, edges: [-100, -50, -20, 20, 50, 100] },
  cloud_street: { name: 'Cloud streets', unit: '%', raster: 'D', ch: 1, min: 0, max: 100, colors: BLUE, edges: [15, 30, 45, 60, 75, 90] },
  wave_lift: { name: 'Lee wave', unit: 'ft/min', raster: 'D', ch: 2, min: -300, max: 400, colors: DIVERGING, edges: [-100, -50, -20, 20, 50, 100] },
  confidence: { name: 'Model agreement', unit: '%', raster: 'C', ch: 2, min: 20, max: 100, colors: BLUE, edges: [40, 50, 60, 70, 80, 90] },
  thermal_source: { name: 'Thermal source areas', unit: 'index', raster: 'static', ch: 1, min: 0, max: 1.6, digits: 2, colors: WARM, edges: [0.4, 0.6, 0.8, 1, 1.2, 1.4] },
  terrain: { name: 'Terrain height', unit: 'm', raster: 'static', ch: 0, min: -15, max: 225, colors: EARTH, edges: [10, 25, 50, 75, 100, 150] },
};

export const LANDCOVER = ['Arable', 'Grassland', 'Woodland', 'Urban or runway', 'Open water', 'Fen wetland', 'Chalk or bare soil'];

export const PRESET_TASKS = [
  { name: 'Gransden – Royston – Newmarket', points: [
    { name: 'Gransden Lodge', lat: 52.1858, lon: -0.1147 }, { name: 'Royston', lat: 52.0435, lon: -0.041 },
    { name: 'Newmarket', lat: 52.2415, lon: 0.376 }, { name: 'Gransden Lodge', lat: 52.1858, lon: -0.1147 }] },
  { name: 'Gransden – Cambridge – Ely', points: [
    { name: 'Gransden Lodge', lat: 52.1858, lon: -0.1147 }, { name: 'Cambridge', lat: 52.205, lon: 0.175 },
    { name: 'Ely', lat: 52.3986, lon: 0.2622 }] },
];

export const diffLayer = (layer) => ({ ...layer, colors: DIVERGING, edges: layer.diff });

export function bandColor(layer, value) {
  let i = 0;
  while (i < layer.edges.length && value >= layer.edges[i]) i++;
  return layer.colors[i];
}

export const decode = (layer, byte) => layer.min + (byte / 255) * (layer.max - layer.min);

export const fmt = (layer, v) => (v == null || Number.isNaN(v) ? '–' : Number(v).toLocaleString('en-GB', {
  minimumFractionDigits: layer.digits || 0, maximumFractionDigits: layer.digits || 0 }));

export function loadPixels(url, nx, ny) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const cv = document.createElement('canvas');
      cv.width = nx;
      cv.height = ny;
      const ctx = cv.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, nx, ny);
      resolve(ctx.getImageData(0, 0, nx, ny).data);
    };
    img.onerror = () => reject(new Error(`Could not load ${url}`));
    img.src = url;
  });
}

export function distanceKm(a, b) {
  const rad = Math.PI / 180;
  const h = Math.sin(((b.lat - a.lat) * rad) / 2) ** 2 +
    Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(((b.lon - a.lon) * rad) / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(h));
}
