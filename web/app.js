import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VolumetricAtmosphereEngine } from "./volumetric-engine.js?v=20261129d";

// Conditional Popover API polyfill loader (content-first-noise-reduction)
if (!Object.hasOwn(HTMLElement.prototype, "popover")) {
  import("https://esm.sh/@oddbird/popover-polyfill").then((m) => m.apply?.());
}

// ============================================================================
// Application State (Default to SF Coast / Pedro Point on Today's Live Sunset, persisted in localStorage)
// ============================================================================
function formatLocalDateISO(d) {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

const nowLocalDate = new Date();
const todayIso = formatLocalDateISO(nowLocalDate);
const yesterdayDateObj = new Date(nowLocalDate.getTime() - 86400 * 1000);
const yesterdayIso = formatLocalDateISO(yesterdayDateObj);

const urlParams = new URLSearchParams(window.location.search);
const paramLandmark = (urlParams.get("landmark") || urlParams.get("name") || "").trim();
const paramDate = urlParams.get("date")?.trim();
const paramLat = parseFloat(urlParams.get("lat") || "");
const paramLon = parseFloat(urlParams.get("lon") || "");
const paramMm = parseInt(urlParams.get("mm") || "", 10);
const paramArchetype = (urlParams.get("archetype") || "").trim().toLowerCase();
const paramHour = parseInt(urlParams.get("hour") || "", 10);
let pendingBootArchetype = paramArchetype || null;
let pendingBootHour = Number.isFinite(paramHour) && paramHour >= 0 && paramHour <= 23 ? paramHour : null;
const initialCustomCoord =
  Number.isFinite(paramLat) && Number.isFinite(paramLon)
    ? { lat: paramLat, lon: paramLon, name: paramLandmark || `GPS (${paramLat.toFixed(4)}, ${paramLon.toFixed(4)})` }
    : null;
let savedCustomCoord = null;
if (!initialCustomCoord && !paramLandmark) {
  try {
    const rawCoord = localStorage.getItem("pp_custom_coord_v4");
    if (rawCoord) {
      const parsed = JSON.parse(rawCoord);
      if (parsed && Number.isFinite(parsed.lat) && Number.isFinite(parsed.lon) && parsed.name) {
        savedCustomCoord = parsed;
      }
    }
  } catch (_) {}
}
const DEFAULT_BENCHMARK_LANDMARK = "Montara Mountain";
const DEFAULT_BENCHMARK_DATE = "2025-06-05";
const savedLandmark =
  paramLandmark ||
  savedCustomCoord?.name ||
  localStorage.getItem("pp_landmark_v4") ||
  DEFAULT_BENCHMARK_LANDMARK;
const savedDate = (paramDate && /^\d{4}-\d{2}-\d{2}$/.test(paramDate) ? paramDate : null) || localStorage.getItem("pp_date_v4") || DEFAULT_BENCHMARK_DATE;

const state = {
  landmark: savedLandmark,
  customCoord: initialCustomCoord || savedCustomCoord,
  date: savedDate,
  maxMiles: 16.0,
  weatherEngine: "ensemble", // "ensemble" | "graphcast" | "hrrr" | "ecmwf" | "nowcast"
  replayMode: "truth", // "truth" | "nowcast_1h" | "hindcast_24h" | "hindcast_72h" (for past dates)
  cachedTruthReport: null,
  cachedTruthKey: "",
  shootReport: null,
  terrainPatch: null,
  weatherReport: null,
  weatherLoadState: "loading", // "loading" | "ready" | "error"
  weatherErrorMsg: "",
  activeAtmosphericLayers: null,
  hoveredCloudLayerId: null,
  customTripodReport: null,
  currentMinutes: 17 * 60 + 18,
  selectedVpIndex: 0, // 0..2 when a VP is expanded, -1 when collapsed or inspecting custom pin
  cameraMode: "orbit", // "orbit" | "vp-0" | "vp-1" | "vp-2" | "custom-tripod" | "webcam-snap"
  clickMode: "tripod", // "tripod" | "target"
  orbitSurfaceStyle: 1, // 1 = USGS Satellite default in 3D Map/Orbit
  viewfinderSurfaceStyle: 0, // 0 = Clean Relief default in first-person Camera Viewfinder (no blurry draped satellite trees)
  surfaceStyle: 1, // Active shader surface style (0 = Relief, 1 = Satellite, 2 = Topo)
  showViewfinderCanopyBand: true, // Translucent CHM treeline horizon band inside Viewfinder (1-click toggle)
  activeCanopyHorizon: null, // Latest /api/canopy-horizon payload for active viewfinder tripod
  terrainSpanM: (() => {
    const saved = Number(localStorage.getItem("pp_terrain_span_m"));
    return [12000, 28000, 48000].includes(saved) ? saved : 28000;
  })(),
  showViewshed: false,
  isPlayingSun: false,
  showSunBeams: true,
  showLightField: true,
  showAtmosphere: true, // Real 3D HRRR/GOES volumetric clouds + DEM terrain-edge & cloud-gap light shafts ON by default
  fogSliceBand: "p50", // "p10" | "p50" | "p90" | "off" (lightweight 3D fog-sea elevation slice)
  focalLengthMm: 35, // 16 | 24 | 35 | 50 | 70 | 200 (full-frame 35mm camera lens viewfinder)
  showSightlines: true,
  highlightLandingZone: true,
  webcamReport: null,
  selectedWebcamIdx: 0,
  selectedWebcamFrameIdx: -1,
  showWebcamCard: false,
  webcamGhostEnabled: false,
  webcamGhostOpacity: 0.38,
  forecastRealization: "p50", // "p10" (thicker/blocked) | "p50" (expected holistic) | "p90" (clearer/optimistic)
  pinnedArchetypeId: null, // kept for alert deep-link metadata; renderer runs continuously from physical state
  activeArchetypeId: "filtered_gold",
  activeArchetypeDist: null,
  activePhysicalAtmo: null,
  parkId: null,
  crowdFilter: "quiet_gem", // "quiet_gem" | "low_crowd" | "all"
  quietMaxMiles: 6.0,
  showParkTrails: true,
  showQuietPins: true,
  trailColorMode: "photo", // "photo" (Live LOS + Golden Light Score) | "difficulty"
  trailLightFilter: "all", // "all" | "alpenglow" | "split" | "backlit"
  recommendedTrails: [],
  selectedRecTrailId: null,
  trailPhotoTarget: null, // optional { lat, lon, elevM, name } override when pivoting to clicked subject
  parkExplorerData: null,
  selectedQuietPinId: null,
  lastClickedSpot: null,
  selectedCrowdReport: null, // "empty" | "moderate" | "packed"
};

const LIGHT_ARCHETYPE_ORDER = [
  "filtered_gold",
  "clearing_storm",
  "atmospheric_diffusion",
  "high_thin_veil",
  "giant_softbox",
  "blue_hour",
  "harsh_sun",
];

const LIGHT_ARCHETYPE_META = {
  giant_softbox: {
    id: "giant_softbox",
    name: "Giant Softbox",
    short_name: "Softbox",
    subtitle: "Thick, Uniform Overcast",
    accent_hex: "#94a3b8",
    swatch_gradient: "linear-gradient(135deg, #475569 0%, #94a3b8 55%, #cbd5e1 100%)",
    field_reference: {
      shadow_edge: "Shadowless wrap-around",
      contrast: "Very low",
      color_cast: "Cool 6500–7500K",
      best_for: "Forests, waterfalls, saturated foliage, intimate rock detail",
      tactical_lever: "Exclude sky, boost micro-contrast",
    },
  },
  clearing_storm: {
    id: "clearing_storm",
    name: "Clearing Storm",
    short_name: "Storm Breaks",
    subtitle: "\"God Beams\" & Spotlight Drama",
    accent_hex: "#f59e0b",
    swatch_gradient: "linear-gradient(135deg, #1e293b 0%, #334155 48%, #f59e0b 78%, #fde68a 100%)",
    field_reference: {
      shadow_edge: "Hard breaks to moody umbra",
      contrast: "Extreme",
      color_cast: "Warm / cool split",
      best_for: "Stormy peaks, spotlighted valleys, dramatic cloud shafts",
      tactical_lever: "Expose for sunlit highlights, let shadows drop",
    },
  },
  atmospheric_diffusion: {
    id: "atmospheric_diffusion",
    name: "Atmospheric Diffusion",
    short_name: "Mist & Haze",
    subtitle: "Fog, Mist & Coastal Haze",
    accent_hex: "#7dd3fc",
    swatch_gradient: "linear-gradient(135deg, #334e68 0%, #7aa5c2 52%, #d9e8f5 100%)",
    field_reference: {
      shadow_edge: "Diffused / graduated",
      contrast: "Low–moderate layered",
      color_cast: "Neutral / cool mist",
      best_for: "Layered ridges, sea stacks, minimalist coastal silhouettes",
      tactical_lever: "Use distance separation to build depth layers",
    },
  },
  high_thin_veil: {
    id: "high_thin_veil",
    name: "High Thin Veil",
    short_name: "Cirrus Scrim",
    subtitle: "Cirrus / Bright Overcast Scrim",
    accent_hex: "#e2e8f0",
    swatch_gradient: "linear-gradient(135deg, #3b6ea5 0%, #9dbcd4 56%, #f1ece1 100%)",
    field_reference: {
      shadow_edge: "Soft-edged (1–2 stop scrim)",
      contrast: "Moderate",
      color_cast: "Neutral–warm",
      best_for: "Midday alpine texture, open vistas, glare-free rock & foliage",
      tactical_lever: "Ideal for midday subjects without harsh glare",
    },
  },
  filtered_gold: {
    id: "filtered_gold",
    name: "Filtered Gold",
    short_name: "Golden Light",
    subtitle: "Low-Angle Golden Light & Alpenglow",
    accent_hex: "#fb923c",
    swatch_gradient: "linear-gradient(135deg, #1e3a6e 0%, #c2410c 52%, #fbbf24 100%)",
    field_reference: {
      shadow_edge: "Long, crisp raking",
      contrast: "High warm/cool drama",
      color_cast: "Warm 3000–4500K amber",
      best_for: "Granite walls, textured cliffs, backlit ridges, alpenglow",
      tactical_lever: "Side/back-lighting to reveal texture",
    },
  },
  blue_hour: {
    id: "blue_hour",
    name: "Blue Hour",
    short_name: "Blue Hour",
    subtitle: "Blue Hour & Twilight Glow",
    accent_hex: "#6366f1",
    swatch_gradient: "linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #8b5cf6 100%)",
    field_reference: {
      shadow_edge: "Virtually shadowless",
      contrast: "Low–silhouetted",
      color_cast: "Cobalt / violet ambient",
      best_for: "Alpine mirror lakes, twilight ridgelines, long-exposure surf",
      tactical_lever: "Balance cool ambient with warm accents or long exposure",
    },
  },
  harsh_sun: {
    id: "harsh_sun",
    name: "Harsh Sun",
    short_name: "Harsh Sun",
    subtitle: "Clear Midday High-Pressure",
    accent_hex: "#38bdf8",
    swatch_gradient: "linear-gradient(135deg, #0369a1 0%, #38bdf8 56%, #fef08a 100%)",
    field_reference: {
      shadow_edge: "Razor-sharp",
      contrast: "Very high",
      color_cast: "Crisp 5200–5600K",
      best_for: "Graphic shadows, high-contrast B&W, polarized alpine water",
      tactical_lever: "Lean into shadows/silhouettes or use a CPL",
    },
  },
};

// Unmistakable 60 FPS Hybrid 3D Visual Signatures for every Light Archetype
const ARCHETYPE_VISUAL_PROFILES = {
  giant_softbox: {
    skyZenith: 0x6f7e90,
    skyHorizon: 0xa4b2c2,
    skyBlend: 0.90,
    skyOvercast: 1.0,
    skyStorm: 0.0,
    skyCirrus: 0.0,
    skyMist: 0.30,
    sunDiskScale: 0.0,
    keyTint: 0xdce8f8,
    shadowTint: 0x8ea0b5,
    directWeight: 0.16,
    ambientWeight: 0.88,
    shadowSharpness: 0.14,
    microContrast: 1.52,
    spotlightDrama: 0.0,
    warmth: 0.0,
    fogColor: 0x8a9ab0,
    fogDensity: 0.000022,
    aerialLayerStrength: 0.35,
    fogSliceColor: 0x9eb0c4,
    fogSliceRim: 0xc2d0df,
    fogSliceOpacity: 0.32,
    forceMistSlice: false,
    godRayStrength: 0.0,
    godRayColor: 0xdbeafe,
    pinnedSunElRange: [12.0, 42.0],
  },
  clearing_storm: {
    skyZenith: 0x182334,
    skyHorizon: 0x45556e,
    skyBlend: 0.84,
    skyOvercast: 0.12,
    skyStorm: 1.0,
    skyCirrus: 0.15,
    skyMist: 0.16,
    sunDiskScale: 0.38,
    keyTint: 0xffd280,
    shadowTint: 0x14223d,
    directWeight: 1.38,
    ambientWeight: 0.24,
    shadowSharpness: 1.32,
    microContrast: 1.28,
    spotlightDrama: 1.0,
    warmth: 0.58,
    fogColor: 0x26354d,
    fogDensity: 0.000018,
    aerialLayerStrength: 0.25,
    fogSliceColor: 0x384b66,
    fogSliceRim: 0xfbbf24,
    fogSliceOpacity: 0.34,
    forceMistSlice: false,
    godRayStrength: 1.0,
    godRayColor: 0xffd578,
    pinnedSunElRange: [8.0, 26.0],
  },
  atmospheric_diffusion: {
    skyZenith: 0x6b8aa6,
    skyHorizon: 0xc4d6e6,
    skyBlend: 0.88,
    skyOvercast: 0.24,
    skyStorm: 0.0,
    skyCirrus: 0.12,
    skyMist: 1.0,
    sunDiskScale: 0.14,
    keyTint: 0xe6eff8,
    shadowTint: 0x627a94,
    directWeight: 0.44,
    ambientWeight: 0.70,
    shadowSharpness: 0.36,
    microContrast: 0.78,
    spotlightDrama: 0.0,
    warmth: 0.10,
    fogColor: 0xa8bfd4,
    fogDensity: 0.000068,
    aerialLayerStrength: 1.0,
    fogSliceColor: 0xd6e6f4,
    fogSliceRim: 0xf1f7fc,
    fogSliceOpacity: 0.56,
    forceMistSlice: true,
    godRayStrength: 0.0,
    godRayColor: 0xdbeafe,
    pinnedSunElRange: [6.0, 28.0],
  },
  high_thin_veil: {
    skyZenith: 0x3b6ea6,
    skyHorizon: 0xb6cadc,
    skyBlend: 0.78,
    skyOvercast: 0.18,
    skyStorm: 0.0,
    skyCirrus: 1.0,
    skyMist: 0.22,
    sunDiskScale: 0.48,
    keyTint: 0xfff6e8,
    shadowTint: 0x5c6a80,
    directWeight: 0.76,
    ambientWeight: 0.58,
    shadowSharpness: 0.52,
    microContrast: 1.04,
    spotlightDrama: 0.0,
    warmth: 0.22,
    fogColor: 0x8ea9c4,
    fogDensity: 0.000014,
    aerialLayerStrength: 0.28,
    fogSliceColor: 0xc8daea,
    fogSliceRim: 0xf3ead8,
    fogSliceOpacity: 0.24,
    forceMistSlice: false,
    godRayStrength: 0.0,
    godRayColor: 0xfef3c7,
    pinnedSunElRange: [18.0, 48.0],
  },
  filtered_gold: {
    skyZenith: 0x1a386b,
    skyHorizon: 0xd97236,
    skyBlend: 0.76,
    skyOvercast: 0.0,
    skyStorm: 0.0,
    skyCirrus: 0.72,
    skyMist: 0.18,
    sunDiskScale: 1.05,
    keyTint: 0xffa042,
    shadowTint: 0x1b2d56,
    directWeight: 1.32,
    ambientWeight: 0.30,
    shadowSharpness: 1.18,
    microContrast: 1.24,
    spotlightDrama: 0.0,
    warmth: 1.0,
    fogColor: 0x7a5042,
    fogDensity: 0.000017,
    aerialLayerStrength: 0.30,
    fogSliceColor: 0xe6bfa0,
    fogSliceRim: 0xff9f38,
    fogSliceOpacity: 0.42,
    forceMistSlice: false,
    godRayStrength: 0.22,
    godRayColor: 0xffb347,
    pinnedSunElRange: [3.5, 7.5],
  },
  blue_hour: {
    skyZenith: 0x0b1a44,
    skyHorizon: 0x3b4d96,
    skyBlend: 0.90,
    skyOvercast: 0.0,
    skyStorm: 0.0,
    skyCirrus: 0.22,
    skyMist: 0.15,
    sunDiskScale: 0.0,
    keyTint: 0x5c7be0,
    shadowTint: 0x2c478a,
    directWeight: 0.12,
    ambientWeight: 0.82,
    shadowSharpness: 0.15,
    microContrast: 0.96,
    spotlightDrama: 0.0,
    warmth: -0.35,
    fogColor: 0x1e3268,
    fogDensity: 0.000024,
    aerialLayerStrength: 0.42,
    fogSliceColor: 0x2e4980,
    fogSliceRim: 0x8b6bc9,
    fogSliceOpacity: 0.38,
    forceMistSlice: false,
    godRayStrength: 0.0,
    godRayColor: 0x818cf8,
    pinnedSunElRange: [-6.0, -3.5],
  },
  harsh_sun: {
    skyZenith: 0x0e4499,
    skyHorizon: 0x7cb8ee,
    skyBlend: 0.85,
    skyOvercast: 0.0,
    skyStorm: 0.0,
    skyCirrus: 0.0,
    skyMist: 0.0,
    sunDiskScale: 1.35,
    keyTint: 0xfffef8,
    shadowTint: 0x101c36,
    directWeight: 1.48,
    ambientWeight: 0.20,
    shadowSharpness: 1.50,
    microContrast: 1.32,
    spotlightDrama: 0.0,
    warmth: 0.02,
    fogColor: 0x629bd4,
    fogDensity: 0.000005,
    aerialLayerStrength: 0.06,
    fogSliceColor: 0xc8dcf0,
    fogSliceRim: 0x93c5fd,
    fogSliceOpacity: 0.16,
    forceMistSlice: false,
    godRayStrength: 0.0,
    godRayColor: 0xfef9c3,
    pinnedSunElRange: [32.0, 58.0],
  },
};

function _lfClamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function _lfSmoothstep(e0, e1, x) {
  if (e0 === e1) return x >= e1 ? 1.0 : 0.0;
  const t = _lfClamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

function largestRemainder100(rawScores) {
  const cleaned = {};
  let total = 0;
  for (const k of LIGHT_ARCHETYPE_ORDER) {
    const v = Math.max(0, Number(rawScores[k] || 0));
    cleaned[k] = v;
    total += v;
  }
  if (total <= 1e-12) {
    for (const k of LIGHT_ARCHETYPE_ORDER) cleaned[k] = k === "high_thin_veil" ? 1 : 0;
    total = 1;
  }
  const exact = {};
  const floors = {};
  let floorSum = 0;
  for (const k of LIGHT_ARCHETYPE_ORDER) {
    exact[k] = (100 * cleaned[k]) / total;
    floors[k] = Math.floor(exact[k]);
    floorSum += floors[k];
  }
  const remainder = 100 - floorSum;
  const remOrder = [...LIGHT_ARCHETYPE_ORDER].sort((a, b) => {
    const fa = exact[a] - floors[a];
    const fb = exact[b] - floors[b];
    if (fb !== fa) return fb - fa;
    if (exact[b] !== exact[a]) return exact[b] - exact[a];
    return LIGHT_ARCHETYPE_ORDER.indexOf(a) - LIGHT_ARCHETYPE_ORDER.indexOf(b);
  });
  const ints = { ...floors };
  for (let i = 0; i < remainder; i++) {
    ints[remOrder[i % remOrder.length]] += 1;
  }
  return { ints, exact };
}

function computeClientLightArchetypes(params) {
  const el = Number(params.sunElDeg ?? 0);
  const q10 = _lfClamp(Number(params.p10Pct ?? 20), 0, 100);
  const q50 = _lfClamp(Number(params.p50Pct ?? 50), q10, 100);
  const q90 = _lfClamp(Number(params.p90Pct ?? 80), q50, 100);
  const spread = Math.max(0, q90 - q10);

  const low = _lfClamp(Number(params.cloudLowPct ?? 15) / 100, 0, 1);
  const mid = _lfClamp(Number(params.cloudMidPct ?? 15) / 100, 0, 1);
  const high = _lfClamp(Number(params.cloudHighPct ?? 20) / 100, 0, 1);
  const isCoastal = Boolean(params.isCoastal);
  const fog = _lfClamp(
    params.fogPct != null ? Number(params.fogPct) / 100 : low * (isCoastal ? 0.82 : 0.40),
    0,
    1
  );
  const highTau =
    params.highOpticalDepth != null
      ? Math.max(0, Number(params.highOpticalDepth))
      : high * (0.65 + 1.15 * high);
  const aod = Math.max(0, Number(params.aod550 ?? 0.07));
  const visMi = Math.max(0.1, Number(params.visibilityMiles ?? 18));
  const rh = _lfClamp(Number(params.rhPct ?? 55), 0, 100);
  const canvas = _lfClamp(Number(params.canvasGlowScore ?? 45) / 100, 0, 1);
  const direct = _lfClamp(Number(params.directBeamPct ?? q50) / 100, 0, 1);
  const tDisk = _lfClamp(Number(params.terrainDiskFraction ?? 1.0), 0, 1);
  const fogTopFt = Number(params.fogTopFt ?? 0);
  const targetElevFt = Number(params.targetElevFt ?? 0);
  const invDtF = Number(params.inversionDeltaTF ?? 0);

  const clearanceFt = fogTopFt > 0 ? targetElevFt - fogTopFt : 9999;
  const aboveFogSea = fogTopFt > 0 && clearanceFt >= 120;
  const lowOverhead = aboveFogSea && (isCoastal || invDtF >= 1.2) ? low * 0.18 : low;
  const opaqueOverhead = 1 - (1 - lowOverhead) * (1 - mid);
  const p50n = q50 / 100;
  const p90n = q90 / 100;
  const p10n = q10 / 100;
  const spreadN = _lfClamp(spread / 70, 0, 1);

  const blueSolarGate = 1 - _lfSmoothstep(-2.2, 1.6, el);
  const goldSolarGate = _lfSmoothstep(-3.2, -0.4, el) * (1 - _lfSmoothstep(8.5, 14.5, el));
  const harshSolarGate = _lfSmoothstep(8.5, 17.5, el);

  const twilightSweet = Math.exp(-Math.pow((el + 5.5) / 4.2, 2));
  const rawBlue =
    blueSolarGate *
    (0.85 + 0.65 * twilightSweet) *
    (0.58 + 0.42 * (1 - 0.55 * opaqueOverhead)) *
    (1 + 0.28 * canvas * _lfSmoothstep(-9, -2, el)) *
    1.45;

  const goldBeam = Math.max(
    0.55 * p50n + 0.30 * p90n + 0.15 * direct,
    0.72 * canvas * (1 - 0.65 * lowOverhead)
  );
  const cloudSeaGoldBonus = aboveFogSea
    ? 0.28 * fog * _lfSmoothstep(100, 450, clearanceFt) * (0.4 + 0.6 * p90n)
    : 0;
  const buriedPen =
    fogTopFt > 0 ? 1 - 0.68 * _lfSmoothstep(80, -350, clearanceFt) * fog * (1 - p90n) : 1;
  const diskFactor = Math.max(0.35 + 0.65 * tDisk, 0.78 * canvas);
  const rawGold =
    goldSolarGate *
    Math.pow(Math.max(0.03, goldBeam + cloudSeaGoldBonus), 1.15) *
    buriedPen *
    diskFactor *
    1.65;

  const clearSky = (1 - opaqueOverhead) * (1 - 0.78 * high);
  const aodClarity = 1 - _lfSmoothstep(0.18, 0.58, aod);
  const visClarity = _lfSmoothstep(5, 14, visMi);
  const rawHarsh =
    harshSolarGate *
    Math.pow(0.55 * p50n + 0.45 * p10n, 1.25) *
    Math.pow(clearSky, 1.35) *
    (0.35 + 0.65 * aodClarity) *
    (0.40 + 0.60 * visClarity) *
    1.55;

  const cirrusScrim =
    _lfSmoothstep(0.18, 0.65, high) *
    (1 - 0.55 * _lfSmoothstep(3.2, 7.5, highTau)) *
    (1 - 0.78 * lowOverhead);
  const thinBrightMid =
    _lfSmoothstep(0.25, 0.70, mid) *
    (1 - _lfSmoothstep(0.55, 0.90, lowOverhead)) *
    _lfSmoothstep(0.25, 0.55, p50n) *
    (1 - _lfSmoothstep(0.76, 0.94, p50n));
  const scrimBell = Math.exp(-Math.pow((p50n - 0.58) / 0.30, 2));
  const veilGate = _lfSmoothstep(1, 9, el) * 0.92 + goldSolarGate * 0.35;
  const rawVeil =
    veilGate *
    Math.max(cirrusScrim * (0.45 + 0.55 * scrimBell), thinBrightMid * 0.85) *
    (1 - 0.35 * spreadN) *
    1.25;

  const uniformity = 1 - _lfSmoothstep(18, 56, spread);
  const lowBeamDark = (1 - _lfSmoothstep(0.15, 0.52, p50n)) * (1 - _lfSmoothstep(0.32, 0.70, p90n));
  const heavyDeck = _lfSmoothstep(0.55, 0.92, opaqueOverhead);
  const ceilVsMist = 0.55 + 0.45 * _lfSmoothstep(1.5, 7.0, visMi);
  const softboxGate = 0.22 * blueSolarGate + 0.95 * _lfSmoothstep(-2, 4, el);
  const rawSoftbox =
    softboxGate *
    heavyDeck *
    (0.35 + 0.65 * lowBeamDark) *
    (0.35 + 0.65 * uniformity) *
    ceilVsMist *
    1.45;

  const opaqueStorm = _lfSmoothstep(0.18, 0.45, opaqueOverhead);
  const brokenBell = Math.exp(-Math.pow((opaqueOverhead - 0.56) / 0.30, 2)) * opaqueStorm;
  const fractureSig = _lfSmoothstep(22, 58, spread) * _lfSmoothstep(0.38, 0.80, p90n);
  const spotContrast = _lfSmoothstep(0.12, 0.42, p50n) * (1 - _lfSmoothstep(0.74, 0.94, p50n));
  const sfcFogDamp = 1 - 0.68 * _lfSmoothstep(5.5, 1.5, visMi) * _lfSmoothstep(0.50, 0.85, fog);
  const stormVert = 0.45 + 0.55 * _lfSmoothstep(0.14, 0.48, mid + 0.55 * Math.max(0, lowOverhead - fog * 0.7));
  const brokenStruct = brokenBell * (0.48 * fractureSig + 0.34 * spotContrast + 0.18 * canvas);
  const corrBimodal = fractureSig * opaqueStorm * (0.55 + 0.45 * spotContrast);
  const rawStorm =
    _lfSmoothstep(-1, 3.5, el) *
    Math.max(brokenStruct * 1.40, corrBimodal * 1.42) *
    sfcFogDamp *
    stormVert *
    1.45;

  let invFogSig = 0;
  if (fogTopFt > 0) {
    const inOrNear =
      _lfSmoothstep(0.18, 0.65, fog) *
      _lfSmoothstep(-900, -100, clearanceFt) *
      (1 - _lfSmoothstep(240, 980, clearanceFt));
    const deepIn = _lfSmoothstep(0.35, 0.78, fog) * _lfSmoothstep(120, -220, clearanceFt);
    const overlooking =
      _lfSmoothstep(0.40, 0.82, fog) *
      _lfSmoothstep(120, 420, clearanceFt) *
      (1 - _lfSmoothstep(1500, 3200, clearanceFt)) *
      0.58;
    invFogSig = Math.max(inOrNear, deepIn * 0.96, overlooking);
  }
  const aodHaze = _lfSmoothstep(0.15, 0.52, aod) * 0.98;
  const visMist = _lfSmoothstep(12, 2.2, visMi) * 1.05;
  const humidMist = _lfSmoothstep(78, 95, rh) * (isCoastal ? 0.50 : 0.28) * (0.35 + 0.65 * fog);
  const diffCore = Math.max(invFogSig, aodHaze, visMist, humidMist);
  const diffCombo = _lfClamp(diffCore + 0.24 * Math.min(invFogSig, aodHaze + visMist), 0, 1.25);
  const diffGate = 0.35 * blueSolarGate + 1.0 * _lfSmoothstep(-3, 2.5, el);
  const rawDiff = diffGate * Math.pow(diffCombo, 1.05) * 1.50;

  const { ints, exact } = largestRemainder100({
    filtered_gold: rawGold,
    clearing_storm: rawStorm,
    atmospheric_diffusion: rawDiff,
    high_thin_veil: rawVeil,
    giant_softbox: rawSoftbox,
    blue_hour: rawBlue,
    harsh_sun: rawHarsh,
  });

  const rankedIds = [...LIGHT_ARCHETYPE_ORDER].sort((a, b) => {
    if (ints[b] !== ints[a]) return ints[b] - ints[a];
    if (exact[b] !== exact[a]) return exact[b] - exact[a];
    return LIGHT_ARCHETYPE_ORDER.indexOf(a) - LIGHT_ARCHETYPE_ORDER.indexOf(b);
  });
  const dominantId = rankedIds[0];
  const viableIds = rankedIds.filter((k) => ints[k] >= 20);
  if (viableIds.length === 0) viableIds.push(dominantId);

  return {
    dominant_id: dominantId,
    dominant_name: LIGHT_ARCHETYPE_META[dominantId].name,
    dominant_probability_pct: ints[dominantId],
    viable_threshold_pct: 20,
    viable_ids: viableIds,
    ranked_ids: rankedIds,
    probabilities: ints,
    probabilities_exact: exact,
  };
}

function getArchetypeMeta(id) {
  const fromServer = state.weatherReport?.light_archetype_catalog?.[id];
  return fromServer || LIGHT_ARCHETYPE_META[id] || LIGHT_ARCHETYPE_META.filtered_gold;
}

function gridSizeForTerrainSpan(spanM) {
  if (spanM >= 40000) return 1024;
  return 896;
}

function isPastShootDate(dateStr = state.date) {
  return Boolean(dateStr && dateStr < todayIso);
}

const VP_COLORS = [0x38bdf8, 0xa855f7, 0x22c55e];
const VP_HEX = ["#38bdf8", "#a855f7", "#22c55e"];

// ============================================================================
// DOM References & Slider Progress Sync (modern-web-guidance: slider)
// ============================================================================
const timeScrubber = document.getElementById("time-scrubber");
const timeOutput = document.getElementById("time-scrubber-output");
const loadingEl = document.getElementById("viewport-loading");
const loadingTitleEl = document.getElementById("loading-title");
const loadingTextEl = document.getElementById("loading-text");
const loadingStepEls = {
  sightlines: document.getElementById("loading-step-sightlines"),
  terrain: document.getElementById("loading-step-terrain"),
  weather: document.getElementById("loading-step-weather"),
};

function setGlobalLoadingState({ visible, title, subtitle, steps } = {}) {
  if (!loadingEl) return;
  if (typeof title === "string" && loadingTitleEl) {
    loadingTitleEl.textContent = title;
  }
  if (typeof subtitle === "string" && loadingTextEl) {
    loadingTextEl.textContent = subtitle;
  }
  if (steps && typeof steps === "object") {
    for (const [key, status] of Object.entries(steps)) {
      const el = loadingStepEls[key];
      if (!el) continue;
      el.classList.toggle("is-active", status === "active");
      el.classList.toggle("is-done", status === "done");
      el.classList.toggle("is-error", status === "error");
    }
  }
  if (typeof visible === "boolean") {
    loadingEl.hidden = !visible;
    loadingEl.setAttribute("aria-busy", String(visible));
  }
}
const vfOverlay = document.getElementById("viewfinder-overlay");
const vfHudReadout = document.getElementById("vf-hud-readout");
const cursorCoordsBar = document.getElementById("cursor-coords-bar");
const inspectorCard = document.getElementById("tripod-inspector-card");
const webcamTruthCard = document.getElementById("webcam-truth-card");
const btnToggleWebcamDrawer = document.getElementById("btn-toggle-webcam-drawer");
const btnCloseWebcamCard = document.getElementById("btn-close-webcam-card");
const btnSidebarOpenWebcam = document.getElementById("btn-sidebar-open-webcam");
const btnSnapWebcamCamera = document.getElementById("btn-snap-webcam-camera");
const btnResetWebcamSnap = document.getElementById("btn-reset-webcam-snap");
const webcamGhostOverlayEl = document.getElementById("webcam-ghost-overlay");
const toggleWebcamGhostEl = document.getElementById("toggle-webcam-ghost");
const webcamGhostOpacityEl = document.getElementById("webcam-ghost-opacity");
const valWebcamGhostOpacityEl = document.getElementById("val-webcam-ghost-opacity");
const weatherDisclosure = document.getElementById("weather-disclosure");
const btnMap2dMode = document.getElementById("btn-map2d-mode");
const btnOrbitMode = document.getElementById("btn-orbit-mode");
const viewportStageEl = document.getElementById("viewport-stage");
const hudClickModeGroup = document.getElementById("hud-click-mode-group");

function syncSliderValue(input) {
  const field = input.closest(".slider-field");
  if (!field) return;
  field.style.setProperty("--attr-min", input.min || "0");
  field.style.setProperty("--attr-max", input.max || "100");
  field.style.setProperty("--control-value", input.value);
}

function formatMinutesToHHMM(totalMinutes) {
  const mins = Math.round(totalMinutes);
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

function parseHHMMToMinutes(hhmm) {
  if (!hhmm || !hhmm.includes(":")) return 17 * 60 + 18;
  const [h, m] = hhmm.split(":").map((n) => parseInt(n, 10));
  return h * 60 + m;
}

function compassLabel(azDeg) {
  const dirs = [
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
  ];
  const idx = Math.round((((azDeg % 360) + 360) % 360) / 22.5) % 16;
  return dirs[idx];
}

// ============================================================================
// Three.js Dual-Scene GPU Volumetric Pipeline, Sky Dome, Camera & Controls
// ============================================================================
const container = document.getElementById("canvas-container");
const worldScene = new THREE.Scene();
const scene = worldScene;
worldScene.background = new THREE.Color(0x060a13);
worldScene.fog = new THREE.FogExp2(0x0b1930, 0.0000045);

const overlayScene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  48,
  container.clientWidth / Math.max(container.clientHeight, 1),
  2.0,
  220000
);
camera.position.set(-5400, 2900, -4900);

const renderer = new THREE.WebGLRenderer({
  antialias: false,
  powerPreference: "high-performance",
  stencil: false,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
renderer.setSize(container.clientWidth, container.clientHeight);
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = false;
controls.maxDistance = 95000;
controls.minDistance = 2.5;
controls.screenSpacePanning = false;
controls.panSpeed = 1.25;
controls.rotateSpeed = 2.1;
controls.zoomSpeed = 1.15;
controls.mouseButtons = {
  LEFT: THREE.MOUSE.PAN,
  MIDDLE: THREE.MOUSE.DOLLY,
  RIGHT: THREE.MOUSE.ROTATE,
};
controls.touches = {
  ONE: THREE.TOUCH.PAN,
  TWO: THREE.TOUCH.DOLLY_ROTATE,
};
controls.target.set(0, 900, 0);

// World scene groups (rendered into `sceneRT` with hardware `DepthTexture` BEFORE 3D Volumetric Atmosphere)
const atmosphereGroup = new THREE.Group();
const terrainGroup = new THREE.Group();
const trailsGroup = new THREE.Group();
const parkTrailsGroup = new THREE.Group();
const viewfinderCanopyGroup = new THREE.Group();
viewfinderCanopyGroup.visible = false;
worldScene.add(atmosphereGroup);
worldScene.add(terrainGroup);
worldScene.add(trailsGroup);
worldScene.add(parkTrailsGroup);
worldScene.add(viewfinderCanopyGroup);

// Crisp 3D HUD & analytical vector overlays (rendered AFTER depth-aware volumetric composite)
const lightFieldGroup = new THREE.Group();
const sunBeamsGroup = new THREE.Group();
const customPinGroup = new THREE.Group();
const recommendedTrailGroup = new THREE.Group();
const quietPinsGroup = new THREE.Group();
overlayScene.add(lightFieldGroup);
overlayScene.add(sunBeamsGroup);
overlayScene.add(customPinGroup);
overlayScene.add(recommendedTrailGroup);
overlayScene.add(quietPinsGroup);

let quietPinMeshes = [];
let quietPinEntries = [];
let renderedTrailIndex = [];
let canopyHorizonReqSeq = 0;

function isViewfinderCameraMode(mode = state.cameraMode) {
  return mode !== "orbit" && mode !== "map2d";
}

function formatCanopySourceTag(source) {
  if (!source) return "";
  if (source.includes("3dep_lidar")) return "3DEP LiDAR 2m";
  if (source.includes("meta_wri")) return "CHM 1m";
  if (source.includes("nlcd")) return "NLCD 30m";
  return "";
}

function updateViewfinderCanopyBadge(data) {
  const badgeEl = document.getElementById("vf-canopy-badge");
  const titleEl = document.getElementById("vf-canopy-title");
  const detailEl = document.getElementById("vf-canopy-detail");
  if (!badgeEl || !titleEl || !detailEl) return;

  if (!isViewfinderCameraMode() || !data) {
    badgeEl.hidden = true;
    badgeEl.classList.remove("is-open", "is-partial", "is-occluded");
    return;
  }

  badgeEl.hidden = false;
  badgeEl.classList.remove("is-open", "is-partial", "is-occluded");
  if (data.loading) {
    titleEl.textContent = "Checking foreground canopy…";
    detailEl.textContent = "";
    return;
  }
  const st = data.status || "open";
  if (st === "open") badgeEl.classList.add("is-open");
  else if (st === "partial") badgeEl.classList.add("is-partial");
  else if (st === "occluded") badgeEl.classList.add("is-occluded");

  titleEl.textContent = data.label || "Canopy Checked";
  const srcTag = formatCanopySourceTag(data.source);
  detailEl.textContent = [data.detail, srcTag].filter(Boolean).join(" · ");
}

function buildViewfinderCanopyBand(eyeWorld, data) {
  disposeObjectTree(viewfinderCanopyGroup);
  if (!eyeWorld || !data || !Array.isArray(data.ring_center_deg) || data.ring_center_deg.length < 12) {
    viewfinderCanopyGroup.visible = false;
    return;
  }

  const ringC = data.ring_center_deg;
  const ringB = Array.isArray(data.ring_best_12m_deg) ? data.ring_best_12m_deg : ringC;
  const n = ringC.length;

  // Check if any azimuth has meaningful foreground foliage rising above -12°
  let maxEl = -90;
  for (let i = 0; i < n; i++) {
    if (ringC[i] > maxEl) maxEl = ringC[i];
  }
  if (maxEl < -12.0) {
    viewfinderCanopyGroup.visible = false;
    return;
  }

  const radius = 125.0; // Near-field horizon dome (closer rock <125m naturally depth-occludes it)
  const positions = [];
  const vFrac = []; // 0 = bottom of foliage skirt, 1 = upper treeline edge
  const vCenterEl = [];
  const vBestEl = [];
  const vAzRad = [];

  for (let i = 0; i < n; i++) {
    const iNext = (i + 1) % n;
    const az0 = (i / n) * Math.PI * 2;
    const az1 = ((i + 1) / n) * Math.PI * 2;

    const cEl0 = Math.max(-22, Math.min(74, Number(ringC[i] ?? -22)));
    const cEl1 = Math.max(-22, Math.min(74, Number(ringC[iNext] ?? -22)));
    const bEl0 = Math.max(-22, Math.min(74, Number(ringB[i] ?? cEl0)));
    const bEl1 = Math.max(-22, Math.min(74, Number(ringB[iNext] ?? cEl1)));

    // Keep bottom of skirt ~28° below eye level; upper rim tracks real CHM canopy horizon angle
    const botEl = -28 * (Math.PI / 180);
    const topEl0 = Math.max(botEl + 0.01, cEl0 * (Math.PI / 180));
    const topEl1 = Math.max(botEl + 0.01, cEl1 * (Math.PI / 180));

    const pt = (az, el) => {
      const ce = Math.cos(el);
      return [
        eyeWorld.x + Math.sin(az) * ce * radius,
        eyeWorld.y + Math.sin(el) * radius,
        eyeWorld.z - Math.cos(az) * ce * radius,
      ];
    };

    const p0b = pt(az0, botEl);
    const p1b = pt(az1, botEl);
    const p0t = pt(az0, topEl0);
    const p1t = pt(az1, topEl1);

    positions.push(...p0b, ...p1b, ...p1t, ...p0b, ...p1t, ...p0t);
    vFrac.push(0, 0, 1, 0, 1, 1);
    vCenterEl.push(cEl0, cEl1, cEl1, cEl0, cEl1, cEl0);
    vBestEl.push(bEl0, bEl1, bEl1, bEl0, bEl1, bEl0);
    vAzRad.push(az0, az1, az1, az0, az1, az0);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("aFrac", new THREE.Float32BufferAttribute(vFrac, 1));
  geo.setAttribute("aCenterEl", new THREE.Float32BufferAttribute(vCenterEl, 1));
  geo.setAttribute("aBestEl", new THREE.Float32BufferAttribute(vBestEl, 1));
  geo.setAttribute("aAzRad", new THREE.Float32BufferAttribute(vAzRad, 1));

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    vertexShader: /* glsl */ `
      attribute float aFrac;
      attribute float aCenterEl;
      attribute float aBestEl;
      attribute float aAzRad;
      varying float vFrac;
      varying float vCenterEl;
      varying float vBestEl;
      varying float vAzRad;
      void main() {
        vFrac = aFrac;
        vCenterEl = aCenterEl;
        vBestEl = aBestEl;
        vAzRad = aAzRad;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vFrac;
      varying float vCenterEl;
      varying float vBestEl;
      varying float vAzRad;
      void main() {
        // Hide bare sectors where no trees rise above -15 deg
        float hasCanopy = smoothstep(-15.0, -7.0, vCenterEl);
        if (hasCanopy < 0.02) discard;

        float curEl = mix(-28.0, vCenterEl, vFrac);
        // Subtle organic vertical gradient: denser dark-pine shadow near base, airy soft mist near crown rim
        vec3 deepPine = vec3(0.06, 0.14, 0.09);
        vec3 crownRim = vec3(0.24, 0.48, 0.32);
        float rimGlow = smoothstep(0.90, 0.995, vFrac);
        float dashHint = 0.5 + 0.5 * sin(vAzRad * 110.0);

        // If the 12 m trailside scout buffer dips >= 3° below the centerline canopy, soften upper band
        // and draw a subtle warm-sage dotted line showing the estimated nearby gap height!
        float gapDrop = max(0.0, vCenterEl - vBestEl);
        float hasNearbyGap = smoothstep(2.5, 6.0, gapDrop);
        float inGapZone = smoothstep(vBestEl - 0.6, vBestEl + 1.2, curEl) * hasNearbyGap;
        float gapLine = exp(-pow((curEl - vBestEl) / 0.55, 2.0)) * hasNearbyGap * step(0.35, dashHint);

        vec3 col = mix(deepPine, crownRim, rimGlow * 0.72);
        col = mix(col, vec3(0.88, 0.76, 0.36), gapLine * 0.85);

        float baseAlpha = mix(0.46, 0.30, vFrac) * mix(1.0, 0.52, inGapZone);
        float alpha = clamp(baseAlpha + rimGlow * 0.28 + gapLine * 0.36, 0.0, 0.68) * hasCanopy;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 8;
  viewfinderCanopyGroup.add(mesh);
  viewfinderCanopyGroup.visible = isViewfinderCameraMode() && state.showViewfinderCanopyBand;
}

async function loadViewfinderCanopyHorizon(lat, lon, eyeWorld, targetMeta = null) {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
  const reqId = ++canopyHorizonReqSeq;
  state.activeCanopyHorizon = null;
  disposeObjectTree(viewfinderCanopyGroup);
  updateViewfinderCanopyBadge({ loading: true });

  const params = new URLSearchParams({
    lat: lat.toFixed(6),
    lon: lon.toFixed(6),
    span_m: String(Math.round(state.terrainPatch?.span_m || 28000)),
  });
  if (state.parkId) params.set("park", state.parkId);
  if (targetMeta?.lat != null && targetMeta?.lon != null) {
    params.set("target_lat", Number(targetMeta.lat).toFixed(6));
    params.set("target_lon", Number(targetMeta.lon).toFixed(6));
    if (targetMeta.elevM != null && Number.isFinite(Number(targetMeta.elevM))) {
      params.set("target_elev_m", Number(targetMeta.elevM).toFixed(1));
    }
    if (targetMeta.name) params.set("target_name", String(targetMeta.name));
  } else if (targetMeta?.azDeg != null) {
    params.set("target_az_deg", Number(targetMeta.azDeg).toFixed(1));
  }

  try {
    const resp = await fetch(`/api/canopy-horizon?${params.toString()}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (reqId !== canopyHorizonReqSeq || !isViewfinderCameraMode()) return;
    state.activeCanopyHorizon = data;
    updateViewfinderCanopyBadge(data);
    buildViewfinderCanopyBand(eyeWorld, data);
    wakeRenderLoop(true);
  } catch (err) {
    if (reqId !== canopyHorizonReqSeq) return;
    console.warn("[Canopy] Horizon fetch failed:", err);
    updateViewfinderCanopyBadge(null);
  }
}

// Initialize GPU WebGL2 Volumetric Atmosphere (enabled & evolving by default)
const volumetricEngine = new VolumetricAtmosphereEngine(renderer, camera);
volumetricEngine.setQualityMode("balanced");
volumetricEngine.evolveFluid = state.showAtmosphere;

// ============================================================================
// Lightweight 3D Probabilistic Fog-Sea Elevation Slice (P10 / P50 / P90 Band)
// Runs at 60 FPS on mobile & desktop WebGL with zero fluid solver overhead.
// ============================================================================
const fogSeaSliceGroup = new THREE.Group();
const fogSeaSliceMat = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide,
  uniforms: {
    uColor: { value: new THREE.Color(0xc8dcf0) },
    uRimColor: { value: new THREE.Color(0xfbbf24) },
    uOpacity: { value: 0.42 },
    uBandTint: { value: 0.5 }, // 0.0 = P10, 0.5 = P50, 1.0 = P90
    uCloudTime: { value: 0.0 },
    uDiffusionMode: { value: 0.0 }, // 1.0 = multi-band organic coastal mist
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    precision mediump float;
    varying vec2 vUv;
    uniform vec3 uColor;
    uniform vec3 uRimColor;
    uniform float uOpacity;
    uniform float uBandTint;
    uniform float uCloudTime;
    uniform float uDiffusionMode;

    float fogHash(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }

    float fogNoise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(fogHash(i), fogHash(i + vec2(1.0, 0.0)), u.x),
        mix(fogHash(i + vec2(0.0, 1.0)), fogHash(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    void main() {
      vec2 centered = (vUv - 0.5) * 2.0;
      float r = length(centered);
      float edgeFade = 1.0 - smoothstep(0.48, 1.0, r);
      vec2 drift = vec2(uCloudTime * 0.018, -uCloudTime * 0.011);
      float n1 = fogNoise(vUv * 8.5 + drift);
      float n2 = fogNoise(vUv * 19.0 - drift * 1.4);
      float mistTex = mix(0.84 + 0.16 * n1, 0.52 + 0.48 * (n1 * 0.65 + n2 * 0.35), uDiffusionMode);
      vec3 col = mix(uColor, uRimColor, (0.14 + 0.22 * (1.0 - edgeFade)) * (0.7 + 0.3 * n1));
      float alpha = clamp(uOpacity * mistTex * edgeFade, 0.0, 0.72);
      if (alpha < 0.01) discard;
      gl_FragColor = vec4(col, alpha);
    }
  `,
});
const fogSeaSliceMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, 1, 1), fogSeaSliceMat);
fogSeaSliceMesh.rotation.x = -Math.PI / 2;
fogSeaSliceMesh.renderOrder = 2;
fogSeaSliceMesh.visible = false;
fogSeaSliceGroup.add(fogSeaSliceMesh);
atmosphereGroup.add(fogSeaSliceGroup);

// Lightweight 60 FPS Hybrid Volumetric God-Ray Shafts (always-on for Clearing Storm & grazing breaks
// in BOTH 3D Map and Tripod views — zero WebGL2 fluid solver overhead!)
const hybridGodRaysGroup = new THREE.Group();
hybridGodRaysGroup.visible = false;
atmosphereGroup.add(hybridGodRaysGroup);
let activeHybridGodRayMaterials = [];
let _lastHybridGodRaysKey = "";

// Shared 380 km Rust Radiative-Transfer Corridor LUT GLSL helper (used by both Sky Dome & Terrain)
const CORRIDOR_LUT_GLSL1 = /* glsl */ `
  uniform sampler2D uCorridorLutTex;
  uniform float uHasCorridorHorizon;
  uniform float uUseCorridorAtmo;
  uniform float uCorridorLutSunElDeg;

  vec4 sampleCorridorLut(float azimuthDeg, float zAslM) {
    float uAz = fract(azimuthDeg / 360.0) + (0.5 / 180.0);
    float vNorm = pow(clamp(max(0.0, zAslM) / 12500.0, 0.0, 1.0), 1.0 / 1.6);
    float vAlt = vNorm * (31.0 / 32.0) + (0.5 / 32.0);
    return texture2D(uCorridorLutTex, vec2(uAz, vAlt));
  }

  float decodeCorridorHorizonDeg(float alphaByteNorm) {
    return -6.0 + 32.0 * alphaByteNorm;
  }

  vec3 computeCorridorAtmoModulation(vec3 lutRgb, float zAslM) {
    float dipDeg = 1.015 * sqrt(max(0.0, zAslM * 0.001));
    float locEl = clamp(uCorridorLutSunElDeg + dipDeg * 0.52, -1.8, 89.0);
    float sinEl = sin(radians(max(0.0, locEl)));
    float amRay = exp(-max(0.0, zAslM) / 8434.0) / (sinEl + 0.15 * pow(max(0.25, locEl + 3.885), -1.253));
    float amAer = exp(-max(0.0, zAslM) / 1800.0) * 0.72 / (sinEl + 0.09 * pow(max(0.25, locEl + 2.2), -1.15));
    float o3Slant = 12.2 / sqrt(1.0 + 150.0 * sinEl * sinEl);
    vec3 tauRef = vec3(0.056, 0.110, 0.220) * amRay
                + vec3(0.036, 0.045, 0.056) * amAer
                + vec3(0.026, 0.020, 0.002) * o3Slant;
    vec3 clearRef = exp(-tauRef);
    float redMod   = clamp(lutRgb.r / max(0.032, clearRef.r), 0.0, 1.30);
    float greenMod = mix(redMod, clamp(lutRgb.g / max(0.025, clearRef.g), 0.0, 1.30), smoothstep(0.02, 0.08, clearRef.g));
    float blueMod  = mix(greenMod, clamp(lutRgb.b / max(0.025, clearRef.b), 0.0, 1.30), smoothstep(0.02, 0.08, clearRef.b));
    return vec3(redMod, greenMod, blueMod);
  }
`;

// ============================================================================
// Unified Continuous Physical Radiative-Transfer Sky Dome (60 FPS Always-On)
// Synthesizes 380 km corridor beam + 3 local cloud decks (Low Cumulus/Stratus,
// Mid Altocumulus, High Cirrus Veil) + emergent radial Mie crepuscular scattering
// + horizon mist/fog continuously for every weather combination.
// ============================================================================
const SKY_DOME_VERTEX = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vWorldDir = normalize(position);
    vec4 wp = modelMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_DOME_FRAGMENT = /* glsl */ `
  precision highp float;
  varying vec3 vWorldDir;
  uniform vec3 uSunDirWorld;
  uniform float uSunElDeg;
  uniform float uSunAzDeg;
  uniform vec3 uMoonDirWorld;
  uniform float uMoonElDeg;
  uniform float uMoonIllum;
  uniform float uCloudTime;
  uniform vec2 uWindDirENU;

  // Continuous physical forecast inputs (for active P10 / P50 / P90 realization)
  uniform float uBeamTrans;      // 0..1 corridor solar transmittance
  uniform float uBeamSpread;     // 0..1 corridor uncertainty / convective fracture
  uniform float uLowCloud;       // 0..1 local low stratus / cumulus fraction
  uniform float uMidCloud;       // 0..1 local mid altocumulus / altostratus fraction
  uniform float uHighCloud;      // 0..1 local high cirrus / veil fraction
  uniform float uHighTau;        // 0..4 cirrus optical depth
  uniform float uFogImmersion;   // 0..1 local valley/coastal fog immersion
  uniform float uAodHaze;        // 0..1 CAMS aerosol + humid Mie haze
  uniform float uCanvasGlow;     // 0..1 overhead cloud-canvas illumination potential
  uniform float uVolumetricActive; // 1.0 when real 3D HRRR/GOES volumetric raymarcher owns the clouds
  uniform vec3 uHorizonTint;     // synced with scene.fog.color for seamless horizon dissolve
${CORRIDOR_LUT_GLSL1}

  float starHash(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  float skyHash2(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float skyNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(skyHash2(i), skyHash2(i + vec2(1.0, 0.0)), u.x),
      mix(skyHash2(i + vec2(0.0, 1.0)), skyHash2(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float skyFbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 4; i++) {
      v += a * skyNoise(p);
      p = rot * p * 2.06;
      a *= 0.5;
    }
    return v;
  }

  float skyFbmFast(vec2 p) {
    float v = 0.55 * skyNoise(p);
    p = mat2(0.80, 0.60, -0.60, 0.80) * p * 2.12;
    v += 0.30 * skyNoise(p);
    p = mat2(0.80, 0.60, -0.60, 0.80) * p * 2.08;
    v += 0.15 * skyNoise(p);
    return v;
  }

  float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(0.04, 1.0 + g2 - 2.0 * g * cosTheta);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
  }

  // Curved-Earth spherical shell UV projection so clouds naturally foreshorten toward the horizon
  vec2 cloudShellUv(vec3 d, float shellAltKm) {
    float yPos = max(d.y, 0.0);
    float rNorm = shellAltKm / 6371.0;
    float pathLen = sqrt(yPos * yPos + 2.0 * rNorm) - yPos;
    // Clamp grazing distance so horizon clouds never alias into infinite frequency
    float distKm = min(pathLen * 6371.0, shellAltKm * 15.0 + 36.0);
    return (d.xz * distKm) / max(3.5, shellAltKm * 4.8);
  }

  // Physical incident solar spectrum reaching a cloud deck at altitude altKm (Rayleigh + Chappuis ozone + 380km corridor LUT)
  vec3 incidentSunAtAlt(float altKm, out float corridorAccess) {
    // Curved-Earth horizon dip: high cirrus at 9.5 km still sees sun ~3.1 deg higher than sea level!
    float dipDeg = 1.015 * sqrt(max(0.0, altKm));
    float elLoc = uSunElDeg + dipDeg;
    float vis = smoothstep(-3.8, 0.6, elLoc);
    if (vis <= 0.001) {
      corridorAccess = 0.0;
      return vec3(0.0);
    }

    float sinEl = sin(radians(max(elLoc, 0.08)));
    float am = clamp(1.0 / (sinEl + 0.14 * pow(max(0.15, elLoc + 3.6), -1.2)), 1.0, 32.0);
    // Physical Rayleigh + aerosol + ozone Chappuis (absorbs green/orange at low sun -> magenta/crimson-violet!)
    float altDecay = exp(-altKm / 7.8);
    vec3 tau = vec3(0.046, 0.118, 0.258) * (am * (0.45 + 0.55 * altDecay))
             + vec3(0.045, 0.068, 0.095) * (uAodHaze * am * 0.45)
             + vec3(0.024, 0.030, 0.004) * min(am, 16.0);
    vec3 spec = exp(-tau);
    // Boost crimson-rose-magenta Chappuis sunset chromaticity right near elLoc -2..+5 deg
    float twilightRed = smoothstep(-3.2, 0.8, elLoc) * (1.0 - smoothstep(4.5, 13.0, elLoc));
    vec3 sunsetChroma = mix(vec3(1.0, 0.34, 0.42), vec3(1.0, 0.68, 0.30), smoothstep(-1.5, 4.5, elLoc));
    spec = mix(spec, max(spec, sunsetChroma * 0.88), twilightRed * 0.58);

    // Couple with real 380 km Rust radiative-transfer corridor LUT when near sunrise/sunset
    float corrTrans = uBeamTrans;
    vec3 corrTint = vec3(1.0);
    if (uUseCorridorAtmo > 0.5) {
      float nearLut = 1.0 - smoothstep(8.0, 22.0, abs(uSunElDeg - uCorridorLutSunElDeg));
      vec4 lut = sampleCorridorLut(uSunAzDeg, altKm * 1000.0);
      vec3 cMod = computeCorridorAtmoModulation(lut.rgb, altKm * 1000.0);
      float cLum = clamp(dot(cMod, vec3(0.54, 0.34, 0.12)), 0.0, 1.25);
      // Higher cloud decks clear distant low-cloud blockers more easily than ground level
      float altBoost = mix(uBeamTrans, max(uBeamTrans, min(1.0, uBeamTrans * 1.25 + 0.14 * (altKm / 10.0))), smoothstep(2.0, 9.5, altKm));
      corrTrans = mix(altBoost, clamp(mix(altBoost, cLum, 0.55), 0.02, 1.15), nearLut);
      corrTint = mix(vec3(1.0), clamp(cMod / max(0.08, cLum), 0.45, 1.38), nearLut * 0.65);
    } else {
      corrTrans = mix(uBeamTrans, min(1.0, uBeamTrans * 1.18 + 0.08 * (altKm / 10.0)), smoothstep(2.0, 9.5, altKm));
    }

    corridorAccess = clamp(corrTrans * vis, 0.0, 1.15);
    return spec * corrTint * corridorAccess;
  }

  // Fast billowing low+mid cumulus silhouette used BOTH for cloud rendering AND radial crepuscular raymarch
  float sampleCumulusOccluder(vec3 d, float drift) {
    if (d.y < -0.02 || (uLowCloud < 0.03 && uMidCloud < 0.08)) return 0.0;
    vec2 uv = cloudShellUv(d, 1.8) + uWindDirENU * (drift * 0.45);
    float n1 = skyFbmFast(uv * 0.42 + vec2(1.7, -0.9));
    float n2 = skyFbmFast(uv * 1.18 - vec2(drift * 0.25, -drift * 0.15));
    // Billowing cauliflower profile when fractured; smoother continuous blanket when overcast
    float billow = mix(n1 * 0.72 + n2 * 0.28, n1 * 0.55 + (1.0 - abs(n2 * 2.0 - 1.0)) * 0.45, uBeamSpread);
    float effCov = clamp(max(uLowCloud, uMidCloud * 0.68), 0.0, 1.0);
    float thresh = mix(0.76, 0.18, effCov);
    float softness = mix(0.14, 0.28, 1.0 - uBeamSpread * 0.55);
    float horizonFade = smoothstep(-0.02, 0.09, d.y);
    return smoothstep(thresh, thresh + softness, billow) * horizonFade * smoothstep(0.03, 0.18, effCov);
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float y = clamp(dir.y, -0.25, 1.0);
    float horizonFactor = pow(1.0 - clamp(y, 0.0, 1.0), 2.65);
    vec3 sunDir = normalize(uSunDirWorld);
    float sunCos = clamp(dot(dir, sunDir), -1.0, 1.0);
    float antiSunCos = clamp(dot(dir, -sunDir), 0.0, 1.0);
    float el = uSunElDeg;
    float drift = uCloudTime * 0.018;

    // 1. Physical Clear-Sky Rayleigh + Chappuis Ozone + Aerosol Haze Base
    float tNight = 1.0 - smoothstep(-10.5, -2.5, el);
    float tBlueHour = smoothstep(-10.5, -3.5, el) * (1.0 - smoothstep(-0.5, 6.5, el));
    float tGolden = smoothstep(-2.8, 2.2, el) * (1.0 - smoothstep(8.5, 18.0, el));
    float tDay = smoothstep(7.0, 20.0, el);
    float wSum = max(tNight + tBlueHour + tGolden + tDay, 0.001);

    vec3 zenithCol = (
      vec3(0.012, 0.024, 0.060) * tNight +
      vec3(0.042, 0.125, 0.340) * tBlueHour +
      vec3(0.082, 0.235, 0.520) * tGolden +
      vec3(0.105, 0.335, 0.720) * tDay
    ) / wSum;

    vec3 horizCol = (
      vec3(0.028, 0.052, 0.110) * tNight +
      vec3(0.165, 0.255, 0.520) * tBlueHour +
      vec3(0.380, 0.435, 0.580) * tGolden +
      vec3(0.470, 0.675, 0.880) * tDay
    ) / wSum;

    // Aerosol / coastal haze whitens and warms/cools the horizon naturally
    vec3 hazeHorizonCol = mix(vec3(0.55, 0.64, 0.74), vec3(0.76, 0.83, 0.89), tDay) * (0.28 + 0.72 * smoothstep(-6.0, 6.0, el));
    horizCol = mix(horizCol, hazeHorizonCol, clamp(uAodHaze * 0.55, 0.0, 0.62));
    vec3 skyCol = mix(zenithCol, horizCol, horizonFactor);

    // Anti-solar Belt of Venus (rose-magenta ozone scatter) & Earth's deep indigo shadow wedge
    float clearSkyOpen = 1.0 - clamp(max(uLowCloud, uMidCloud * 0.85), 0.0, 0.92);
    float beltBand = exp(-pow((y - 0.085) / 0.085, 2.0)) * pow(antiSunCos, 1.3);
    skyCol = mix(skyCol, vec3(0.76, 0.40, 0.68), beltBand * (tBlueHour * 0.72 + tGolden * 0.42) * clearSkyOpen);
    float earthShadow = smoothstep(0.07, -0.02, y) * pow(antiSunCos, 1.2);
    skyCol = mix(skyCol, vec3(0.042, 0.088, 0.235), earthShadow * (tBlueHour * 0.75 + tGolden * 0.44) * clearSkyOpen);

    // Circumsolar Mie forward scatter & horizon twilight glow (balanced so low sun never blinds terrain/horizon)
    float sunGlowVis = smoothstep(-6.5, 2.2, el);
    float mieCore = pow(max(sunCos, 0.0), 10.0) * exp(-abs(y) * 3.2);
    float mieBroad = pow(max(sunCos, 0.0), 2.4) * horizonFactor;
    vec3 dawnDuskGlow = mix(vec3(0.92, 0.32, 0.24), vec3(0.98, 0.70, 0.32), smoothstep(-2.5, 7.5, el));
    float corridorGlowFactor = 0.14 + 0.86 * clamp(uBeamTrans, 0.0, 1.0);
    float overcastDamp = 1.0 - smoothstep(0.68, 0.96, uLowCloud) * (1.0 - uBeamSpread * 0.65);
    skyCol += dawnDuskGlow * (mieCore * 0.26 + mieBroad * (0.15 + 0.12 * uAodHaze)) * sunGlowVis * corridorGlowFactor * overcastDamp;

    // 2. Solar Disk & Veil Aureole (Beer-Lambert extinction across ALL cloud decks: low, mid, high cirrus veil)
    float skyCloudOcc = 0.0;
    if (el > -1.4 && y > -0.03) {
      float angDeg = degrees(acos(clamp(sunCos, -1.0, 1.0)));
      float sinEl = sin(radians(max(el, 0.12)));
      float airMass = clamp(1.0 / (sinEl + 0.12 * pow(max(0.0, el + 2.8), -0.75)), 1.0, 28.0);
      vec3 sunExt = exp(-vec3(0.048, 0.122, 0.255) * airMass);
      float horizonCut = smoothstep(-1.2, 0.15, el);

      // Total slant optical depth along the solar ray from Low, Mid, and High Cirrus Veil decks
      float veilTau = uHighCloud * max(0.55, uHighTau) * 1.65;
      float tauDisk = uLowCloud * 6.8 + uMidCloud * 4.2 + veilTau;
      float beamGate = clamp(uBeamTrans, 0.0, 1.0);

      // Direct crisp solar disk vanishes smoothly under High Thin Veil (exp(-tau)) & disappears under overcast!
      float sharpDiskVis = beamGate * exp(-tauDisk * 1.45) * (1.0 - smoothstep(0.55, 0.92, uLowCloud));
      float diskMask = 1.0 - smoothstep(0.24, 0.38, angDeg);

      // Controlled aureole so low horizon sun stays legible without washing out the sky or ridges
      float veilFactor = smoothstep(0.25, 0.80, uHighCloud) * (1.0 - smoothstep(0.45, 0.85, max(uLowCloud, uMidCloud)));
      float aureoleWidth = mix(1.05, 3.2, veilFactor);
      float aureoleVis = beamGate * exp(-max(0.0, tauDisk - 1.35) * 0.58) * (1.0 - smoothstep(0.72, 0.96, max(uLowCloud, uMidCloud)));
      float aureole = exp(-angDeg / aureoleWidth) * mix(0.26, 0.18, veilFactor)
                    + exp(-angDeg / 5.5) * (0.06 + 0.10 * uAodHaze + 0.10 * veilFactor);
      float iceHalo22 = 0.055 * veilFactor * exp(-pow((angDeg - 22.0) / 2.6, 2.0)) * beamGate;
      vec3 veilMilkyCol = mix(sunExt, vec3(0.96, 0.92, 0.86), veilFactor * 0.40);

      skyCol += sunExt * (diskMask * 1.45 * sharpDiskVis) * horizonCut;
      skyCol += veilMilkyCol * (aureole * 0.42 * aureoleVis + iceHalo22) * horizonCut;
    }

    // 3. Lunar Disk in twilight / night
    if (uMoonElDeg > -0.8 && uMoonIllum > 0.03 && el < -2.0 && y > -0.02) {
      vec3 moonDir = normalize(uMoonDirWorld);
      float moonCos = clamp(dot(dir, moonDir), -1.0, 1.0);
      float mAng = degrees(acos(moonCos));
      float mDisk = 1.0 - smoothstep(0.24, 0.34, mAng);
      float mGlow = exp(-mAng / 1.9) * 0.24;
      skyCol += vec3(0.84, 0.90, 1.0) * (mDisk * 1.55 + mGlow) * uMoonIllum * smoothstep(-0.6, 1.0, uMoonElDeg);
    }

    // 4. Fallback 2D Cloud Decks (only rendered when 3D HRRR/GOES volumetric raymarcher is toggled OFF)
    float dayAmbient = 0.06 + 0.94 * smoothstep(-8.5, 6.0, el);
    vec3 skyAmbientTop = mix(vec3(0.14, 0.22, 0.38), vec3(0.60, 0.72, 0.86), smoothstep(-4.0, 14.0, el)) * dayAmbient;

    if (y > -0.02 && uVolumetricActive < 0.5) {
      float horizonFade = smoothstep(-0.03, 0.015, y);

      // --- DECK 3: High Cirrus & Alpenglow Veil (~9.5 km ASL) ---
      if (uHighCloud > 0.04) {
        float highAccess = 0.0;
        vec3 highSun = incidentSunAtAlt(9.5, highAccess);
        vec2 ciUv = cloudShellUv(dir, 9.5) + uWindDirENU * (drift * 0.95);
        vec2 streakUv = vec2(ciUv.x * 1.65 + ciUv.y * 0.45, ciUv.y * 0.65 - ciUv.x * 0.25);
        float c1 = skyFbm(streakUv * 0.55 + vec2(2.1, -0.7));
        float c2 = skyFbm(streakUv * 1.45 - vec2(drift * 0.4, 0.15));
        float ciThresh = mix(0.68, 0.24, uHighCloud);
        float ciFilaments = smoothstep(ciThresh, ciThresh + 0.28, c1 * 0.65 + c2 * 0.35);
        // Optically thin continuous scrim when high cloud cover is high
        float scrimFloor = smoothstep(0.40, 0.92, uHighCloud) * clamp(uHighTau * 0.22, 0.05, 0.38) * (1.0 - smoothstep(2.8, 5.5, uHighTau));
        float ciAlpha = clamp((ciFilaments * 0.78 + scrimFloor) * smoothstep(0.04, 0.22, uHighCloud) * horizonFade, 0.0, 0.86);

        // When the 380 km corridor is open at 9.5 km, cirrus ignites warm gold -> crimson -> violet-magenta!
        // When blocked by a distant storm wall (highAccess ~ 0), it renders flat cool grey.
        float ciForward = 0.42 + 0.72 * pow(max(sunCos, 0.0), 3.0);
        vec3 ciLit = highSun * (1.15 + 0.55 * uCanvasGlow) * ciForward;
        vec3 ciShadow = skyAmbientTop * mix(0.75, 0.52, clamp(uHighTau * 0.25, 0.0, 1.0));
        vec3 ciCol = ciShadow + ciLit * (0.48 + 0.52 * (1.0 - ciFilaments * 0.45));
        skyCol = mix(skyCol, ciCol, ciAlpha);
        skyCloudOcc = max(skyCloudOcc, ciAlpha * 0.55);
      }

      // --- DECK 2: Mid Altocumulus / Altostratus (~4.5 km ASL) ---
      if (uMidCloud > 0.04) {
        float midAccess = 0.0;
        vec3 midSun = incidentSunAtAlt(4.5, midAccess);
        vec2 mUv = cloudShellUv(dir, 4.5) + uWindDirENU * (drift * 0.65);
        float m1 = skyFbm(mUv * 0.48 + vec2(-1.4, 2.3));
        float m2 = skyFbm(mUv * 1.35 + vec2(drift * 0.2, -0.3));
        float mDensity = m1 * 0.68 + m2 * 0.32;
        float mThresh = mix(0.72, 0.22, uMidCloud);
        float mAlpha = smoothstep(mThresh, mThresh + 0.22, mDensity) * smoothstep(0.04, 0.20, uMidCloud) * horizonFade;

        // Sunlit undersides ignite fiery crimson-orange at sunset when far corridor is open; cool slate when blocked
        float mThick = smoothstep(mThresh, min(0.98, mThresh + 0.42), mDensity);
        float mEdge = (1.0 - mThick * 0.65) * (0.48 + 0.85 * pow(max(sunCos, 0.0), 3.5));
        vec3 mShadow = mix(vec3(0.14, 0.19, 0.30), vec3(0.36, 0.43, 0.54), smoothstep(-3.0, 12.0, el)) * dayAmbient;
        vec3 mCol = mix(mShadow * (0.72 + 0.28 * (1.0 - mThick)), mShadow * 0.58 + midSun * (1.18 + 0.45 * uCanvasGlow) * mEdge, clamp(0.25 + 0.75 * midAccess, 0.0, 1.0));
        skyCol = mix(skyCol, mCol, clamp(mAlpha * 0.92, 0.0, 0.94));
        skyCloudOcc = max(skyCloudOcc, mAlpha * 0.85);
      }

      // --- EMERGENT RADIAL MIE CREPUSCULAR SCATTERING (Behind & Around Broken Low/Mid Clouds) ---
      // Strictly physics-driven: emerges whenever broken clouds + sunlit corridor + aerosols coexist!
      float lowMidCov = max(uLowCloud, uMidCloud * 0.72);
      float crepWeight = smoothstep(0.12, 0.36, lowMidCov)
                       * (1.0 - smoothstep(0.84, 0.98, uLowCloud * (1.0 - uBeamSpread * 0.45)))
                       * smoothstep(0.12, 0.48, uBeamTrans)
                       * smoothstep(-3.2, 2.5, el);
      float crepShaftLight = 0.0;
      if (crepWeight > 0.01 && sunCos > 0.12) {
        // Interleaved gradient noise dither removes banding across 14 radial steps
        float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
        float shaftAcc = 0.0;
        float wAcc = 0.0;
        for (int s = 0; s < 14; s++) {
          float tStep = (float(s) + dither) / 14.0;
          // Sample along spherical arc from sky pixel toward sun
          vec3 sampleDir = normalize(mix(dir, sunDir, tStep * 0.82));
          float occ = sampleCumulusOccluder(sampleDir, drift);
          float decay = exp(-tStep * 1.45);
          shaftAcc += (1.0 - occ) * decay;
          wAcc += decay;
        }
        float shaftRatio = shaftAcc / max(wAcc, 0.001);
        // Contrast the sunlit air shafts against the shadowed cloud-turret wedges
        float shaftContrast = smoothstep(0.18, 0.88, shaftRatio);
        float mieScat = hgPhase(sunCos, 0.72) * 1.85 + pow(max(sunCos, 0.0), 3.0) * 0.45;
        float hazeGain = 0.32 + 0.88 * uAodHaze;
        crepShaftLight = clamp(shaftContrast * mieScat * crepWeight * hazeGain * horizonFade, 0.0, 1.35);

        float rayAccess = 0.0;
        vec3 raySunCol = incidentSunAtAlt(2.2, rayAccess);
        vec3 shaftRgb = mix(vec3(0.85, 0.93, 1.0), raySunCol * 1.35, 0.65);
        // Background sky shafts glow cleanly behind foreground clouds
        skyCol += shaftRgb * crepShaftLight * (0.48 + 0.32 * (1.0 - skyCloudOcc));
      }

      // --- DECK 1: Low Stratus / Billowing Cumulus (~1.5 km ASL) ---
      if (uLowCloud > 0.04) {
        float lowAccess = 0.0;
        vec3 lowSun = incidentSunAtAlt(1.5, lowAccess);
        vec2 lUv = cloudShellUv(dir, 1.8) + uWindDirENU * (drift * 0.45);
        float l1 = skyFbm(lUv * 0.42 + vec2(1.7, -0.9));
        float l2 = skyFbm(lUv * 1.18 - vec2(drift * 0.25, -drift * 0.15));
        float billow = mix(l1 * 0.72 + l2 * 0.28, l1 * 0.55 + (1.0 - abs(l2 * 2.0 - 1.0)) * 0.45, uBeamSpread);
        float lThresh = mix(0.76, 0.18, uLowCloud);
        float lSoft = mix(0.12, 0.26, 1.0 - uBeamSpread * 0.55);
        float lAlpha = smoothstep(lThresh, lThresh + lSoft, billow) * smoothstep(0.04, 0.18, uLowCloud) * horizonFade;

        // Optical thickness inside the cloud turret: thin edges catch blazing silver-gold forward scatter,
        // thick undersides show cool cerulean-slate Rayleigh sky shadow!
        float lThick = smoothstep(lThresh, min(0.99, lThresh + 0.46), billow);
        // Smooth transition from billowing cumulus (broken) to uniform cool 6800K softbox blanket (sealed overcast)
        float isUniformOvercast = smoothstep(0.76, 0.95, uLowCloud) * (1.0 - uBeamSpread * 0.65);

        // Beer-Lambert + powder silver-lining effect on cloud rims facing the sun
        float rimPowder = (1.0 - exp(-2.2 * (1.0 - lThick * 0.72))) * exp(-1.15 * lThick);
        float silverRim = rimPowder * (0.35 + 1.95 * pow(max(sunCos, 0.0), 4.5) + 0.9 * hgPhase(sunCos, 0.76));

        vec3 bellyBlue = mix(vec3(0.11, 0.18, 0.30), vec3(0.32, 0.46, 0.64), smoothstep(-3.0, 14.0, el)) * dayAmbient;
        vec3 overcastCol = mix(vec3(0.44, 0.51, 0.60), vec3(0.70, 0.76, 0.84), smoothstep(0.22, 0.82, billow)) * dayAmbient;
        vec3 cumulusCol = mix(bellyBlue * (0.68 + 0.32 * (1.0 - lThick)), bellyBlue * 0.78 + lowSun * (0.95 + 1.45 * silverRim), clamp(0.18 + 0.82 * lowAccess, 0.0, 1.0));
        vec3 lowCol = mix(cumulusCol, overcastCol, isUniformOvercast);

        // Blend subtle foreground haze crepuscular in-scattering across lower sunlit cloud faces
        lowCol += lowSun * crepShaftLight * 0.14 * (1.0 - isUniformOvercast);

        skyCol = mix(skyCol, lowCol, clamp(lAlpha * 0.97, 0.0, 0.98));
        skyCloudOcc = max(skyCloudOcc, lAlpha);
      }
    }

    // 5. Local Coastal / Valley Fog & Atmospheric Diffusion Band rising from horizon
    float mistStrength = clamp(uFogImmersion * 0.85 + uAodHaze * 0.35, 0.0, 1.0);
    if (mistStrength > 0.04) {
      float mistBand = pow(1.0 - clamp(y, 0.0, 1.0), 1.55);
      vec3 mistDay = mix(vec3(0.72, 0.80, 0.88), vec3(0.86, 0.90, 0.94), mistBand);
      vec3 mistGold = mix(vec3(0.76, 0.60, 0.52), vec3(0.90, 0.74, 0.58), mistBand);
      vec3 mistCol = mix(mistDay, mistGold, tGolden * uBeamTrans * 0.75) * (0.14 + 0.86 * smoothstep(-7.5, 4.0, el));
      skyCol = mix(skyCol, mistCol, clamp(mistStrength * (0.15 + 0.72 * mistBand), 0.0, 0.90));
    }

    // 6. Seamless below-horizon atmospheric dissolve synced with scene.fog color
    if (y < 0.0) {
      vec3 belowCol = mix(skyCol * 0.78, uHorizonTint, 0.65);
      skyCol = mix(skyCol, belowCol, clamp(-y * 4.5, 0.0, 1.0));
    }

    // 7. Procedural Starfield in clear twilight / Blue Hour / night (occluded naturally by real cloud decks!)
    float starVis = smoothstep(-1.5, -6.0, el) * smoothstep(0.04, 0.30, y) * (1.0 - clamp(skyCloudOcc, 0.0, 0.95));
    if (starVis > 0.01) {
      vec3 starCell = floor(dir * 420.0);
      float h = starHash(starCell);
      if (h > 0.9960) {
        float brightness = (h - 0.9960) / 0.0040;
        skyCol += vec3(0.84, 0.91, 1.0) * brightness * starVis * 0.95;
      }
    }

    // Gentle highlight compression so the sky dome never clips into blinding whiteout near horizon
    float skyPeak = max(skyCol.r, max(skyCol.g, skyCol.b));
    skyCol = skyCol / (1.0 + 0.32 * max(0.0, skyPeak - 0.55));
    gl_FragColor = vec4(skyCol, 1.0);
  }
`;

const skyDomeMat = new THREE.ShaderMaterial({
  vertexShader: SKY_DOME_VERTEX,
  fragmentShader: SKY_DOME_FRAGMENT,
  uniforms: {
    uSunDirWorld: { value: new THREE.Vector3(-0.9, 0.05, 0.2).normalize() },
    uSunElDeg: { value: 0.5 },
    uSunAzDeg: { value: 258.0 },
    uMoonDirWorld: { value: new THREE.Vector3(-0.6, 0.35, 0.4).normalize() },
    uMoonElDeg: { value: -10.0 },
    uMoonIllum: { value: 0.25 },
    uCloudTime: { value: 0.0 },
    uWindDirENU: { value: new THREE.Vector2(0.88, -0.46) },
    uBeamTrans: { value: 0.65 },
    uBeamSpread: { value: 0.35 },
    uLowCloud: { value: 0.18 },
    uMidCloud: { value: 0.22 },
    uHighCloud: { value: 0.42 },
    uHighTau: { value: 0.85 },
    uFogImmersion: { value: 0.12 },
    uAodHaze: { value: 0.22 },
    uCanvasGlow: { value: 0.55 },
    uVolumetricActive: { value: 1.0 },
    uHorizonTint: { value: new THREE.Color(0x52647a) },
    ...volumetricEngine.corridorUniforms,
  },
  side: THREE.BackSide,
  depthWrite: false,
});
const skyDomeMesh = new THREE.Mesh(new THREE.SphereGeometry(180000, 48, 32), skyDomeMat);
atmosphereGroup.add(skyDomeMesh);

// 1x1 fallback white texture before USGS orthoimagery or DEM loads
const dummyWhiteTex = new THREE.DataTexture(
  new Uint8Array([255, 255, 255, 255]),
  1,
  1,
  THREE.RGBAFormat
);
dummyWhiteTex.needsUpdate = true;

// 8x8 Positional Sounding Texture kept for optional analytical vector overlays & terrain gap alignment
const spatialCloudData = new Uint8Array(8 * 8 * 4);
for (let i = 0; i < 64; i++) {
  spatialCloudData[i * 4 + 0] = 64;
  spatialCloudData[i * 4 + 1] = 39;
  spatialCloudData[i * 4 + 2] = 72;
  spatialCloudData[i * 4 + 3] = 0;
}
const spatialCloudTex = new THREE.DataTexture(
  spatialCloudData,
  8,
  8,
  THREE.RGBAFormat,
  THREE.UnsignedByteType
);
spatialCloudTex.magFilter = THREE.LinearFilter;
spatialCloudTex.minFilter = THREE.LinearFilter;
spatialCloudTex.wrapS = THREE.ClampToEdgeWrapping;
spatialCloudTex.wrapT = THREE.ClampToEdgeWrapping;
spatialCloudTex.needsUpdate = true;

function computeDynamicCloudSlant(sunDirY, horizLen = 1.0) {
  return Math.min(8.2, Math.max(0.35, horizLen / Math.max(0.11, sunDirY)));
}

const createDefaultCloudGapsUniform = () =>
  Array.from({ length: 6 }, () => new THREE.Vector4(0, 0, 600, 0));
let activeWindDirENU = new THREE.Vector2(0.88, -0.46);
let activeFogTopLocalY = 360.0;

// Custom Volumetric Crepuscular God-Ray Cone Shader (Fresnel edge softness + vertical extinction + wind dust shimmer)
const GODRAY_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormalWorld = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const GODRAY_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  varying vec2 vUv;
  varying vec3 vNormalWorld;
  varying vec3 vWorldPos;
  uniform vec3 uBeamColor;
  uniform float uBaseOpacity;
  uniform float uCloudTime;
  uniform vec2 uWindDirENU;

  void main() {
    vec3 N = normalize(vNormalWorld);
    vec3 V = normalize(cameraPosition - vWorldPos);
    // Smooth cylindrical Fresnel falloff so the sunbeam has zero hard polygon edges
    float fresnel = pow(clamp(abs(dot(N, V)), 0.0, 1.0), 1.10);
    // Vertical atmospheric profile: intense near the 3D cloud hole (vUv.y -> 1), soft taper into spotlight
    float vertProfile = smoothstep(0.0, 0.10, vUv.y) * mix(0.58, 1.0, vUv.y);
    // Subtle wind-advected Tyndall aerosol / marine mist striations drifting across the light shaft
    float drift = uCloudTime * 0.55;
    float striation = 0.84 + 0.16 * sin(vUv.x * 25.1327 + drift + vWorldPos.y * 0.012)
                           * cos(vWorldPos.x * 0.0045 - uWindDirENU.x * drift);
    float alpha = clamp(uBaseOpacity * fresnel * vertProfile * striation, 0.0, 0.85);
    if (alpha <= 0.003) discard;
    gl_FragColor = vec4(uBeamColor * (1.18 + 0.34 * fresnel), alpha);
  }
`;

let activeGodRayMaterials = [];

let terrainShaderMaterial = null;
let terrainMeshRef = null;
let vpMarkerMeshes = [];
const textureLoader = new THREE.TextureLoader();

const spriteTextureCache = new Map();

function disposeObjectTree(group) {
  if (!group) return;
  while (group.children.length > 0) {
    const obj = group.children.pop();
    if (obj.children && obj.children.length > 0) {
      disposeObjectTree(obj);
    }
    if (obj.geometry) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m) => m?.dispose?.());
      } else {
        obj.material.dispose?.();
      }
    }
  }
}

// Custom GLSL Topographic Shader:
// - GPU Vertex-Shader Elevation Displacement directly from `uHeightTex` (zero CPU vertex loops)
// - 9-tap Sobel Micro-Relief Normals & Laplacian Cavity Shading
// - O(1) Fetch from GPU-Baked Topographic Soft-Penumbra Shadow & 96-Step Viewshed LUT (`uTerrainBakeTex`)
// - GPU 256x256 Volumetric Cloud Ground-Shadow Projection (`uCloudShadowTex`) & 15m Topographic Fog Damming
// - 3 Surface Modes: Granite Relief (0), USGS Satellite Ortho (1), Topo Contours (2)
const TERRAIN_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uHeightTex;
  uniform float uGridSize;
  uniform float uMinZ;

  varying vec2 vUv;
  varying vec3 vWorldPos;

  void main() {
    vUv = uv;
    float n = max(uGridSize, 240.0);
    vec2 tcUv = clamp(uv, 0.0, 1.0) * ((n - 1.0) / n) + vec2(0.5 / n);
    float zM = texture2D(uHeightTex, tcUv).r;
    vec3 displaced = vec3(position.x, zM - uMinZ, position.z);
    vec4 wp = modelMatrix * vec4(displaced, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const TERRAIN_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uHeightTex;
  uniform sampler2D uTerrainBakeTex;
  uniform sampler2D uOrthoTex;
  uniform sampler2D uSpatialCloudTex;
  uniform sampler2D uCloudShadowTex;
  uniform float uCloudDomainM;
  uniform float uUseFluidShadows;
  uniform float uHasOrtho;
  uniform float uGridSize;
  uniform float uSpanM;
  uniform float uSpatialSpanM;
  uniform float uMinZ;
  uniform float uMaxZ;
  uniform vec3 uSunDirENU;       // [East, North, Up] unit vector toward sun
  uniform vec2 uWindDirENU;      // [East, North] unit vector wind is blowing toward
  uniform vec2 uTargetEN;        // [East_m, North_m] of target landmark summit
  uniform float uTargetUpperZ;   // Elevation (m) of target landmark upper face
  uniform float uHighlightZone;  // 1.0 = highlight golden-hour landing zone
  uniform float uShowViewshed;   // 1.0 = compute & overlay 360° GPU Viewshed to Target
  uniform float uSurfaceStyle;   // 0.0 = Granite, 1.0 = USGS Satellite, 2.0 = Topo Contours
  uniform float uFogBaseM;       // Elevation (m ASL) of marine layer / valley fog base
  uniform float uFogTopM;        // Elevation (m ASL) of marine layer / valley fog top
  uniform float uFogStrength;    // 0.0..1.0 inversion fog density from live weather forecast
  uniform vec4 uCloudGaps[6];    // [east_m, north_m, gapElevM, radius_m] 3D crepuscular cloud holes
  uniform float uNumCloudGaps;
  uniform float uMeanCloudTau;
  uniform float uCloudTime;
  // 7-Archetype Hybrid 60 FPS Light & Aerial Perspective Uniforms
  uniform vec3 uArchKeyTint;
  uniform vec3 uArchShadowTint;
  uniform float uArchDirectWeight;
  uniform float uArchAmbientWeight;
  uniform float uArchShadowSharpness;
  uniform float uArchMicroContrast;
  uniform float uArchSpotlightDrama;
  uniform float uArchWarmth;
  uniform vec3 uSceneFogColor;
  uniform float uSceneFogDensity;
  uniform float uAerialLayerStrength;
  ${CORRIDOR_LUT_GLSL1}

  varying vec2 vUv;
  varying vec3 vWorldPos;

  // Procedural rock micro-grain & multi-octave FBM for sub-meter cliff joint/ledge detail
  float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
  }

  float rockNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
      mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }

  float rockFbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
    for (int i = 0; i < 3; i++) {
      v += a * rockNoise(p);
      p = rot * p * 2.15;
      a *= 0.5;
    }
    return v;
  }

  // Exact vertex-aligned hardware bilinear DEM sampler (maps [0..1] PlaneGeometry UV -> texel centers
  // [(0.5/n) .. (1 - 0.5/n)] in 1 hardware-filtered fetch instead of 4 manual taps!)
  float sampleDemSmooth(vec2 uv) {
    float n = max(uGridSize, 240.0);
    vec2 tcUv = clamp(uv, 0.0, 1.0) * ((n - 1.0) / n) + vec2(0.5 / n);
    return texture2D(uHeightTex, tcUv).r;
  }

  void main() {
    float z = vWorldPos.y + uMinZ;
    float relZ = clamp((z - uMinZ) / max(uMaxZ - uMinZ, 1.0), 0.0, 1.0);

    // 9-tap Sobel filter for razor-sharp granite cliff normals + Laplacian curvature (cavity AO)
    float du = 1.0 / max(uGridSize - 1.0, 239.0);
    float stepWorld = uSpanM * du;

    float zNW = sampleDemSmooth(vUv + vec2(-du,  du));
    float zN  = sampleDemSmooth(vUv + vec2(0.0,  du));
    float zNE = sampleDemSmooth(vUv + vec2( du,  du));
    float zW  = sampleDemSmooth(vUv + vec2(-du, 0.0));
    float zE  = sampleDemSmooth(vUv + vec2( du, 0.0));
    float zSW = sampleDemSmooth(vUv + vec2(-du, -du));
    float zS  = sampleDemSmooth(vUv + vec2(0.0, -du));
    float zSE = sampleDemSmooth(vUv + vec2( du, -du));

    float dzdx = ((zNE + 2.0 * zE + zSE) - (zNW + 2.0 * zW + zSW)) / (8.0 * stepWorld);
    float dzdy = ((zNW + 2.0 * zN + zNE) - (zSW + 2.0 * zS + zSE)) / (8.0 * stepWorld);

    vec3 normalENU = normalize(vec3(-dzdx, -dzdy, 1.0));
    float slope = 1.0 - normalENU.z;

    // Sub-meter procedural cliff-fracture & exfoliation micro-normal perturbation on steep slopes
    float cliffMask = smoothstep(0.12, 0.48, slope);
    vec2 microCoord = vec2(vWorldPos.x * 0.055 + z * 0.035, vWorldPos.z * 0.055 - z * 0.035);
    float f0 = rockFbm(microCoord);
    float fx = rockFbm(microCoord + vec2(0.35, 0.0));
    float fy = rockFbm(microCoord + vec2(0.0, 0.35));
    vec2 microGrad = vec2(fx - f0, fy - f0) * cliffMask * 0.42;
    normalENU = normalize(vec3(normalENU.x - microGrad.x, normalENU.y - microGrad.y, normalENU.z));

    // Curvature / Cavity AO: positive on exposed ridge crests, negative in couloirs/chutes
    float laplacian = (zN + zS + zE + zW - 4.0 * z) / max(stepWorld, 1.0);
    float cavityAO = clamp(1.0 + laplacian * 0.48, 0.54, 1.32);

    // Multi-scale procedural granite/bluff striation on steep cliff walls
    float rockGrain = ((f0 - 0.5) * 0.08 + (hash21(vWorldPos.xz * 0.22) - 0.5) * 0.04) * cliffMask;

    float ndotl = max(dot(normalENU, uSunDirENU), 0.0);

    // 1. O(1) Lookup from GPU-Baked Topographic Soft-Penumbra Shadow & Grazing Clearance LUT (uTerrainBakeTex)
    //    Re-baked ONLY when solar angle, target coordinate, or DEM changes (replaces 165 ray steps per Retina pixel!)
    vec4 bakedTopo = texture2D(uTerrainBakeTex, vUv);
    float topoLit = (uSunDirENU.z <= -0.01 || ndotl <= 0.002) ? 0.0 : bakedTopo.r;
    float minClearance = bakedTopo.g;
    float closestOccluderDist = bakedTopo.b;
    float bakedViewshedLos = bakedTopo.a;

    // 2. Base Surface Material according to selected uSurfaceStyle
    vec3 valleyForest = vec3(0.10, 0.17, 0.15);
    vec3 subAlpine    = vec3(0.22, 0.27, 0.25);
    vec3 midGranite   = vec3(0.42, 0.45, 0.50);
    vec3 highGranite  = vec3(0.68, 0.71, 0.76);

    vec3 rockBase = mix(valleyForest, subAlpine, smoothstep(0.06, 0.30, relZ));
    rockBase = mix(rockBase, midGranite, smoothstep(0.26, 0.55, relZ + slope * 0.45));
    rockBase = mix(rockBase, highGranite, smoothstep(0.52, 0.88, relZ + slope * 0.55));
    rockBase = (rockBase + rockGrain) * cavityAO;

    if (uSurfaceStyle > 0.5 && uSurfaceStyle < 1.5 && uHasOrtho > 0.5) {
      // 2.4K USGS National Map Orthoimagery blended with LiDAR micro-relief cavity AO
      vec3 orthoRgb = texture2D(uOrthoTex, vec2(vUv.x, vUv.y)).rgb;
      rockBase = mix(rockBase, (orthoRgb + rockGrain * 0.45) * cavityAO * 1.14, 0.85);
    }

    // Coastal & Pacific Ocean Water Surface Shader (for sea-level terrain where uMinZ < 5.0 and z <= 2.2m)
    float isOcean = (uMinZ < 5.0) ? (1.0 - smoothstep(0.3, 2.2, z)) : 0.0;
    float isSurfZone = (uMinZ < 5.0) ? (smoothstep(0.1, 0.7, z) * (1.0 - smoothstep(0.7, 2.8, z))) : 0.0;

    // Slope-compensated anti-aliased topographic contour lines
    float slopeComp = clamp(1.0 + slope * 3.2, 1.0, 2.8);
    float contour50  = (1.0 - smoothstep(0.0, 0.024 * slopeComp, abs(fract(z / 50.0) - 0.5))) * (1.0 - isOcean);
    float contour200 = (1.0 - smoothstep(0.0, 0.018 * slopeComp, abs(fract(z / 200.0) - 0.5))) * (1.0 - isOcean);
    float contour20  = (1.0 - smoothstep(0.0, 0.032 * slopeComp, abs(fract(z / 20.0) - 0.5))) * (1.0 - isOcean);

    // Distance from Target Landmark summit in [East, North] meters
    vec2 posEN = vec2(vWorldPos.x, -vWorldPos.z);
    float distToTarget = length(posEN - uTargetEN);
    float targetMask = 1.0 - smoothstep(220.0, 920.0, distToTarget);

    // 3D Volumetric Cloud Shadow Projection & Coaxial Crepuscular Cloud-Gap Spotlights
    vec2 spUv = clamp(posEN / max(uSpatialSpanM, 1000.0) + 0.5, 0.02, 0.98);
    vec4 scHere = texture2D(uSpatialCloudTex, spUv);
    vec2 horizSun = normalize(uSunDirENU.xy + vec2(1e-5));
    float CLOUD_SLANT = clamp(length(uSunDirENU.xy) / max(0.11, uSunDirENU.z), 0.35, 8.2);

    float gapSpotlight = 0.0;
    float gapCoreBeam = 0.0;
    if (uNumCloudGaps > 0.5) {
      vec2 windDriftEN = uWindDirENU * (uCloudTime * 18.0);
      float cumLayerZ = uMinZ + (uMinZ < 200.0 ? 640.0 : 580.0);
      vec2 cumHitEN = posEN + horizSun * (max(60.0, cumLayerZ - z) * CLOUD_SLANT) - windDriftEN * 1.25;
      float cumMacro = rockFbm(cumHitEN * 0.00085 + vec2(2.3, -1.4));
      float cumTurret = 1.0 - abs(rockFbm(cumHitEN * 0.0042 + vec2(cumMacro * 2.5)) * 2.0 - 1.0);
      float cumWisp1m = rockFbm(cumHitEN * 0.055 - vec2(cumTurret * 2.2));

      for (int g = 0; g < 6; g++) {
        if (float(g) >= uNumCloudGaps) break;
        vec4 gap = uCloudGaps[g];
        if (gap.w > 10.0) {
          float gapZ = max(z + 60.0, gap.z);
          vec2 rayAtGapEN = posEN + horizSun * ((gapZ - z) * CLOUD_SLANT);
          vec2 deltaG = rayAtGapEN - gap.xy;
          float alongW = dot(deltaG, uWindDirENU);
          float crossW = dot(deltaG, vec2(-uWindDirENU.y, uWindDirENU.x));
          float anisoDist = length(vec2(alongW * 0.80, crossW * 1.15));
          float raggedWarp = (cumTurret - 0.48) * gap.w * 0.45 + (cumWisp1m - 0.5) * 52.0;
          float dGap = anisoDist + raggedWarp;
          float spot = 1.0 - smoothstep(gap.w * 0.24, gap.w * 0.98, dGap);
          float core = 1.0 - smoothstep(0.0, gap.w * 0.50, dGap);
          gapSpotlight = max(gapSpotlight, spot);
          gapCoreBeam = max(gapCoreBeam, core);
        }
      }
    }

    float cloudTransmittance = 1.0;
    if (uUseFluidShadows > 0.5) {
      // Direct O(1) lookup from the 256x256 GPU 3D Navier-Stokes cloud shadow map (uCloudShadowTex)
      vec2 fluidShadowUv = fract(posEN / max(uCloudDomainM, 1000.0) + 0.5);
      float fluidShadowTrans = texture2D(uCloudShadowTex, fluidShadowUv).r;
      cloudTransmittance = mix(fluidShadowTrans, 0.98, gapSpotlight);
    } else {
      float localFogTopEst = scHere.g > 0.01 ? mix(uFogTopM, scHere.g * 2500.0, 0.78) : uFogTopM;
      float stratusMidZ = max(z + 25.0, (uFogBaseM + localFogTopEst) * 0.5);
      vec2 windDriftEN = uWindDirENU * (uCloudTime * 18.0);
      vec2 stratusHitEN = posEN + horizSun * ((stratusMidZ - z) * CLOUD_SLANT) - windDriftEN;
      vec2 spStratusUv = clamp(stratusHitEN / max(uSpatialSpanM, 1000.0) + 0.5, 0.02, 0.98);
      vec4 scStratus = texture2D(uSpatialCloudTex, spStratusUv);
      float stratusRayCov = scStratus.r * step(z, localFogTopEst + 80.0);
      float stratusMacro = rockFbm(stratusHitEN * 0.00075 + vec2(1.4, -0.9));
      float tauStratus = max(0.0, stratusRayCov - 0.14) * (0.42 + 0.58 * stratusMacro) * 1.48;
      float totalCloudTau = max(tauStratus, scHere.a * 4.5) * (1.0 - gapSpotlight * 0.94);
      cloudTransmittance = mix(exp(-clamp(totalCloudTau * 0.72, 0.0, 4.0)), 0.98, gapSpotlight);
    }

    vec3 corrChromaTint = vec3(1.0);
    if (uUseCorridorAtmo > 0.5) {
      float sunAzDeg = mod(degrees(atan(uSunDirENU.x, uSunDirENU.y)) + 360.0, 360.0);
      float sunElNow = degrees(asin(clamp(uSunDirENU.z, -1.0, 1.0)));
      float nearLut = 1.0 - smoothstep(8.0, 22.0, abs(sunElNow - uCorridorLutSunElDeg));
      vec4 corr = sampleCorridorLut(sunAzDeg, z);
      vec3 corrMod = computeCorridorAtmoModulation(corr.rgb, z);
      float corrBeamStrength = clamp(dot(corrMod, vec3(0.55, 0.33, 0.12)), 0.0, 1.25);
      cloudTransmittance *= mix(1.0, clamp(corrBeamStrength, 0.08, 1.18), nearLut * 0.65);
      corrChromaTint = mix(vec3(1.0), clamp(corrMod / max(0.08, corrBeamStrength), 0.42, 1.42), nearLut * 0.72);
    }

    float isThickOvercast = smoothstep(1.25, 2.6, uMeanCloudTau);
    float ambientFloor = mix(0.38, 0.16, isThickOvercast);
    float effectiveCloudLight = ambientFloor + (1.0 - ambientFloor) * cloudTransmittance;

    // Low-sun Golden Hour factor (modulated by active archetype warmth)
    float sunElDeg = degrees(asin(clamp(uSunDirENU.z, -1.0, 1.0)));
    float baseGolden = smoothstep(-0.5, 1.5, sunElDeg) * (1.0 - smoothstep(9.5, 18.0, sunElDeg));
    float goldenFactor = clamp(mix(baseGolden, max(0.0, uArchWarmth), 0.72), 0.0, 1.0);

    // Micro-contrast boost (e.g. Giant Softbox enhances foliage/rock cavity relief without hard shadows)
    float archCavity = clamp(1.0 + (cavityAO - 1.0) * uArchMicroContrast, 0.42, 1.55);
    vec3 archRockBase = rockBase * (archCavity / max(cavityAO, 0.01));

    // Synthesize dramatic moving/positioned broken-cloud spotlight pools for Clearing Storm ("God Beams")
    float stormSpot = 0.0;
    float stormUmbraMask = 1.0;
    if (uArchSpotlightDrama > 0.02) {
      vec2 driftSpot = uWindDirENU * (uCloudTime * 14.0);
      float sMacro = rockFbm((posEN - driftSpot) * 0.00052 + vec2(3.1, -1.7));
      float sBreak = smoothstep(0.50, 0.72, sMacro);
      float targetSpot = 1.0 - smoothstep(320.0, 1650.0, distToTarget);
      stormSpot = clamp(max(max(gapSpotlight, sBreak), targetSpot * 0.92), 0.0, 1.0) * uArchSpotlightDrama;
      stormUmbraMask = mix(1.0, 0.22 + 0.78 * stormSpot, uArchSpotlightDrama);
    }

    // Shadow edge sharpness:
    // - Shadowless wrap-around (Giant Softbox / Blue Hour): softens topoLit & ndotl into even ambient illumination
    // - Razor-sharp / extreme contrast (Harsh Sun / Clearing Storm / Filtered Gold): crisp hard shadow terminator
    float litEffective = mix(0.55 + 0.45 * topoLit, pow(clamp(topoLit, 0.0, 1.0), mix(0.65, 1.45, clamp(uArchShadowSharpness * 0.75, 0.0, 1.0))), clamp(uArchShadowSharpness, 0.0, 1.0));
    float ndotlShaped = mix(0.62 + 0.38 * ndotl, ndotl, clamp(uArchShadowSharpness, 0.0, 1.0));

    // Ambient / Shadowed Umbra with realistic hemisphere sky-fill (prevents crushed pitch-black backlit cliffs)
    vec3 hemiFill = mix(uArchShadowTint, vec3(0.46, 0.54, 0.70), 0.35);
    vec3 shadowColor = archRockBase * hemiFill * (0.76 + 0.54 * uArchAmbientWeight) * (0.68 + 0.32 * relZ);
    vec3 warmSunColor = uArchKeyTint * corrChromaTint;
    float cloudMod = mix(1.0, effectiveCloudLight, clamp(uArchShadowSharpness * 0.65, 0.0, 0.85));
    vec3 sunlitColor = archRockBase * (uArchAmbientWeight * 0.52 + uArchDirectWeight * (0.28 + 0.92 * ndotlShaped) * stormUmbraMask) * warmSunColor * cloudMod;

    // Dramatic molten-gold crepuscular spotlight patch where a storm break / god beam strikes the bluffs/ridges
    vec3 crepuscularGold = mix(vec3(1.0, 0.88, 0.46), vec3(1.0, 0.62, 0.18), goldenFactor);
    float combinedSpot = clamp(max(gapSpotlight * 0.78 + gapCoreBeam * 0.35, stormSpot * 0.88), 0.0, 0.96);
    sunlitColor = mix(
      sunlitColor,
      sunlitColor * 1.42 + crepuscularGold * 0.44 * (0.35 + 0.65 * ndotl),
      combinedSpot
    );

    // Illuminate shadow-producing grazing rays & crisp terminator when direct beam contrast is active
    float isGrazingShadowRay = step(40.0, closestOccluderDist) * step(0.01, topoLit);
    float grazingScale = smoothstep(0.22, 0.95, uArchShadowSharpness);
    float grazingRayAreaBand = isGrazingShadowRay * (1.0 - smoothstep(0.0, 58.0, minClearance)) * cloudTransmittance * grazingScale;
    float terminatorKnifeEdge = isGrazingShadowRay * (1.0 - smoothstep(0.0, 4.5, minClearance)) * (0.25 + 0.75 * cloudTransmittance) * grazingScale;
    vec3 grazingAreaCol = mix(vec3(1.0, 0.90, 0.54), vec3(1.0, 0.62, 0.16), goldenFactor);
    sunlitColor = mix(
      sunlitColor,
      sunlitColor * 1.24 + grazingAreaCol * 0.30,
      clamp(grazingRayAreaBand * 0.62 + terminatorKnifeEdge * 0.78, 0.0, 0.90)
    );

    // Highlight Golden-Hour Alpenglow vs. Deep Shadow Terminator directly on the target rock massif
    if (uHighlightZone > 0.5 && isOcean < 0.5 && uArchDirectWeight > 0.35 && targetMask > 0.01) {
      float rockMask = targetMask * smoothstep(0.28, 0.72, relZ);
      if (topoLit > 0.02) {
        float cliffLanding = rockMask * (0.35 + 0.65 * ndotl) * (0.28 + 0.72 * cloudTransmittance);
        vec3 alpenglowCoral = vec3(1.00, 0.40, 0.16);
        vec3 alpenglowGold  = vec3(1.00, 0.78, 0.28);
        vec3 landingGlow = mix(alpenglowGold, alpenglowCoral, goldenFactor);
        sunlitColor = mix(sunlitColor, landingGlow, clamp(cliffLanding * 0.76 * (0.48 + 0.52 * goldenFactor), 0.0, 0.88));

        float rimRing = smoothstep(570.0, 610.0, distToTarget) * (1.0 - smoothstep(610.0, 650.0, distToTarget));
        sunlitColor += vec3(1.0, 0.74, 0.22) * rimRing * 0.42 * (0.4 + 0.6 * goldenFactor);
      }
      // Deepen cool indigo-slate contrast on the shadowed half of the target rock so lit vs. shadow split reads clearly
      shadowColor = mix(shadowColor, shadowColor * vec3(0.56, 0.62, 0.86), rockMask * (0.50 + 0.36 * goldenFactor));
    }

    vec3 finalColor = mix(shadowColor, sunlitColor, litEffective);

    // Subtle glowing golden terminator edge right along the target monolith's light-to-shadow divide
    if (uHighlightZone > 0.5 && isOcean < 0.5 && uArchDirectWeight > 0.35 && targetMask > 0.02) {
      float termBand = targetMask * smoothstep(0.32, 0.76, relZ) * (1.0 - abs(litEffective * 2.0 - 1.0));
      float termLine = pow(clamp(termBand, 0.0, 1.0), 2.2) * smoothstep(-1.0, 12.0, sunElDeg);
      finalColor += mix(vec3(1.0, 0.78, 0.32), vec3(1.0, 0.44, 0.18), goldenFactor) * termLine * 0.28;
    }

    // Subtle twilight cobalt rim-glow on high ridges during Blue Hour
    if (uArchWarmth < -0.1) {
      float twilightAmt = clamp(-uArchWarmth * 2.4, 0.0, 1.0);
      float ridgeRim = smoothstep(0.35, 0.92, relZ) * (0.35 + 0.65 * max(dot(normalENU.xy, horizSun), 0.0));
      finalColor += vec3(0.18, 0.20, 0.46) * ridgeRim * twilightAmt * 0.38;
    }

    // Blend Pacific Ocean water surface, live wind-advected swell ripples, coastal surf foam & crepuscular cloud-gap spotlights on water
    if (isOcean > 0.01) {
      float wavePhase = uCloudTime * 0.85;
      float wave1 = sin(vWorldPos.x * 0.042 + vWorldPos.z * 0.026 - wavePhase) * 0.5 + 0.5;
      float wave2 = cos(vWorldPos.x * 0.021 - vWorldPos.z * 0.048 + wavePhase * 0.72) * 0.5 + 0.5;
      float swell = rockNoise(vWorldPos.xz * 0.015 - uWindDirENU * (uCloudTime * 0.12));
      float waveRipple = mix(mix(wave1, wave2, 0.5), swell, 0.42);
      vec3 oceanShadow = mix(vec3(0.02, 0.06, 0.14), uArchShadowTint * 0.42, 0.55);
      vec3 oceanLitBase = mix(vec3(0.05, 0.18, 0.34), vec3(0.11, 0.34, 0.48), clamp((sunElDeg + 6.0) / 20.0, 0.0, 1.0));
      vec3 oceanLit = mix(oceanLitBase, vec3(0.14, 0.40, 0.52), isSurfZone * 0.65 + waveRipple * 0.16) * (0.45 + 0.55 * cloudMod) * mix(vec3(1.0), uArchKeyTint, 0.45);

      // Glowing golden-amber crepuscular sunbeam spotlight patch on the dark ocean where a 3D cloud gap punches through!
      vec3 waterSpotCol = mix(vec3(1.0, 0.78, 0.32), vec3(1.0, 0.54, 0.14), goldenFactor) * (0.55 + 0.45 * waveRipple);
      oceanLit = mix(
        oceanLit,
        oceanLit * 1.55 + waterSpotCol * 0.68,
        clamp(max(gapSpotlight * 0.88 + gapCoreBeam * 0.45, stormSpot * 0.82), 0.0, 0.96)
      );

      // Illuminate shadow-producing grazing ray area & sharp terminator across the ocean surface
      oceanLit = mix(
        oceanLit,
        oceanLit * 1.25 + grazingAreaCol * 0.30,
        clamp(grazingRayAreaBand * 0.62 + terminatorKnifeEdge * 0.82, 0.0, 0.92)
      );
      vec3 oceanCol = mix(oceanShadow, oceanLit, litEffective);

      // Solar specular glitter path across the sunlit Pacific toward uSunDirENU (occluded under thick clouds except in gaps)
      vec2 sunHoriz = normalize(uSunDirENU.xy + vec2(1e-5));
      vec2 pixHoriz = normalize(-posEN + vec2(1e-5));
      float sunAlign = max(dot(sunHoriz, -pixHoriz), 0.0);
      float glint = pow(sunAlign, 14.0) * (0.35 + 0.65 * waveRipple) * smoothstep(-2.0, 3.0, sunElDeg) * (0.05 + 0.95 * topoLit) * cloudTransmittance * smoothstep(0.25, 1.0, uArchDirectWeight);
      vec3 glintCol = mix(vec3(1.0, 0.58, 0.24), vec3(1.0, 0.88, 0.55), clamp(sunElDeg / 10.0, 0.0, 1.0));
      oceanCol += glintCol * glint * 0.92;

      // Whitewater coastal surf line right where waves meet Pedro Point / Devil's Slide bluffs
      oceanCol = mix(oceanCol, vec3(0.84, 0.92, 0.98) * (0.36 + 0.64 * litEffective * cloudMod), isSurfZone * (0.38 + 0.38 * wave1));
      finalColor = mix(finalColor, oceanCol, isOcean);
    }

    // 2b. Positional Volumetric Marine Layer / Valley Inversion Fog Immersion + 15m Windward Topographic Damming
    if (uFogStrength > 0.05 && uFogTopM > uMinZ + 15.0) {
      float localFogTop = scHere.g > 0.01 ? mix(uFogTopM, scHere.g * 2500.0, 0.78) : uFogTopM;
      float localFogStr = mix(uFogStrength, scHere.r, 0.80);

      // March 4 steps upwind (-uWindDirENU) on 15m DEM to detect mountain ridge fog damming (e.g. Montara Mountain)
      float maxUpwindZ = 0.0;
      for (int k = 1; k <= 4; k++) {
        float stepDist = float(k) * 420.0;
        vec2 upUv = vUv - (uWindDirENU * stepDist) / max(uSpanM, 1000.0);
        if (upUv.x >= 0.01 && upUv.x <= 0.99 && upUv.y >= 0.01 && upUv.y <= 0.99) {
          maxUpwindZ = max(maxUpwindZ, texture2D(uHeightTex, upUv).r);
        }
      }
      if (maxUpwindZ > localFogTop + 16.0) {
        float damBlock = clamp((maxUpwindZ - localFogTop) / 140.0, 0.0, 1.0);
        localFogStr *= (1.0 - 0.82 * damBlock);
        localFogTop -= 60.0 * damBlock;
      }

      // Windward orographic fog pile-up against coastal bluffs
      float windwardLift = max(0.0, dot(normalENU.xy, -uWindDirENU));
      localFogTop += windwardLift * 24.0;

      float belowTop = smoothstep(localFogTop + 28.0, localFogTop - 48.0, z);
      float aboveBase = smoothstep(uFogBaseM - 120.0, uFogBaseM + 20.0, z);
      float fogNoise = rockFbm(vWorldPos.xz * 0.0018 + vec2(1.7, -2.3));
      float fogVeil = belowTop * aboveBase * clamp(localFogStr * (0.72 + 0.45 * fogNoise), 0.0, 0.86);
      vec3 fogLitCol = mix(uSceneFogColor * 1.06, vec3(0.98, 0.80, 0.62), goldenFactor * 0.68);
      finalColor = mix(finalColor, fogLitCol, fogVeil * mix(0.22, 0.56, uAerialLayerStrength));

      float topShore = exp(-pow((z - localFogTop) / 22.0, 2.0)) * (1.0 - isOcean);
      finalColor = mix(finalColor, fogLitCol * 1.08, topShore * localFogStr * 0.26);
    }

    // 3. GPU-Baked 360-deg Viewshed Heatmap Overlay (bakedViewshedLos from uTerrainBakeTex — 1 fetch vs 77 steps!)
    if (uShowViewshed > 0.5 && distToTarget > 260.0) {
      if (bakedViewshedLos > 0.5) {
        vec3 viewshedCyan = vec3(0.06, 0.82, 0.62);
        float pulse = 0.36 + 0.18 * smoothstep(0.2, 0.8, relZ);
        finalColor = mix(finalColor, viewshedCyan, pulse);
      } else {
        finalColor *= 0.68;
      }
    }

    // Apply contour overlays ONLY on Relief (0) and Topo (2) — keep USGS Satellite (1) clean & photographic!
    if (uSurfaceStyle > 1.5) {
      // High-contrast Topo Contours mode
      finalColor = mix(finalColor, vec3(0.95, 0.76, 0.32), contour20 * 0.26);
      finalColor = mix(finalColor, vec3(1.0, 0.86, 0.45), contour200 * 0.65);
    } else if (uSurfaceStyle < 0.5) {
      finalColor = mix(finalColor, finalColor * 0.76, contour50 * 0.25);
      finalColor = mix(finalColor, vec3(0.95, 0.82, 0.55), contour200 * 0.18);
    }

    // 4. Physically-Based Directional Rayleigh/Mie Aerial Perspective & Depth-Layer Ridge Mist
    vec3 viewVec = vWorldPos - cameraPosition;
    float camDist = length(viewVec);
    vec3 viewDir = viewVec / max(camDist, 1.0);
    vec3 sunDirW = normalize(vec3(uSunDirENU.x, uSunDirENU.z, -uSunDirENU.y));
    float sunViewAlign = max(0.0, dot(viewDir, sunDirW));
    float mieForward = pow(sunViewAlign, 4.0) * smoothstep(-2.5, 6.0, sunElDeg);
    vec3 rayleighCool = uSceneFogColor * vec3(0.92, 0.98, 1.10);
    vec3 mieWarm = mix(vec3(1.0, 0.62, 0.34), vec3(1.0, 0.86, 0.64), smoothstep(0.0, 12.0, sunElDeg));
    vec3 aerialColor = mix(rayleighCool, mieWarm, clamp(mieForward * (0.42 + 0.48 * goldenFactor) * cloudTransmittance, 0.0, 0.85));

    float distFog = 1.0 - exp(-camDist * uSceneFogDensity);
    float valleyLayerBoost = (1.0 - smoothstep(0.10, 0.88, relZ)) * uAerialLayerStrength * 0.44 * smoothstep(400.0, 4800.0, camDist);
    float totalAerial = clamp(distFog + valleyLayerBoost, 0.0, 0.90);
    finalColor = mix(finalColor, aerialColor, totalAerial);

    gl_FragColor = vec4(finalColor, 1.0);
  }
`;

// ============================================================================
// Coordinate Conversion & Mesh Elevation Sampling Helpers
// ============================================================================
function latLonElevToWorld(lat, lon, elevM) {
  const patch = state.terrainPatch;
  if (!patch) return new THREE.Vector3(0, 0, 0);
  const eastM = (lon - patch.center_lon) * patch.meters_per_deg_lon;
  const northM = (lat - patch.center_lat) * patch.meters_per_deg_lat;
  const yM = elevM - patch.min_elevation_m;
  return new THREE.Vector3(eastM, yM, -northM);
}

function worldToLatLonElev(worldVec) {
  const patch = state.terrainPatch;
  if (!patch) return { lat: 37.74554, lon: -119.53315, elevM: 2000 };
  const eastM = worldVec.x;
  const northM = -worldVec.z;
  const lat = patch.center_lat + northM / patch.meters_per_deg_lat;
  const lon = patch.center_lon + eastM / patch.meters_per_deg_lon;
  const elevM = worldVec.y + patch.min_elevation_m;
  return { lat, lon, elevM };
}

function sampleLocalTerrainY(eastM, northM) {
  const patch = state.terrainPatch;
  if (!patch) return 0;
  const half = patch.span_m * 0.5;
  const u = (eastM + half) / patch.span_m;
  const v = (northM + half) / patch.span_m;
  const n = patch.grid_size;
  const fx = Math.max(0, Math.min(n - 1, u * (n - 1)));
  const fy = Math.max(0, Math.min(n - 1, v * (n - 1)));
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(n - 1, x0 + 1);
  const y1 = Math.min(n - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const z00 = patch.elevations[y0 * n + x0];
  const z10 = patch.elevations[y0 * n + x1];
  const z01 = patch.elevations[y1 * n + x0];
  const z11 = patch.elevations[y1 * n + x1];
  const z0 = z00 + (z10 - z00) * tx;
  const z1 = z01 + (z11 - z01) * tx;
  const z = z0 + (z1 - z0) * ty;
  return z - patch.min_elevation_m;
}

/**
 * Exact barycentric surface height of the rendered 3D `PlaneGeometry` triangle containing `(wx, wz)`.
 * Matches the exact GPU triangle split `(a, b, d)` / `(b, c, d)` of `PlaneGeometry.rotateX(-PI/2)`
 * so draped trails, outlines, and pins hug the rendered rock surface with sub-meter precision (< 1 m).
 */
function sampleRenderedTerrainMeshY(wx, wz) {
  const patch = state.terrainPatch;
  if (!patch) return 0;
  const n = patch.grid_size;
  const segs = state.terrainMeshSegs || Math.min(895, Math.max(1, n - 1));
  const half = patch.span_m * 0.5;
  const u = Math.max(0, Math.min(1, (wx + half) / patch.span_m));
  const vNorth = Math.max(0, Math.min(1, (-wz + half) / patch.span_m));

  const fx = u * segs;
  const fy = (1 - vNorth) * segs;
  const ix = Math.min(segs - 1, Math.floor(fx));
  const iy = Math.min(segs - 1, Math.floor(fy));
  const tx = fx - ix;
  const ty = fy - iy;

  // Fast 1:1 exact texel lookup when terrain PlaneGeometry segments match DEM grid (segs === n - 1)
  const minZ = patch.min_elevation_m;
  const elev = patch.elevations;
  let yA, yB, yC, yD;
  if (segs === n - 1 && elev) {
    const rowTop = n - 1 - iy;
    const rowBot = rowTop - 1;
    yB = elev[rowBot * n + ix] - minZ;
    yD = elev[rowTop * n + (ix + 1)] - minZ;
    if (tx + ty <= 1.0) {
      yA = elev[rowTop * n + ix] - minZ;
      return yA + tx * (yD - yA) + ty * (yB - yA);
    }
    yC = elev[rowBot * n + (ix + 1)] - minZ;
    return yC + (1 - tx) * (yB - yC) + (1 - ty) * (yD - yC);
  }

  const cornerY = (cx, cy) => {
    const eastM = (cx / segs) * patch.span_m - half;
    const northM = (1 - cy / segs) * patch.span_m - half;
    return sampleLocalTerrainY(eastM, northM);
  };
  yB = cornerY(ix, iy + 1);
  yD = cornerY(ix + 1, iy);
  if (tx + ty <= 1.0) {
    yA = cornerY(ix, iy);
    return yA + tx * (yD - yA) + ty * (yB - yA);
  }
  yC = cornerY(ix + 1, iy + 1);
  return yC + (1 - tx) * (yB - yC) + (1 - ty) * (yD - yC);
}

/**
 * Densifies a polyline in world XZ space so every segment hugs every terrain triangle edge
 * and ridge crest (no Catmull-Rom overshoot, no chord bridging across switchbacks).
 */
function densifyPolylineOnTerrain(rawPts, maxStepM = 8.0, maxSubSteps = 48) {
  const dense = [];
  for (let i = 0; i < rawPts.length; i++) {
    const cur = rawPts[i];
    const curIdx = cur.origIdx !== undefined ? cur.origIdx : i;
    if (i > 0) {
      const prev = rawPts[i - 1];
      const prevIdx = prev.origIdx !== undefined ? prev.origIdx : i - 1;
      const segLen = Math.hypot(cur.x - prev.x, cur.z - prev.z);
      if (segLen < 0.4) continue;
      const steps = Math.min(maxSubSteps, Math.max(1, Math.ceil(segLen / maxStepM)));
      for (let s = 1; s < steps; s++) {
        const t = s / steps;
        const ix = prev.x + (cur.x - prev.x) * t;
        const iz = prev.z + (cur.z - prev.z) * t;
        dense.push({
          x: ix,
          y: sampleRenderedTerrainMeshY(ix, iz),
          z: iz,
          origIdx: prevIdx + (curIdx - prevIdx) * t,
        });
      }
    }
    dense.push({ x: cur.x, y: sampleRenderedTerrainMeshY(cur.x, cur.z), z: cur.z, origIdx: curIdx });
  }
  return dense;
}

/**
 * Builds a ground-hugging 3D trail ribbon where BOTH left and right edge vertices sample the
 * exact rendered terrain triangle independently — eliminating cliff overhangs and floating tubes!
 */
function buildDrapedTrailRibbonMesh(pts, halfWidth, yLiftM, colorHex, opacity = 0.94, renderOrder = 4) {
  if (!pts || pts.length < 2) return null;
  const positions = [];
  let prevLx = 0, prevLy = 0, prevLz = 0;
  let prevRx = 0, prevRy = 0, prevRz = 0;
  let hasPrev = false;

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    let tx = 0;
    let tz = 0;
    if (i === 0) {
      tx = pts[1].x - p.x;
      tz = pts[1].z - p.z;
    } else if (i === pts.length - 1) {
      tx = p.x - pts[i - 1].x;
      tz = p.z - pts[i - 1].z;
    } else {
      tx = pts[i + 1].x - pts[i - 1].x;
      tz = pts[i + 1].z - pts[i - 1].z;
      if (Math.hypot(tx, tz) < 0.25) {
        tx = pts[i + 1].x - p.x;
        tz = pts[i + 1].z - p.z;
      }
    }
    const len = Math.hypot(tx, tz);
    if (len < 1e-3) continue;
    const nx = (-tz / len) * halfWidth;
    const nz = (tx / len) * halfWidth;
    const lx = p.x - nx;
    const lz = p.z - nz;
    const rx = p.x + nx;
    const rz = p.z + nz;
    const ly = sampleRenderedTerrainMeshY(lx, lz) + yLiftM;
    const ry = sampleRenderedTerrainMeshY(rx, rz) + yLiftM;

    if (hasPrev) {
      positions.push(
        prevLx, prevLy, prevLz,
        prevRx, prevRy, prevRz,
        rx, ry, rz,
        prevLx, prevLy, prevLz,
        rx, ry, rz,
        lx, ly, lz
      );
    }
    prevLx = lx;
    prevLy = ly;
    prevLz = lz;
    prevRx = rx;
    prevRy = ry;
    prevRz = rz;
    hasPrev = true;
  }

  if (positions.length < 9) return null;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  const mat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: opacity < 0.99,
    opacity,
    side: THREE.DoubleSide,
    depthTest: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = renderOrder;
  return mesh;
}

const _terrainBox = new THREE.Box3();
const _rayEntryPt = new THREE.Vector3();
const _rayExitPt = new THREE.Vector3();

/**
 * Sub-0.015 ms analytical ray-heightfield intersection (replaces 720,000-triangle CPU
 * `THREE.Raycaster.intersectObject` so `terrainMesh` stays 100% GPU-displaced!).
 */
function intersectTerrainHeightfield(ray) {
  const patch = state.terrainPatch;
  if (!patch) return null;
  const half = patch.span_m * 0.5;
  const maxLocalY = Math.max(20.0, patch.max_elevation_m - patch.min_elevation_m + 15.0);
  _terrainBox.min.set(-half, -10.0, -half);
  _terrainBox.max.set(half, maxLocalY, half);

  let tMin = 0.0;
  if (!_terrainBox.containsPoint(ray.origin)) {
    const hitEntry = ray.intersectBox(_terrainBox, _rayEntryPt);
    if (!hitEntry) return null;
    tMin = ray.origin.distanceTo(_rayEntryPt);
  }

  // Compute exit distance along ray inside bounding box
  let tMax = tMin + patch.span_m * 1.6;
  const invDx = Math.abs(ray.direction.x) > 1e-6 ? 1.0 / ray.direction.x : 1e9;
  const invDy = Math.abs(ray.direction.y) > 1e-6 ? 1.0 / ray.direction.y : 1e9;
  const invDz = Math.abs(ray.direction.z) > 1e-6 ? 1.0 / ray.direction.z : 1e9;
  const tx1 = (-half - ray.origin.x) * invDx;
  const tx2 = (half - ray.origin.x) * invDx;
  const ty1 = (-10.0 - ray.origin.y) * invDy;
  const ty2 = (maxLocalY - ray.origin.y) * invDy;
  const tz1 = (-half - ray.origin.z) * invDz;
  const tz2 = (half - ray.origin.z) * invDz;
  const boxExit = Math.min(Math.max(tx1, tx2), Math.max(ty1, ty2), Math.max(tz1, tz2));
  if (boxExit > tMin) tMax = Math.min(tMax, boxExit);

  const STEPS = 140;
  const dt = (tMax - tMin) / STEPS;
  let prevT = tMin;
  for (let i = 0; i <= STEPS; i++) {
    const t = tMin + i * dt;
    const px = ray.origin.x + ray.direction.x * t;
    const py = ray.origin.y + ray.direction.y * t;
    const pz = ray.origin.z + ray.direction.z * t;
    if (Math.abs(px) <= half && Math.abs(pz) <= half) {
      const terrY = sampleLocalTerrainY(px, -pz);
      if (py <= terrY) {
        let lo = prevT;
        let hi = t;
        for (let b = 0; b < 7; b++) {
          const mid = 0.5 * (lo + hi);
          const mx = ray.origin.x + ray.direction.x * mid;
          const my = ray.origin.y + ray.direction.y * mid;
          const mz = ray.origin.z + ray.direction.z * mid;
          if (my <= sampleLocalTerrainY(mx, -mz)) hi = mid;
          else lo = mid;
        }
        const hitT = 0.5 * (lo + hi);
        const hx = ray.origin.x + ray.direction.x * hitT;
        const hz = ray.origin.z + ray.direction.z * hitT;
        const hy = sampleLocalTerrainY(hx, -hz);
        _rayExitPt.set(hx, hy, hz);
        return { point: _rayExitPt.clone(), distance: hitT };
      }
    }
    prevT = t;
  }
  return null;
}

let hoveredLabelSprite = null;
const _tmpSpriteWorldPos = new THREE.Vector3();

function makeTextSprite(
  text,
  bgColor = "#0f172a",
  borderColor = "#f59e0b",
  textColor = "#f8fafc",
  opts = {}
) {
  const cacheKey = `hi2|${text}|${bgColor}|${borderColor}|${textColor}`;
  let cached = spriteTextureCache.get(cacheKey);
  if (!cached) {
    if (spriteTextureCache.size > 128) {
      const oldestKey = spriteTextureCache.keys().next().value;
      const oldEntry = spriteTextureCache.get(oldestKey);
      (oldEntry?.tex || oldEntry)?.dispose?.();
      spriteTextureCache.delete(oldestKey);
    }
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    // 2× Hi-DPI canvas so 3D cards stay razor-sharp both at rest and when enlarged on hover
    const fontSpec = "700 44px -apple-system, BlinkMacSystemFont, 'Inter', sans-serif";
    ctx.font = fontSpec;
    const textW = Math.ceil(ctx.measureText(text).width);
    const canvasW = Math.max(440, Math.min(2048, textW + 108));
    const canvasH = 136;
    canvas.width = canvasW;
    canvas.height = canvasH;

    ctx.fillStyle = bgColor;
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.roundRect(10, 10, canvasW - 20, canvasH - 20, 28);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = textColor;
    ctx.font = fontSpec;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.shadowColor = "rgba(0, 0, 0, 0.55)";
    ctx.shadowBlur = 4;
    ctx.fillText(text, canvasW / 2, canvasH / 2 + 2, canvasW - 64);
    ctx.shadowBlur = 0;

    const tex = new THREE.CanvasTexture(canvas);
    tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy?.() || 4);
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    cached = { tex, aspect: canvasW / canvasH };
    spriteTextureCache.set(cacheKey, cached);
  }

  const tex = cached.tex || cached;
  const aspect = cached.aspect || 440 / 136;
  const restPxHeight = Number.isFinite(opts.restPxHeight) ? opts.restPxHeight : 28;
  const hoverPxHeight = Number.isFinite(opts.hoverPxHeight)
    ? opts.hoverPxHeight
    : Math.max(52, Math.round(restPxHeight * 2.0));
  const mat = new THREE.SpriteMaterial({
    map: tex,
    depthTest: false,
    transparent: true,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.userData.isLabelSprite = true;
  sprite.userData.labelText = text;
  sprite.userData.aspect = aspect;
  sprite.userData.restPxHeight = restPxHeight;
  sprite.userData.hoverPxHeight = hoverPxHeight;
  sprite.userData.currentPxHeight = restPxHeight;
  sprite.userData.baseRenderOrder = opts.renderOrder || 999;
  sprite.scale.set(98 * aspect, 98, 1);
  sprite.renderOrder = sprite.userData.baseRenderOrder;
  return sprite;
}

function collectVisibleLabelSprites() {
  const out = [];
  const roots = [
    trailsGroup,
    parkTrailsGroup,
    customPinGroup,
    recommendedTrailGroup,
    corridorGatesSubGroup,
    nightAstroSubGroup,
  ];
  for (let i = 0; i < roots.length; i++) {
    const grp = roots[i];
    if (!grp || !grp.visible) continue;
    // Also ensure ancestor group (e.g. sunBeamsGroup / sunBeamsDynamicExtrasGroup) is visible
    let anc = grp.parent;
    let ancVisible = true;
    while (anc) {
      if (!anc.visible) {
        ancVisible = false;
        break;
      }
      anc = anc.parent;
    }
    if (!ancVisible) continue;
    for (let j = 0; j < grp.children.length; j++) {
      const ch = grp.children[j];
      if (ch.visible && ch.isSprite && ch.userData?.isLabelSprite) {
        out.push(ch);
      }
    }
  }
  return out;
}

function update3DLabelSprites(dtS = 0.016) {
  const sprites = collectVisibleLabelSprites();
  if (sprites.length === 0) return;

  // If hovered sprite is no longer mounted/visible, release hover
  if (hoveredLabelSprite && !sprites.includes(hoveredLabelSprite)) {
    hoveredLabelSprite = null;
  }

  const viewportH = Math.max(240, renderer.domElement.clientHeight || window.innerHeight || 800);
  const tanHalfFov = Math.tan(THREE.MathUtils.degToRad((camera.fov || 45) * 0.5));
  const lerpAlpha = 1.0 - Math.exp(-15.0 * Math.min(0.1, Math.max(0.004, dtS)));
  let stillAnimating = false;

  for (let i = 0; i < sprites.length; i++) {
    const sp = sprites[i];
    const isHovered = sp === hoveredLabelSprite;
    const targetPx = isHovered
      ? sp.userData.hoverPxHeight || 54
      : sp.userData.restPxHeight || 28;
    const prevPx = Number.isFinite(sp.userData.currentPxHeight)
      ? sp.userData.currentPxHeight
      : targetPx;
    const nextPx =
      Math.abs(targetPx - prevPx) < 0.25
        ? targetPx
        : prevPx + (targetPx - prevPx) * lerpAlpha;
    sp.userData.currentPxHeight = nextPx;
    if (Math.abs(targetPx - nextPx) >= 0.25) {
      stillAnimating = true;
    }

    sp.getWorldPosition(_tmpSpriteWorldPos);
    const camDist = Math.max(40, camera.position.distanceTo(_tmpSpriteWorldPos));
    const worldPerPx = (2.0 * camDist * tanHalfFov) / viewportH;
    const worldH = Math.max(18, Math.min(3400, nextPx * worldPerPx));
    const aspect = sp.userData.aspect || 4.0;
    sp.scale.set(worldH * aspect, worldH, 1);
    sp.renderOrder = isHovered ? 2000 : sp.userData.baseRenderOrder || 999;
  }

  if (stillAnimating) {
    lastUserActivityMs = performance.now();
  }
}

// Cached flat PlaneGeometry reused across scenarios — displaced 100% in `TERRAIN_VERTEX_SHADER` on GPU!
let cachedTerrainPlaneKey = "";
let cachedTerrainPlaneGeo = null;

// ============================================================================
// Build High-Density 600x600 GPU-Displaced Terrain Mesh + Sync DEM to GPU Fluid Solver
// ============================================================================
function buildTerrainMesh() {
  if (terrainShaderMaterial) {
    terrainShaderMaterial.uniforms?.uHeightTex?.value?.dispose?.();
    if (
      terrainShaderMaterial.uniforms?.uOrthoTex?.value &&
      terrainShaderMaterial.uniforms.uOrthoTex.value !== dummyWhiteTex
    ) {
      terrainShaderMaterial.uniforms.uOrthoTex.value.dispose?.();
    }
    terrainShaderMaterial.dispose();
    terrainShaderMaterial = null;
  }
  terrainGroup.clear();
  terrainMeshRef = null;

  const patch = state.terrainPatch;
  if (!patch) return;

  const n = patch.grid_size;
  const spanM = patch.span_m;
  const minZ = patch.min_elevation_m;
  const maxZ = patch.max_elevation_m;

  const floatData =
    patch.elevations instanceof Float32Array
      ? patch.elevations
      : new Float32Array(patch.elevations);
  patch.elevations = floatData;

  const heightTex = new THREE.DataTexture(
    floatData,
    n,
    n,
    THREE.RedFormat,
    THREE.FloatType
  );
  heightTex.magFilter = THREE.LinearFilter;
  heightTex.minFilter = THREE.LinearFilter;
  heightTex.needsUpdate = true;

  const meshSegs = Math.min(1023, Math.max(1, n - 1));
  state.terrainMeshSegs = meshSegs;
  const geoKey = `${meshSegs}_${spanM}`;
  if (cachedTerrainPlaneKey !== geoKey || !cachedTerrainPlaneGeo) {
    cachedTerrainPlaneGeo?.dispose?.();
    cachedTerrainPlaneGeo = new THREE.PlaneGeometry(spanM, spanM, meshSegs, meshSegs);
    cachedTerrainPlaneGeo.rotateX(-Math.PI / 2);
    cachedTerrainPlaneGeo.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(0, 1500, 0),
      spanM * 0.9
    );
    cachedTerrainPlaneKey = geoKey;
  }

  const lm = state.shootReport?.target_landmark;
  const upperZ = lm ? lm.upper_face_z_m : maxZ * 0.9;

  terrainShaderMaterial = new THREE.ShaderMaterial({
    vertexShader: TERRAIN_VERTEX_SHADER,
    fragmentShader: TERRAIN_FRAGMENT_SHADER,
    uniforms: {
      uHeightTex: { value: heightTex },
      uTerrainBakeTex: { value: volumetricEngine.getTerrainBakeTexture() },
      uOrthoTex: { value: dummyWhiteTex },
      uSpatialCloudTex: { value: spatialCloudTex },
      uCloudShadowTex: { value: volumetricEngine.getShadowMapTexture() },
      uCloudDomainM: { value: volumetricEngine.telemetry.domainXyM || 18000.0 },
      uUseFluidShadows: { value: state.showAtmosphere ? 1.0 : 0.0 },
      uHasOrtho: { value: 0.0 },
      uGridSize: { value: n },
      uSpanM: { value: spanM },
      uSpatialSpanM: { value: 18400.0 },
      uMinZ: { value: minZ },
      uMaxZ: { value: maxZ },
      uSunDirENU: { value: new THREE.Vector3(-0.85, -0.35, 0.08).normalize() },
      uWindDirENU: { value: new THREE.Vector2(0.88, -0.46) },
      uTargetEN: { value: new THREE.Vector2(0, 0) },
      uTargetUpperZ: { value: upperZ },
      uHighlightZone: { value: state.highlightLandingZone ? 1.0 : 0.0 },
      uShowViewshed: { value: state.showViewshed ? 1.0 : 0.0 },
      uSurfaceStyle: { value: state.surfaceStyle },
      uFogBaseM: { value: 90.0 },
      uFogTopM: { value: 380.0 },
      uFogStrength: { value: 0.25 },
      uCloudGaps: { value: createDefaultCloudGapsUniform() },
      uNumCloudGaps: { value: 0.0 },
      uMeanCloudTau: { value: 0.35 },
      uCloudTime: { value: 0.0 },
      uArchKeyTint: { value: new THREE.Color(0xffa042) },
      uArchShadowTint: { value: new THREE.Color(0x1b2d56) },
      uArchDirectWeight: { value: 1.25 },
      uArchAmbientWeight: { value: 0.32 },
      uArchShadowSharpness: { value: 1.15 },
      uArchMicroContrast: { value: 1.22 },
      uArchSpotlightDrama: { value: 0.0 },
      uArchWarmth: { value: 0.9 },
      uSceneFogColor: { value: new THREE.Color(0x2d466e) },
      uSceneFogDensity: { value: 0.000014 },
      uAerialLayerStrength: { value: 0.25 },
      ...volumetricEngine.getCorridorUniforms(),
    },
  });

  // Couple the high-res USGS 3DEP DEM directly into the GPU 128x128x48 Navier-Stokes & Cirrus solver + DEM Baker!
  volumetricEngine.setTerrainDem(
    floatData,
    n,
    spanM,
    minZ,
    patch.center_lat,
    patch.center_lon,
    heightTex,
    maxZ
  );
  volumetricEngine.updateTerrainBakeUniforms({
    sunDirENU: terrainShaderMaterial.uniforms.uSunDirENU.value,
    targetEN: terrainShaderMaterial.uniforms.uTargetEN.value,
    targetUpperZ: upperZ,
    showViewshed: state.showViewshed,
  });

  const mesh = new THREE.Mesh(cachedTerrainPlaneGeo, terrainShaderMaterial);
  mesh.frustumCulled = false;
  terrainMeshRef = mesh;
  terrainGroup.add(mesh);

  // Sync new heightTex to GPU Light-Field & GPU Monolith Grazing Sunbeam shaders if already initialized
  syncGpuLightOverlaysDem(heightTex, n, spanM, minZ);

  // Asynchronously load USGS National Map Orthoimagery texture for this patch
  const orthoUrl = `/api/usgs-ortho?lat=${patch.center_lat}&lon=${patch.center_lon}&span_m=${patch.span_m}`;
  textureLoader.load(
    orthoUrl,
    (orthoTex) => {
      orthoTex.colorSpace = THREE.SRGBColorSpace;
      orthoTex.minFilter = THREE.LinearMipmapLinearFilter;
      orthoTex.magFilter = THREE.LinearFilter;
      orthoTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
      if (terrainShaderMaterial) {
        terrainShaderMaterial.uniforms.uOrthoTex.value = orthoTex;
        terrainShaderMaterial.uniforms.uHasOrtho.value = 1.0;
        wakeRenderLoop(false);
      }
    },
    undefined,
    () => {
      // Ortho fetch optional fallback
    }
  );
}

// ============================================================================
// Build 3D Trails, Viewpoint Beacons (VP1..VP3) & Camera Sightlines
// Only the actively selected viewpoint shows its floating label & bright sightline
// ============================================================================
function buildTrailsAndSightlines() {
  disposeObjectTree(trailsGroup);
  vpMarkerMeshes = [];

  const report = state.shootReport;
  const patch = state.terrainPatch;
  if (!report || !patch) return;

  const lm = report.target_landmark;
  const summitPos = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
  const upperFacePos = latLonElevToWorld(lm.upper_face_lat, lm.upper_face_lon, lm.upper_face_z_m);

  if (terrainShaderMaterial) {
    terrainShaderMaterial.uniforms.uTargetEN.value.set(summitPos.x, -summitPos.z);
    terrainShaderMaterial.uniforms.uTargetUpperZ.value = lm.upper_face_z_m;
    volumetricEngine.updateTerrainBakeUniforms({
      targetEN: terrainShaderMaterial.uniforms.uTargetEN.value,
      targetUpperZ: lm.upper_face_z_m,
    });
  }

  // Target Landmark Crown Beacon + Label
  const crownGeo = new THREE.OctahedronGeometry(28, 1);
  const crownMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
  const crownMesh = new THREE.Mesh(crownGeo, crownMat);
  crownMesh.position.copy(summitPos).add(new THREE.Vector3(0, 42, 0));
  trailsGroup.add(crownMesh);

  const lmSprite = makeTextSprite(`★ ${lm.name.toUpperCase()}`, "#0f172a", "#fbbf24", "#fde68a");
  lmSprite.position.copy(summitPos).add(new THREE.Vector3(0, 195, 0));
  trailsGroup.add(lmSprite);

  // Each Top Viewpoint (VP1, VP2, VP3)
  report.top_viewpoints.forEach((vp, idx) => {
    const colorInt = VP_COLORS[idx % VP_COLORS.length];
    const colorHex = VP_HEX[idx % VP_HEX.length];
    const isSelected = idx === state.selectedVpIndex;

    // 1. Sub-meter Ground-Draped 3D Hiking Trail Ribbon from Trailhead -> Viewpoint (no floating tubes or spline overshoot!)
    if (vp.trail_path_to_vp && vp.trail_path_to_vp.length >= 2) {
      const rawPoints = vp.trail_path_to_vp.map(([lon, lat, elev]) => latLonElevToWorld(lat, lon, elev));
      const densePoints = densifyPolylineOnTerrain(rawPoints, 3.5, 64);
      if (densePoints.length >= 2) {
        if (isSelected) {
          const casingMesh = buildDrapedTrailRibbonMesh(densePoints, 8.2, 0.55, 0x06101f, 0.82, 3);
          if (casingMesh) {
            casingMesh.userData = { vpIndex: idx };
            trailsGroup.add(casingMesh);
          }
        }
        const ribbonMesh = buildDrapedTrailRibbonMesh(
          densePoints,
          isSelected ? 5.6 : 3.2,
          isSelected ? 0.92 : 0.65,
          colorInt,
          isSelected ? 0.94 : 0.28,
          isSelected ? 4 : 3
        );
        if (ribbonMesh) {
          ribbonMesh.userData = { vpIndex: idx };
          trailsGroup.add(ribbonMesh);
        }
      }
    }

    // 2. Clickable Viewpoint Marker Pillar (snapped directly onto exact rendered terrain triangle)
    const vpPos = latLonElevToWorld(
      vp.viewpoint_lat,
      vp.viewpoint_lon,
      vp.viewpoint_elevation_m
    );
    vpPos.y = sampleRenderedTerrainMeshY(vpPos.x, vpPos.z);

    const pillarGeo = new THREE.CylinderGeometry(isSelected ? 22 : 15, 5, isSelected ? 120 : 85, 16);
    const pillarMat = new THREE.MeshBasicMaterial({
      color: colorInt,
      transparent: true,
      opacity: isSelected ? 1.0 : 0.65,
    });
    const pillar = new THREE.Mesh(pillarGeo, pillarMat);
    pillar.position.copy(vpPos).add(new THREE.Vector3(0, isSelected ? 60 : 42, 0));
    pillar.userData = { vpIndex: idx };
    trailsGroup.add(pillar);
    vpMarkerMeshes.push(pillar);

    // Only highlight the floating 3D billboard & sightline beam for the selected viewpoint
    if (isSelected) {
      const vpLabel = makeTextSprite(
        `VP${vp.viewpoint_rank} • ${vp.viewpoint_label} (${vp.hike_distance_to_vp_miles} mi)`,
        "#0f172a",
        colorHex,
        "#ffffff"
      );
      vpLabel.position.copy(vpPos).add(new THREE.Vector3(0, 175, 0));
      vpLabel.userData = { vpIndex: idx };
      trailsGroup.add(vpLabel);

      const sightStart = vpPos.clone().add(new THREE.Vector3(0, 24, 0));
      const sightEnd = upperFacePos.clone().add(new THREE.Vector3(0, 18, 0));
      const sightGeo = new THREE.BufferGeometry().setFromPoints([sightStart, sightEnd]);
      const sightMat = new THREE.LineDashedMaterial({
        color: colorInt,
        dashSize: 85,
        gapSize: 42,
        transparent: true,
        opacity: 0.92,
      });
      const sightLine = new THREE.Line(sightGeo, sightMat);
      sightLine.computeLineDistances();
      trailsGroup.add(sightLine);
    }
  });

  trailsGroup.visible = state.showSightlines && state.cameraMode === "orbit";
}

// ============================================================================
// Instant Client-Side Sightline & Cross-Section Profiler (< 1 ms on Click)
// ============================================================================
// ============================================================================
// Multi-Aspect 3D Landmark Crown Geometry (summit + 8 compass rim crests)
// Treats monoliths/peaks as 3D volumes photographable from all 360° angles.
// ============================================================================
function getLandmark3DCrownCandidates(lm) {
  const patch = state.terrainPatch;
  if (!lm || !patch) return null;

  const summitLat = lm.summit_lat ?? lm.upper_face_lat;
  const summitLon = lm.summit_lon ?? lm.upper_face_lon;
  const summitZ = lm.summit_elevation_m ?? lm.upper_face_z_m ?? 0;
  const summitWorld = latLonElevToWorld(summitLat, summitLon, summitZ);

  const candidates = [];
  const rimWorlds = [];

  if (Array.isArray(lm.crown_rim_points) && lm.crown_rim_points.length > 0) {
    lm.crown_rim_points.forEach((pt, idx) => {
      const clat = pt[0];
      const clon = pt[1];
      const cz = pt[2];
      const w = latLonElevToWorld(clat, clon, cz);
      const isSummit = idx === 0;
      candidates.push({ lat: clat, lon: clon, elevM: cz, world: w, isSummit });
      if (!isSummit && rimWorlds.length < 8) {
        rimWorlds.push(w);
      }
    });
  } else {
    candidates.push({
      lat: summitLat,
      lon: summitLon,
      elevM: summitZ,
      world: summitWorld.clone(),
      isSummit: true,
    });
    const mPerLat = 111132.92;
    const mPerLon = Math.max(10000, 111412.84 * Math.cos((summitLat * Math.PI) / 180));
    const minZ = patch.min_elevation_m ?? 0;
    for (let oct = 0; oct < 8; oct++) {
      const ang = (oct * Math.PI) / 4;
      let bestW = summitWorld.clone();
      let bestLat = summitLat;
      let bestLon = summitLon;
      let bestElev = summitZ;
      let bestY = -Infinity;
      for (const rM of [140, 240]) {
        const rlat = summitLat + (rM * Math.cos(ang)) / mPerLat;
        const rlon = summitLon + (rM * Math.sin(ang)) / mPerLon;
        const w = latLonElevToWorld(rlat, rlon, summitZ);
        const ty = sampleLocalTerrainY(w.x, -w.z);
        if (ty > bestY) {
          bestY = ty;
          w.y = ty;
          bestW = w;
          bestLat = rlat;
          bestLon = rlon;
          bestElev = minZ + ty;
        }
      }
      candidates.push({ lat: bestLat, lon: bestLon, elevM: bestElev, world: bestW, isSummit: false });
      rimWorlds.push(bestW);
    }
  }

  // Also include the primary cliff face as an extra candidate for front-aspect shots
  if (
    Number.isFinite(lm.upper_face_lat) &&
    Number.isFinite(lm.upper_face_lon) &&
    Number.isFinite(lm.upper_face_z_m)
  ) {
    candidates.push({
      lat: lm.upper_face_lat,
      lon: lm.upper_face_lon,
      elevM: lm.upper_face_z_m,
      world: latLonElevToWorld(lm.upper_face_lat, lm.upper_face_lon, lm.upper_face_z_m),
      isSummit: false,
    });
  }

  while (rimWorlds.length < 8) {
    rimWorlds.push(summitWorld.clone());
  }

  return {
    summit: { lat: summitLat, lon: summitLon, elevM: summitZ, world: summitWorld },
    rimWorlds,
    candidates,
  };
}

let _cachedSubjectMassifKey = "";
let _cachedSubjectMassif = null;

function compassFaceLabel(aspectDeg) {
  const dirs = [
    "Northern face",
    "Northeastern face",
    "Eastern face",
    "Southeastern face",
    "Southern face",
    "Southwestern face",
    "Western face",
    "Northwestern face",
  ];
  const idx = Math.floor((((aspectDeg % 360) + 360) % 360 + 22.5) / 45) % 8;
  return dirs[idx];
}

// Auto-extract the full 3D topographic massif (perimeter + interior facets + 3D surface normals)
// of ANY selected mountain, monolith, or rock directly from the loaded DEM heightfield.
function extractSubjectMassifFromDem(lm) {
  const patch = state.terrainPatch;
  if (!lm || !patch) return null;

  const summitLat = lm.summit_lat ?? lm.upper_face_lat;
  const summitLon = lm.summit_lon ?? lm.upper_face_lon;
  const summitZ = lm.summit_elevation_m ?? lm.upper_face_z_m ?? 0;
  const cacheKey = `${summitLat.toFixed(5)}_${summitLon.toFixed(5)}_${patch.span_m}_${patch.grid_size}`;
  if (cacheKey === _cachedSubjectMassifKey && _cachedSubjectMassif) {
    return _cachedSubjectMassif;
  }

  const summitWorld = latLonElevToWorld(summitLat, summitLon, summitZ);
  const demSummitY = sampleLocalTerrainY(summitWorld.x, -summitWorld.z);
  if (Number.isFinite(demSummitY) && demSummitY > summitWorld.y - 30) {
    summitWorld.y = Math.max(summitWorld.y, demSummitY);
  }

  const halfSpan = patch.span_m * 0.485;
  const minZ = patch.min_elevation_m ?? 0;

  // Estimate local topographic prominence around the summit (handles peaks of any scale)
  let localBaseY = summitWorld.y;
  for (let oct = 0; oct < 12; oct++) {
    const ang = (oct * Math.PI) / 6;
    for (const r of [420, 760]) {
      const px = summitWorld.x + Math.sin(ang) * r;
      const pz = summitWorld.z - Math.cos(ang) * r;
      if (Math.abs(px) > halfSpan || Math.abs(pz) > halfSpan) continue;
      localBaseY = Math.min(localBaseY, sampleLocalTerrainY(px, -pz));
    }
  }
  const reliefM = Math.max(
    110,
    Math.min(1100, lm.vertical_relief_m || Math.max(120, summitWorld.y - localBaseY))
  );
  const maxRadiusM = Math.max(210, Math.min(540, reliefM * 0.56));
  const lowerCutoffY = summitWorld.y - Math.max(115, reliefM * 0.52);

  const eps = 20;
  const makeFacet = (px, pz, isSummit, isPerimeter, spokeIdx) => {
    const py = sampleLocalTerrainY(px, -pz);
    const hL = sampleLocalTerrainY(px - eps, -pz);
    const hR = sampleLocalTerrainY(px + eps, -pz);
    const hD = sampleLocalTerrainY(px, -(pz + eps));
    const hU = sampleLocalTerrainY(px, -(pz - eps));
    let nx = hL - hR;
    let ny = 2 * eps;
    let nz = hU - hD;
    const nLen = Math.max(1e-5, Math.hypot(nx, ny, nz));
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
    return {
      world: new THREE.Vector3(px, py, pz),
      elevM: minZ + py,
      normal: new THREE.Vector3(nx, ny, nz),
      isSummit,
      isPerimeter,
      spokeIdx,
    };
  };

  const facets = [makeFacet(summitWorld.x, summitWorld.z, true, false, -1)];
  const perimeterPts = [];
  const numSpokes = 24;

  for (let s = 0; s < numSpokes; s++) {
    const ang = (s * Math.PI * 2) / numSpokes;
    const dirX = Math.sin(ang);
    const dirZ = -Math.cos(ang);

    let minSeenY = summitWorld.y;
    let spokeEndR = 140;

    for (let r = 40; r <= maxRadiusM; r += 25) {
      const px = summitWorld.x + dirX * r;
      const pz = summitWorld.z + dirZ * r;
      if (Math.abs(px) > halfSpan || Math.abs(pz) > halfSpan) break;
      const y = sampleLocalTerrainY(px, -pz);

      // Stop cleanly at natural saddles/cols separating this peak from neighboring ridges
      if (r >= 95 && minSeenY < summitWorld.y - 32 && y > minSeenY + 18) {
        break;
      }
      spokeEndR = r;
      if (y < minSeenY) minSeenY = y;
      // Stop once we descend below the upper massif body
      if (r >= 115 && y < lowerCutoffY) {
        break;
      }
    }

    const r1 = spokeEndR * 0.38;
    const r2 = spokeEndR * 0.72;
    const r3 = spokeEndR;
    facets.push(makeFacet(summitWorld.x + dirX * r1, summitWorld.z + dirZ * r1, false, false, s));
    facets.push(makeFacet(summitWorld.x + dirX * r2, summitWorld.z + dirZ * r2, false, false, s));
    const perimFacet = makeFacet(
      summitWorld.x + dirX * r3,
      summitWorld.z + dirZ * r3,
      false,
      true,
      s
    );
    facets.push(perimFacet);
    perimeterPts.push(perimFacet.world);
  }

  _cachedSubjectMassifKey = cacheKey;
  _cachedSubjectMassif = {
    summitWorld,
    reliefM,
    maxRadiusM,
    facets,
    perimeterPts,
  };
  return _cachedSubjectMassif;
}

// 2D Andrew's Monotone Chain convex hull on projected angular coordinates (u, v)
// Returns the ordered closed silhouette outline of the visible rock points as seen from the tripod.
function computeAngularSilhouetteHull(projectedPts) {
  if (projectedPts.length <= 3) return projectedPts;
  const pts = projectedPts.slice().sort((a, b) => (a.u === b.u ? a.v - b.v : a.u - b.u));
  const cross = (o, a, b) => (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);

  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

// Cast curved-Earth DEM rays from `tripodWorld` across the ENTIRE front-facing 3D massif of `lm`.
// Returns exact visible surface %, facing compass side ("Northern face", etc.), visible facets,
// and the ordered 3D silhouette outline loop for painting optical rays to the rock's whole area.
function analyzeWholeSubjectVisibility(tripodWorld, lm) {
  const massif = extractSubjectMassifFromDem(lm);
  if (!massif || !state.terrainPatch) return null;

  const summit = massif.summitWorld;
  const vx = tripodWorld.x - summit.x;
  const vz = tripodWorld.z - summit.z;
  const horizDistM = Math.max(10, Math.hypot(vx, vz));
  const aspectFromSummitDeg = ((((Math.atan2(vx, -vz) * 180) / Math.PI) + 360) % 360);
  const faceLabel = compassFaceLabel(aspectFromSummitDeg);

  const toCamX = vx / horizDistM;
  const toCamZ = vz / horizDistM;
  const eyeY = tripodWorld.y + 1.8;

  // Orthonormal view basis for projecting visible rock points onto the camera's angular silhouette plane
  const fwd = new THREE.Vector3(summit.x - tripodWorld.x, summit.y - eyeY, summit.z - tripodWorld.z);
  if (fwd.lengthSq() < 1e-4) fwd.set(0, 0, -1);
  fwd.normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(fwd, worldUp);
  if (right.lengthSq() < 1e-4) right.set(1, 0, 0);
  right.normalize();
  const camUp = new THREE.Vector3().crossVectors(right, fwd).normalize();

  const frontFacets = [];
  const visibleFacets = [];
  const projectedVisible = [];
  let minObstructionM = Infinity;

  for (const facet of massif.facets) {
    const p = facet.world;
    const dxToCam = tripodWorld.x - p.x;
    const dyToCam = eyeY - p.y;
    const dzToCam = tripodWorld.z - p.z;
    const dist3D = Math.max(10, Math.hypot(dxToCam, dyToCam, dzToCam));
    const camDotNormal =
      (facet.normal.x * dxToCam + facet.normal.y * dyToCam + facet.normal.z * dzToCam) / dist3D;
    const offX = p.x - summit.x;
    const offZ = p.z - summit.z;
    const onNearHemisphere = offX * toCamX + offZ * toCamZ >= -massif.maxRadiusM * 0.12;

    if (!facet.isSummit && camDotNormal <= 0.03 && !onNearHemisphere) {
      continue;
    }
    frontFacets.push(facet);

    // Curved-Earth DEM raycast from tripod eye to this specific point on the mountain surface
    const rdx = p.x - tripodWorld.x;
    const rdz = p.z - tripodWorld.z;
    const rDist = Math.max(10, Math.hypot(rdx, rdz));
    const targetY = p.y + 3.5;
    const startClearM = Math.max(18, Math.min(70, rDist * 0.05));
    const endClearM = facet.isSummit
      ? Math.max(45, Math.min(130, rDist * 0.11))
      : Math.max(28, Math.min(85, rDist * 0.07));

    let maxObsM = 0;
    const steps = 20;
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const dM = rDist * t;
      if (dM < startClearM || dM > rDist - endClearM) continue;
      const sx = tripodWorld.x + rdx * t;
      const sz = tripodWorld.z + rdz * t;
      const curvDrop = (dM * (rDist - dM)) / 14698000.0;
      const rayY = eyeY + (targetY - eyeY) * t - curvDrop;
      const gy = sampleLocalTerrainY(sx, -sz);
      const excess = gy - rayY;
      if (excess > maxObsM) maxObsM = excess;
    }

    if (maxObsM < minObstructionM) minObstructionM = maxObsM;
    if (maxObsM <= 7.0) {
      visibleFacets.push(facet);
      const relX = p.x - tripodWorld.x;
      const relY = p.y - eyeY;
      const relZ = p.z - tripodWorld.z;
      const zProj = Math.max(1, relX * fwd.x + relY * fwd.y + relZ * fwd.z);
      const xProj = relX * right.x + relY * right.y + relZ * right.z;
      const yProj = relX * camUp.x + relY * camUp.y + relZ * camUp.z;
      projectedVisible.push({
        u: Math.atan2(xProj, zProj),
        v: Math.atan2(yProj, zProj),
        facet,
      });
    }
  }

  const visibleFraction =
    frontFacets.length > 0 ? visibleFacets.length / frontFacets.length : 0;
  const visiblePct = Math.round(visibleFraction * 100);
  const hull = computeAngularSilhouetteHull(projectedVisible);
  const outlineWorldPts = hull.map((h) => h.facet.world);

  // Pick a clean representative aim point (highest visible point, or summit fallback)
  let bestVisibleFacet = visibleFacets[0] || null;
  for (const vf of visibleFacets) {
    if (!bestVisibleFacet || vf.world.y > bestVisibleFacet.world.y) {
      bestVisibleFacet = vf;
    }
  }

  return {
    massif,
    faceLabel,
    aspectFromSummitDeg,
    frontCount: frontFacets.length,
    visibleCount: visibleFacets.length,
    visibleFraction,
    visiblePct,
    isVisible: visibleFacets.length >= 2 && visiblePct >= 5,
    visibleFacets,
    outlineWorldPts,
    perimeterPts: massif.perimeterPts,
    bestVisibleFacet,
    minObstructionM: Number.isFinite(minObstructionM) ? minObstructionM : 0,
  };
}

function buildInstantClientTripodReport(lat, lon, elevM) {
  const lm = state.shootReport?.target_landmark;
  const patch = state.terrainPatch;
  if (!lm || !patch) return null;

  const crown = getLandmark3DCrownCandidates(lm);
  if (!crown) return null;

  const tripodWorld = latLonElevToWorld(lat, lon, elevM);
  const wholeVis = analyzeWholeSubjectVisibility(tripodWorld, lm);
  const startElevM = elevM + 1.8; // 1.8m tripod height
  const numSamples = 64;

  let bestCand = crown.candidates[0];
  let bestProfile = [];
  let bestMaxObstructionFt = Infinity;
  let bestObstructionDistMi = null;
  let bestDistM = 0;
  let bestBearingDeg = 0;
  let bestRankScore = -Infinity;

  for (const cand of crown.candidates) {
    const targetWorld = cand.world;
    const dx = targetWorld.x - tripodWorld.x;
    const dz = targetWorld.z - tripodWorld.z; // Note: North is -z
    const dNorth = -dz;
    const distM = Math.max(10, Math.hypot(dx, dNorth));
    const distMiles = distM / 1609.344;
    const bearingDeg = Number(((((Math.atan2(dx, dNorth) * 180) / Math.PI) + 360) % 360).toFixed(1));

    const startClearM = Math.max(20, Math.min(90, distM * 0.06));
    const selfClearM = cand.isSummit
      ? Math.max(55, Math.min(220, distM * 0.18))
      : Math.max(35, Math.min(140, distM * 0.12));

    const endElevM = cand.elevM;
    const dropTargetM = (distM * distM) / 14698000.0;
    const effEndElevM = endElevM - dropTargetM;

    const profile = [];
    let maxObsFt = 0;
    let obsDistMi = null;

    for (let i = 0; i < numSamples; i++) {
      const t = i / (numSamples - 1);
      const dM = distM * t;
      const sx = tripodWorld.x + dx * t;
      const sz = tripodWorld.z + dz * t;
      const terrainLocalY =
        i === 0
          ? tripodWorld.y
          : i === numSamples - 1
            ? targetWorld.y
            : sampleLocalTerrainY(sx, -sz);

      const curvDropM = (dM * dM) / 14698000.0;
      const terrainElevM = (patch.min_elevation_m ?? 0) + terrainLocalY - curvDropM;
      const rayElevM = startElevM + (effEndElevM - startElevM) * t;
      const terrainFt = terrainElevM * 3.28084;
      const rayFt = rayElevM * 3.28084;

      if (i > 1 && i < numSamples - 2 && dM >= startClearM && dM <= distM - selfClearM) {
        const excessFt = terrainFt - rayFt;
        if (excessFt > maxObsFt) {
          maxObsFt = excessFt;
          obsDistMi = Number((distMiles * t).toFixed(2));
        }
      }

      profile.push({
        distance_miles: Number((distMiles * t).toFixed(3)),
        terrain_elevation_ft: Number(terrainFt.toFixed(1)),
        sightline_elevation_ft: Number(rayFt.toFixed(1)),
      });
    }

    const isClearCand = maxObsFt <= 15.0;
    const rankScore = isClearCand
      ? 100000 + cand.elevM + (cand.isSummit ? 35 : 0) - distM * 0.01
      : -maxObsFt * 3.0 + cand.elevM * 0.05;

    if (rankScore > bestRankScore) {
      bestRankScore = rankScore;
      bestCand = cand;
      bestProfile = profile;
      bestMaxObstructionFt = maxObsFt;
      bestObstructionDistMi = obsDistMi;
      bestDistM = distM;
      bestBearingDeg = bearingDeg;
    }
  }

  const distMiles = Number((bestDistM / 1609.344).toFixed(2));
  const compassDir = compassLabel(bestBearingDeg);
  const maxObstructionFt = Number.isFinite(bestMaxObstructionFt) ? bestMaxObstructionFt : 0;
  const isClear = wholeVis ? wholeVis.isVisible : maxObstructionFt <= 15.0;
  const realVisibleFrac = wholeVis ? wholeVis.visibleFraction : isClear ? 0.5 : 0.0;

  return {
    tripod_lat: lat,
    tripod_lon: lon,
    tripod_elevation_m: elevM,
    tripod_elevation_ft: elevM * 3.28084,
    target_name: lm.name,
    target_lat: bestCand.lat,
    target_lon: bestCand.lon,
    target_elevation_m: bestCand.elevM,
    max_obstruction_above_ray_ft: isClear ? 0.0 : Number(maxObstructionFt.toFixed(1)),
    obstruction_distance_miles: bestObstructionDistMi,
    sightline: {
      is_visible: isClear,
      visible_relief_fraction: Number(realVisibleFrac.toFixed(3)),
      distance_to_landmark_miles: distMiles,
      bearing_to_landmark_deg: bestBearingDeg,
      compass_direction: compassDir,
    },
    whole_subject_vis: wholeVis,
    sightline_profile: bestProfile,
    nearest_trail_option: null,
    light_notches: [],
    _isComputingBackend: true,
  };
}

// ============================================================================
// Render Clicked Custom Tripod Pin, Whole-Subject Outline Rays & Cross-Section
// ============================================================================
function renderCustomTripodPinAndCrossSection(report) {
  disposeObjectTree(customPinGroup);
  if (!report || !state.terrainPatch) return;

  const tripodWorld = latLonElevToWorld(
    report.tripod_lat,
    report.tripod_lon,
    report.tripod_elevation_m
  );
  tripodWorld.y = sampleRenderedTerrainMeshY(tripodWorld.x, tripodWorld.z);
  const targetWorld = latLonElevToWorld(
    report.target_lat,
    report.target_lon,
    report.target_elevation_m
  );

  // Compute exact whole-subject 3D massif visibility (survives async backend enrichment too!)
  const lm = state.shootReport?.target_landmark;
  const wholeVis = report.whole_subject_vis || (lm ? analyzeWholeSubjectVisibility(tripodWorld, lm) : null);
  if (wholeVis) {
    report.whole_subject_vis = wholeVis;
  }

  const isClear = wholeVis
    ? wholeVis.isVisible
    : report.sightline.is_visible && report.max_obstruction_above_ray_ft <= 15;
  const pinColorInt = isClear ? 0x10b981 : 0xf43f5e;
  const pinColorHex = isClear ? "#10b981" : "#f43f5e";

  // Pin Beacon
  const pinGeo = new THREE.CylinderGeometry(22, 5, 135, 18);
  const pinMat = new THREE.MeshBasicMaterial({ color: pinColorInt });
  const pinMesh = new THREE.Mesh(pinGeo, pinMat);
  pinMesh.position.copy(tripodWorld).add(new THREE.Vector3(0, 68, 0));
  customPinGroup.add(pinMesh);

  const faceShort = wholeVis?.faceLabel ? wholeVis.faceLabel.replace(" face", "") : "";
  const statusTag = isClear
    ? `${faceShort ? faceShort.toUpperCase() + " FACE" : "CLEAR LOS"} • ${wholeVis ? wholeVis.visiblePct + "% VISIBLE" : ""}`
    : "BLOCKED";
  const pinSprite = makeTextSprite(
    `📍 ${statusTag} • ${report.sightline.distance_to_landmark_miles} mi`,
    "#0f172a",
    pinColorHex,
    "#ffffff"
  );
  pinSprite.position.copy(tripodWorld).add(new THREE.Vector3(0, 195, 0));
  customPinGroup.add(pinSprite);

  const startPt = tripodWorld.clone().add(new THREE.Vector3(0, 22, 0));

  if (isClear && wholeVis && wholeVis.outlineWorldPts.length >= 3) {
    // 1. Paint glowing 3D Silhouette Outline directly around the visible area of the rock/mountain
    const liftedOutline = wholeVis.outlineWorldPts.map(
      (pt) => new THREE.Vector3(pt.x, pt.y + 9, pt.z)
    );
    const outlineGeo = new THREE.BufferGeometry().setFromPoints(liftedOutline);
    const outlineMat = new THREE.LineBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.96,
      depthWrite: false,
    });
    customPinGroup.add(new THREE.LineLoop(outlineGeo, outlineMat));

    // 2. Paint translucent volumetric optical visibility cone from Tripod -> Whole Visible Outline
    const nOut = liftedOutline.length;
    const fanPositions = new Float32Array(nOut * 3 * 3);
    let fi = 0;
    for (let i = 0; i < nOut; i++) {
      const a = liftedOutline[i];
      const b = liftedOutline[(i + 1) % nOut];
      fanPositions[fi++] = startPt.x;
      fanPositions[fi++] = startPt.y;
      fanPositions[fi++] = startPt.z;
      fanPositions[fi++] = a.x;
      fanPositions[fi++] = a.y;
      fanPositions[fi++] = a.z;
      fanPositions[fi++] = b.x;
      fanPositions[fi++] = b.y;
      fanPositions[fi++] = b.z;
    }
    const fanGeo = new THREE.BufferGeometry();
    fanGeo.setAttribute("position", new THREE.BufferAttribute(fanPositions, 3));
    const fanMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.11,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    customPinGroup.add(new THREE.Mesh(fanGeo, fanMat));

    // 3. Paint crisp slender ray-cast spokes from Tripod -> Outline vertices around the whole rock
    const rayStep = Math.max(1, Math.floor(nOut / 14));
    const spokeVerts = [];
    for (let i = 0; i < nOut; i += rayStep) {
      spokeVerts.push(startPt, liftedOutline[i]);
    }
    const spokeGeo = new THREE.BufferGeometry().setFromPoints(spokeVerts);
    const spokeMat = new THREE.LineBasicMaterial({
      color: 0x6ee7b7,
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
    });
    customPinGroup.add(new THREE.LineSegments(spokeGeo, spokeMat));
  } else {
    // Fallback / Occluded: single crisp ray to summit + faint red massif perimeter outline
    const endPt = targetWorld.clone().add(new THREE.Vector3(0, 20, 0));
    const lineCurve = new THREE.LineCurve3(startPt, endPt);
    const tubeGeo = new THREE.TubeGeometry(lineCurve, 24, 8, 8, false);
    const tubeMat = new THREE.MeshBasicMaterial({
      color: pinColorInt,
      transparent: true,
      opacity: 0.78,
    });
    customPinGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

    if (wholeVis?.perimeterPts?.length >= 3) {
      const hiddenOutline = wholeVis.perimeterPts.map(
        (pt) => new THREE.Vector3(pt.x, pt.y + 8, pt.z)
      );
      const hiddenGeo = new THREE.BufferGeometry().setFromPoints(hiddenOutline);
      const hiddenMat = new THREE.LineBasicMaterial({
        color: 0xf43f5e,
        transparent: true,
        opacity: 0.55,
        depthWrite: false,
      });
      customPinGroup.add(new THREE.LineLoop(hiddenGeo, hiddenMat));
    }
  }

  // Snapped nearest trail path (tightly draped per-vertex onto exact rendered terrain triangles)
  const trailOpt = report.nearest_trail_option;
  if (trailOpt?.trail_path_to_vp && trailOpt.trail_path_to_vp.length >= 2) {
    const rawPts = trailOpt.trail_path_to_vp.map(([lon, lat, elev]) => latLonElevToWorld(lat, lon, elev));
    const densePts = densifyPolylineOnTerrain(rawPts, 3.5, 64);
    if (densePts.length >= 2) {
      const casing = buildDrapedTrailRibbonMesh(densePts, 7.2, 0.55, 0x06101f, 0.78, 3);
      if (casing) customPinGroup.add(casing);
      const ribbon = buildDrapedTrailRibbonMesh(densePts, 4.8, 0.90, 0x34d399, 0.88, 4);
      if (ribbon) customPinGroup.add(ribbon);
    }
  }

  // Populate the Custom Tripod & Sightline Cross-Section Inspector Card
  inspectorCard.hidden = false;
  document.getElementById("inspector-title").textContent =
    `Clicked Vantage (${report.tripod_lat.toFixed(4)}, ${report.tripod_lon.toFixed(4)} • ${Math.round(report.tripod_elevation_ft).toLocaleString()} ft)`;

  const statusRow = document.getElementById("inspector-status-row");
  const faceText = wholeVis?.faceLabel || "Face";
  const visPct = wholeVis ? wholeVis.visiblePct : Math.round((report.sightline.visible_relief_fraction || 0) * 100);
  if (isClear) {
    statusRow.innerHTML = `
      <span class="los-pill-clear">✓ ${escapeHtml(faceText)} visible</span>
      <span><strong>${visPct}%</strong> of ${escapeHtml(report.target_name)} in view</span>
    `;
  } else {
    const obMi = report.obstruction_distance_miles ?? (report.sightline.distance_to_landmark_miles * 0.5).toFixed(2);
    statusRow.innerHTML = `
      <span class="los-pill-blocked">✕ Occluded by Ridge (+${Math.max(20, Math.round(report.max_obstruction_above_ray_ft))} ft at ${obMi} mi)</span>
      <span>${escapeHtml(faceText)} · ${report.sightline.distance_to_landmark_miles} mi</span>
    `;
  }

  document.getElementById("cross-section-dist-label").textContent =
    `${report.sightline.distance_to_landmark_miles} mi (${report.sightline.compass_direction})`;

  updateInspectorRockLightBadge(report, isClear);

  // Render 64-point SVG Sightline vs. Terrain Elevation Cross-Section Chart
  const svg = document.getElementById("cross-section-svg");
  const samples = report.sightline_profile || [];
  if (samples.length >= 2) {
    const w = 420;
    const h = 105;
    const padX = 8;
    const padY = 10;
    let minFt = Infinity;
    let maxFt = -Infinity;
    for (const s of samples) {
      minFt = Math.min(minFt, s.terrain_elevation_ft, s.sightline_elevation_ft);
      maxFt = Math.max(maxFt, s.terrain_elevation_ft, s.sightline_elevation_ft);
    }
    const spanFt = Math.max(maxFt - minFt, 200);
    const toX = (i) => padX + (i / (samples.length - 1)) * (w - 2 * padX);
    const toY = (ft) => h - padY - ((ft - minFt) / spanFt) * (h - 2 * padY);

    let areaPath = `M ${toX(0).toFixed(1)} ${(h - padY).toFixed(1)} `;
    let terrainLine = "";
    for (let i = 0; i < samples.length; i++) {
      const x = toX(i).toFixed(1);
      const y = toY(samples[i].terrain_elevation_ft).toFixed(1);
      areaPath += `L ${x} ${y} `;
      terrainLine += `${i === 0 ? "M" : "L"} ${x} ${y} `;
    }
    areaPath += `L ${toX(samples.length - 1).toFixed(1)} ${(h - padY).toFixed(1)} Z`;

    const rayX0 = toX(0).toFixed(1);
    const rayY0 = toY(samples[0].sightline_elevation_ft).toFixed(1);
    const rayX1 = toX(samples.length - 1).toFixed(1);
    const rayY1 = toY(samples[samples.length - 1].sightline_elevation_ft).toFixed(1);
    const rayStroke = isClear ? "#34d399" : "#fb7185";

    svg.innerHTML = `
      <defs>
        <linearGradient id="terrainGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#64748b" stop-opacity="0.65" />
          <stop offset="100%" stop-color="#0f172a" stop-opacity="0.9" />
        </linearGradient>
      </defs>
      <path d="${areaPath}" fill="url(#terrainGrad)" />
      <path d="${terrainLine}" fill="none" stroke="#94a3b8" stroke-width="2" />
      <line x1="${rayX0}" y1="${rayY0}" x2="${rayX1}" y2="${rayY1}" stroke="${rayStroke}" stroke-width="2.4" stroke-dasharray="5,3" />
      <circle cx="${rayX0}" cy="${rayY0}" r="4" fill="${rayStroke}" />
      <circle cx="${rayX1}" cy="${rayY1}" r="4.5" fill="#fbbf24" />
    `;
  }

  // Nearest Trailhead & Detected 360° Keyhole Light Notches
  const metaGrid = document.getElementById("inspector-meta-grid");
  const topNotch = report.light_notches?.[0];
  const notchStr = topNotch
    ? `Az ${topNotch.azimuth_deg.toFixed(1)}° (${topNotch.prominence_deg.toFixed(1)}° deep)`
    : "Open Alpine Horizon";

  if (trailOpt) {
    const hrs = Math.floor(trailOpt.hike_duration_to_vp_minutes / 60);
    const mins = trailOpt.hike_duration_to_vp_minutes % 60;
    const durStr = hrs > 0 ? `${hrs}h ${mins}m` : `${mins}m`;
    const depStr = trailOpt.schedules?.[0]?.recommended_trailhead_departure_local || "14:30";
    metaGrid.innerHTML = `
      <div class="metric-tile"><span class="metric-tile-label">Nearest Trailhead</span><strong class="metric-tile-val">${trailOpt.trailhead_name}</strong></div>
      <div class="metric-tile"><span class="metric-tile-label">Hike to Pin</span><strong class="metric-tile-val">${trailOpt.hike_distance_to_vp_miles} mi (${durStr})</strong></div>
      <div class="metric-tile"><span class="metric-tile-label">Gain · Off-Trail</span><strong class="metric-tile-val">+${Math.round(trailOpt.elevation_gain_to_vp_feet).toLocaleString()} ft · ${Math.round(report.off_trail_distance_ft)} ft</strong></div>
      <div class="metric-tile"><span class="metric-tile-label">Keyhole · Depart</span><strong class="metric-tile-val">${notchStr} · ${depStr}</strong></div>
    `;
  } else if (report._isComputingBackend) {
    metaGrid.innerHTML = `
      <div class="metric-tile"><span class="metric-tile-label">Tripod Elevation</span><strong class="metric-tile-val">${Math.round(report.tripod_elevation_ft).toLocaleString()} ft ASL</strong></div>
      <div class="metric-tile"><span class="metric-tile-label">360° Horizon &amp; Trail</span><strong class="metric-tile-val">Solving WASM route…</strong></div>
    `;
  } else {
    metaGrid.innerHTML = `
      <div class="metric-tile"><span class="metric-tile-label">Tripod Elevation</span><strong class="metric-tile-val">${Math.round(report.tripod_elevation_ft).toLocaleString()} ft ASL</strong></div>
      <div class="metric-tile"><span class="metric-tile-label">Best Keyhole Notch</span><strong class="metric-tile-val">${notchStr}</strong></div>
    `;
  }
}

// ============================================================================
// Unified 3D Cloud Extinction Voxel Sampler & Beer-Lambert Ray-Marcher
// ============================================================================
let activeCloudEllipsoids = [];
let activeCloudGaps = [];
let activeMeanCloudTau = 0.35;
let activeStratusBand = { baseLocalY: 40, topLocalY: 360, mistCov: 0.24, minElevM: 0, windEast: 0.88, windNorth: -0.46 };

function sampleBilinearSpatialCloud(eastM, northM) {
  const span = state.weatherReport?.spatial_cloud_field?.span_m || 18400.0;
  const u = Math.max(0.0, Math.min(0.999, eastM / span + 0.5));
  const v = Math.max(0.0, Math.min(0.999, northM / span + 0.5));
  const fx = u * 7.0;
  const fy = v * 7.0;
  const x0 = Math.min(6, Math.floor(fx));
  const y0 = Math.min(6, Math.floor(fy));
  const tx = fx - x0;
  const ty = fy - y0;

  const idx00 = (y0 * 8 + x0) * 4;
  const idx10 = (y0 * 8 + x0 + 1) * 4;
  const idx01 = ((y0 + 1) * 8 + x0) * 4;
  const idx11 = ((y0 + 1) * 8 + x0 + 1) * 4;

  const bilerpCh = (ch) => {
    const v00 = spatialCloudData[idx00 + ch];
    const v10 = spatialCloudData[idx10 + ch];
    const v01 = spatialCloudData[idx01 + ch];
    const v11 = spatialCloudData[idx11 + ch];
    return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
  };

  return {
    stratusCov: bilerpCh(0) / 255.0,
    fogTopM: (bilerpCh(1) / 255.0) * 2500.0,
    midHighCov: bilerpCh(2) / 255.0,
    tauNorm: bilerpCh(3) / 255.0,
  };
}

// Evaluates 3D optical extinction coefficient sigma_ext(x, y, z) in km^-1 across:
// 1. Topographically dammed 3D Marine Stratus / Valley Fog slab
// 2. Exact 3D Cumulus (850 hPa) & Altocumulus (700 hPa) volumetric billow ellipsoids
// 3. Carved 3D Crepuscular Cloud Gaps (where extinction drops to ~0 so sunbeams punch through)
function sample3DCloudExtinction(worldX, worldY, worldZ) {
  if (!state.showAtmosphere) return 0.0;
  const eastM = worldX;
  const northM = -worldZ;
  let sigmaKm = 0.0;

  // Check if (worldX, worldZ) lies inside any carved 3D crepuscular cloud gap fenestration
  let gapClearance = 0.0;
  for (let g = 0; g < activeCloudGaps.length; g++) {
    const gap = activeCloudGaps[g];
    const dGap = Math.hypot(worldX - gap.wx, worldZ - gap.wz);
    if (dGap < gap.radiusM) {
      const hole = 1.0 - Math.min(1.0, Math.max(0.0, (dGap - gap.radiusM * 0.35) / (gap.radiusM * 0.65)));
      gapClearance = Math.max(gapClearance, hole);
    }
  }

  // 1. Marine Stratus / Valley Inversion Slab (with 15m windward ridge damming)
  const sb = activeStratusBand;
  const sc = sampleBilinearSpatialCloud(eastM, northM);
  if (worldY >= sb.baseLocalY - 20 && worldY <= sb.topLocalY + 240) {
    let localTopY = Math.max(25, sc.fogTopM - sb.minElevM);
    let stratusDensity = Math.max(sb.mistCov * 0.65, sc.stratusCov, sc.tauNorm * 0.85);

    const upX = worldX - sb.windEast * 1100;
    const upZ = worldZ + sb.windNorth * 1100;
    const upTerrainY = sampleLocalTerrainY(upX, -upZ);
    if (upTerrainY > localTopY + 18) {
      const dam = Math.min(1.0, (upTerrainY - localTopY) / 140.0);
      stratusDensity *= 1.0 - 0.82 * dam;
      localTopY -= 55 * dam;
    }

    if (worldY <= localTopY + 120 && stratusDensity > 0.12) {
      const cellWave =
        0.5 +
        0.5 *
          Math.sin(worldX * 0.0014 + worldZ * 0.0011) *
          Math.cos(worldX * 0.0009 - worldZ * 0.0015);
      if (cellWave > 1.0 - stratusDensity) {
        sigmaKm += stratusDensity * (0.65 + 0.55 * cellWave) * 2.1;
      }
    }
  }

  // 2. Exact 3D Cumulus & Altocumulus Billow Ellipsoids in cloudClustersGroup
  for (let i = 0; i < activeCloudEllipsoids.length; i++) {
    const c = activeCloudEllipsoids[i];
    const dx = (worldX - c.x) / c.rx;
    const dy = (worldY - c.y) / c.ry;
    const dz = (worldZ - c.z) / c.rz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < 1.0) {
      const coreWeight = 1.0 - d2;
      sigmaKm += c.sigmaKm * coreWeight;
    }
  }

  return sigmaKm * (1.0 - gapClearance * 0.94);
}

// Integrates Beer-Lambert transmittance T = exp(-int sigma_ext ds) from a 3D point toward the Sun,
// and checks coaxial alignment with any 3D crepuscular cloud hole along CLOUD_SLANT_FACTOR = 1.65!
function integrateSolarCloudTransmittance(worldX, worldY, worldZ, sunDirWorld, checkTerrain = false) {
  if (!state.showAtmosphere) return 1.0;

  // Coaxial check: does the ray from (worldX, worldY, worldZ) pass up through any 3D crepuscular cloud hole?
  const horizLen = Math.max(0.01, Math.hypot(sunDirWorld.x, sunDirWorld.z));
  const cloudSlant = computeDynamicCloudSlant(sunDirWorld.y, horizLen);
  const ux = sunDirWorld.x / horizLen;
  const uz = sunDirWorld.z / horizLen;
  let maxGapPass = 0.0;
  for (let g = 0; g < activeCloudGaps.length; g++) {
    const gap = activeCloudGaps[g];
    if (worldY < gap.wy + 120) {
      const dy = Math.max(40.0, gap.wy - worldY);
      const hitX = worldX + ux * dy * cloudSlant;
      const hitZ = worldZ + uz * dy * cloudSlant;
      const dGap = Math.hypot(hitX - gap.wx, hitZ - gap.wz);
      if (dGap < gap.radiusM * 1.05) {
        const spot = 1.0 - Math.min(1.0, Math.max(0.0, (dGap - gap.radiusM * 0.25) / (gap.radiusM * 0.80)));
        maxGapPass = Math.max(maxGapPass, spot);
      }
    }
  }

  let tau = 0.0;
  const stepM = 240.0;
  const stepKm = stepM / 1000.0;
  const halfSpan = (state.terrainPatch?.span_m || 9200) * 0.485;

  for (let k = 1; k <= 12; k++) {
    const dist = k * stepM;
    const sx = worldX + sunDirWorld.x * dist;
    const sy = worldY + sunDirWorld.y * dist;
    const sz = worldZ + sunDirWorld.z * dist;

    if (checkTerrain && Math.abs(sx) <= halfSpan && Math.abs(sz) <= halfSpan) {
      const ty = sampleLocalTerrainY(sx, -sz);
      if (sy <= ty + 4.0) {
        return 0.04; // Occluded by uprange mountain peak!
      }
    }
    const sigma = sample3DCloudExtinction(sx, sy, sz);
    tau += sigma * stepKm;
    if (tau > 3.6) break;
  }

  // Also include local 12-level vertical optical depth when below the main cloud deck
  if (worldY < 720) {
    const hitX = worldX + ux * Math.max(60, 640 - worldY) * cloudSlant;
    const hitZ = worldZ + uz * Math.max(60, 640 - worldY) * cloudSlant;
    const scHit = sampleBilinearSpatialCloud(hitX, -hitZ);
    tau = Math.max(tau, scHit.tauNorm * 4.2 * (1.0 - maxGapPass * 0.92));
  }

  const beerTrans = Math.exp(-tau * 0.82);
  const blended = beerTrans * (1.0 - maxGapPass) + 0.96 * maxGapPass;
  return Math.max(0.04, Math.min(1.0, blended));
}

// ============================================================================
// Valley-Wide 3D Solar Light Field (Full-View Terrain + 3D Cloud Beer-Lambert Lattice)
// ============================================================================
// ============================================================================
// Persistent GPU Vertex-Shader Raymarched Valley Light-Field & Monolith Grazing Sunbeams
// Eliminates thousands of per-frame CPU raymarch steps & BufferGeometry GC churn!
// ============================================================================
const GPU_VALLEY_LIGHT_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uHeightTex;
  uniform sampler2D uCloudShadowTex;
  uniform float uGridSize;
  uniform float uSpanM;
  uniform float uMinZ;
  uniform float uCloudDomainM;
  uniform float uUseFluidShadows;
  uniform vec3 uSunDirWorld;
  uniform vec3 uBaseColor;
  uniform vec3 uGrazeColor;
  uniform float uIsOvercast;
  ${CORRIDOR_LUT_GLSL1}

  varying vec4 vColor;

  float sampleLocalY(vec2 xz, out bool inside) {
    float halfSpan = uSpanM * 0.5;
    vec2 uv = vec2((xz.x + halfSpan) / uSpanM, (-xz.y + halfSpan) / uSpanM);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
      inside = false;
      return 0.0;
    }
    inside = true;
    float n = max(uGridSize, 240.0);
    vec2 tcUv = uv * ((n - 1.0) / n) + vec2(0.5 / n);
    return texture2D(uHeightTex, tcUv).r - uMinZ;
  }

  void main() {
    // position.x = latFrac (-0.94..+0.94), position.y = dFrac (-0.94..+0.94), position.z = role (0..6)
    float latFrac = position.x;
    float dFrac = position.y;
    float role = position.z;

    vec3 sunDirN = normalize(uSunDirWorld + vec3(0.0, 1e-5, 0.0));
    vec3 propDir = -sunDirN;
    vec3 propHoriz = normalize(vec3(propDir.x, 0.0, propDir.z) + vec3(1e-5, 0.0, 0.0));
    vec3 rightVec = normalize(vec3(-propHoriz.z, 0.0, propHoriz.x));
    float horizMag = max(0.05, length(sunDirN.xz));
    float tanEl = clamp(sunDirN.y / horizMag, -0.05, 1.8);

    float halfSpan = uSpanM * 0.48;
    float latOff = latFrac * halfSpan;
    float stepD = (halfSpan * 1.90) / 50.0;
    float d = dFrac * halfSpan;

    vec3 laneCenter = rightVec * latOff;
    bool inC = false, inM1 = false, inP1 = false, inP2 = false;
    vec3 pC  = laneCenter + propHoriz * d;
    vec3 pM1 = laneCenter + propHoriz * (d - stepD);
    vec3 pP1 = laneCenter + propHoriz * (d + stepD);
    vec3 pP2 = laneCenter + propHoriz * (d + 2.0 * stepD);

    float yC  = sampleLocalY(pC.xz, inC);
    float yM1 = sampleLocalY(pM1.xz, inM1);
    float yP1 = sampleLocalY(pP1.xz, inP1);
    float yP2 = sampleLocalY(pP2.xz, inP2);

    // Height relative to the grazing solar plane (a true shadow-casting ridge crest is a local max)
    float rC  = yC  + d * tanEl;
    float rM1 = yM1 + (d - stepD) * tanEl;
    float rP1 = yP1 + (d + stepD) * tanEl;
    float rP2 = yP2 + (d + 2.0 * stepD) * tanEl;

    bool isCrest = inC && inP1 && (rC > rM1) && (rC > rP1 + 6.0) && (!inP2 || rC > rP2 + 12.0) && ((yC - yP1) > 12.0);
    if (!isCrest) {
      vColor = vec4(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    // Verify this ridge crest itself actually receives direct sunlight (not buried in a taller peak's shadow)
    vec3 crestOrigin = vec3(pC.x, yC + 4.5, pC.z);
    float upMaxDist = min(uSpanM * 0.38, 9000.0);
    float upStep = upMaxDist / 10.0;
    for (int uIdx = 1; uIdx <= 10; uIdx++) {
      float ud = float(uIdx) * upStep;
      vec2 uxz = crestOrigin.xz - propHoriz.xz * ud;
      bool inU = false;
      float gyU = sampleLocalY(uxz, inU);
      if (!inU) break;
      float rayYU = crestOrigin.y + ud * tanEl - (ud * ud) / 14698000.0;
      if (gyU > rayYU + 5.0) {
        vColor = vec4(0.0);
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
    }

    vec2 crestEN = vec2(pC.x, -pC.z);
    float zCrestAsl = yC + 5.0 + uMinZ;
    float rawCt = 1.0;
    if (uUseFluidShadows > 0.5) {
      vec2 shadowUv = fract(crestEN / max(uCloudDomainM, 1000.0) + 0.5);
      rawCt = texture2D(uCloudShadowTex, shadowUv).r;
    }
    if (uHasCorridorHorizon > 0.5 || uUseCorridorAtmo > 0.5) {
      float sunAzDeg = mod(degrees(atan(sunDirN.x, -sunDirN.z)) + 360.0, 360.0);
      float sunElDeg = degrees(asin(clamp(sunDirN.y, -1.0, 1.0)));
      vec4 corr = sampleCorridorLut(sunAzDeg, zCrestAsl);
      if (uHasCorridorHorizon > 0.5) {
        float farH = decodeCorridorHorizonDeg(corr.a);
        rawCt *= smoothstep(farH - 0.28, farH + 0.28, sunElDeg);
      }
      if (uUseCorridorAtmo > 0.5 && uUseFluidShadows > 0.5) {
        vec3 cMod = computeCorridorAtmoModulation(corr.rgb, zCrestAsl);
        rawCt *= clamp(dot(cMod, vec3(0.55, 0.33, 0.12)), 0.0, 1.15);
      }
    }
    float cloudTrans = uIsOvercast > 0.5 ? rawCt : (0.30 + 0.70 * rawCt);
    if (uIsOvercast > 0.5 && rawCt < 0.14) {
      vColor = vec4(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    // March 24 steps leeward until the shadow-boundary ray hits the opposite hillside or valley floor
    float maxRayDist = clamp(uSpanM * 0.32, 3600.0, 10500.0);
    float marchStep = maxRayDist / 24.0;
    vec3 endPos = vec3(
      crestOrigin.x + propHoriz.x * maxRayDist,
      crestOrigin.y - maxRayDist * tanEl,
      crestOrigin.z + propHoriz.z * maxRayDist
    );
    float endDist = maxRayDist;
    for (int m = 1; m <= 24; m++) {
      float md = float(m) * marchStep;
      vec2 mxz = crestOrigin.xz + propHoriz.xz * md;
      float my = crestOrigin.y - md * tanEl;
      bool inM = false;
      float gy = sampleLocalY(mxz, inM);
      if (!inM) {
        endPos = vec3(mxz.x, my, mxz.y);
        endDist = md;
        break;
      }
      if (my <= gy + 2.5) {
        endPos = vec3(mxz.x, gy + 2.5, mxz.y);
        endDist = md;
        break;
      }
    }

    // Skip trivial ultra-short rays that immediately hit flat ground right next to the crest
    if (endDist < stepD * 0.6) {
      vColor = vec4(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    float ribbonH = clamp(uSpanM * 0.0042, 56.0, 125.0);
    vec3 worldPt = crestOrigin;
    vec3 col = uGrazeColor;
    float alpha = 0.0;

    if (role < 0.5) {
      // 0: Subtle sunward feeder start
      worldPt = vec3(
        crestOrigin.x - propHoriz.x * (maxRayDist * 0.18),
        crestOrigin.y + (maxRayDist * 0.18) * tanEl,
        crestOrigin.z - propHoriz.z * (maxRayDist * 0.18)
      );
      col = uBaseColor;
      alpha = 0.02 * cloudTrans;
    } else if (role < 1.5) {
      // 1: Sunlit ridge crest origin (crisp grazing line)
      worldPt = crestOrigin;
      col = uGrazeColor;
      alpha = 0.42 * cloudTrans;
    } else if (role < 2.5) {
      // 2: Leeward shadow-landing terminator point (line)
      worldPt = endPos;
      col = uGrazeColor;
      alpha = 0.28 * (1.0 - endDist / (maxRayDist * 1.45)) * cloudTrans;
    } else if (role < 3.5) {
      // 3: Vertical shadow-boundary sheet bottom-crest
      worldPt = crestOrigin;
      col = uGrazeColor;
      alpha = 0.095 * cloudTrans;
    } else if (role < 4.5) {
      // 4: Vertical shadow-boundary sheet bottom-leeward
      worldPt = endPos;
      col = uGrazeColor;
      alpha = 0.055 * cloudTrans;
    } else if (role < 5.5) {
      // 5: Sheet top-leeward
      worldPt = endPos + vec3(0.0, ribbonH * 0.45, 0.0);
      col = uBaseColor;
      alpha = 0.010 * cloudTrans;
    } else {
      // 6: Sheet top-crest
      worldPt = crestOrigin + vec3(0.0, ribbonH, 0.0);
      col = uBaseColor;
      alpha = 0.015 * cloudTrans;
    }

    vColor = vec4(col * alpha, alpha);
    gl_Position = projectionMatrix * viewMatrix * vec4(worldPt, 1.0);
  }
`;

const GPU_OVERLAY_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  varying vec4 vColor;
  void main() {
    if (vColor.a <= 0.001) discard;
    gl_FragColor = vec4(vColor.rgb, 1.0);
  }
`;

const GPU_MONOLITH_GRAZING_VERTEX_SHADER = /* glsl */ `
  uniform sampler2D uHeightTex;
  uniform sampler2D uCloudShadowTex;
  uniform float uGridSize;
  uniform float uSpanM;
  uniform float uMinZ;
  uniform float uCloudDomainM;
  uniform float uUseFluidShadows;
  uniform vec3 uSunDirWorld;
  uniform vec3 uTargetWorld;
  uniform vec3 uBeamColor;
  uniform vec3 uEdgeColor;
  uniform float uIsOvercast;
  ${CORRIDOR_LUT_GLSL1}

  varying vec4 vColor;

  float sampleLocalY(vec2 xz, out bool inside) {
    float halfSpan = uSpanM * 0.5;
    vec2 uv = vec2((xz.x + halfSpan) / uSpanM, (-xz.y + halfSpan) / uSpanM);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
      inside = false;
      return 0.0;
    }
    inside = true;
    float n = max(uGridSize, 240.0);
    vec2 tcUv = uv * ((n - 1.0) / n) + vec2(0.5 / n);
    return texture2D(uHeightTex, tcUv).r - uMinZ;
  }

  void solveSlice(float latOff, out vec3 grazeOrigin, out vec3 leewardEnd, out float cloudTrans) {
    vec3 propDir = normalize(-uSunDirWorld);
    vec3 rightVec = normalize(vec3(-uSunDirWorld.z, 0.0, uSunDirWorld.x) + vec3(1e-5, 0.0, 0.0));
    vec3 sliceBase = uTargetWorld + rightVec * latOff;
    float bestScore = -1e9;
    vec3 crestPt = sliceBase;

    for (int i = -16; i <= 16; i++) {
      float d = float(i) * 40.0;
      vec3 sp = sliceBase + propDir * d;
      bool inS = false;
      float ty = sampleLocalY(sp.xz, inS);
      if (inS) {
        float rel = ty - d * propDir.y;
        if (rel > bestScore) {
          bestScore = rel;
          crestPt = vec3(sp.x, ty, sp.z);
        }
      }
    }

    grazeOrigin = crestPt + vec3(0.0, 7.0, 0.0);
    leewardEnd = grazeOrigin + propDir * 4200.0;
    for (int m = 1; m <= 35; m++) {
      float md = float(m) * 120.0;
      vec3 mp = grazeOrigin + propDir * md;
      bool inM = false;
      float gy = sampleLocalY(mp.xz, inM);
      if (!inM) {
        leewardEnd = mp;
        break;
      }
      if (mp.y <= gy + 2.5) {
        leewardEnd = vec3(mp.x, gy + 3.0, mp.z);
        break;
      }
    }

    cloudTrans = 1.0;
    if (uUseFluidShadows > 0.5) {
      vec2 en = vec2(grazeOrigin.x, -grazeOrigin.z);
      vec2 suv = fract(en / max(uCloudDomainM, 1000.0) + 0.5);
      cloudTrans = texture2D(uCloudShadowTex, suv).r;
    }
    if (uHasCorridorHorizon > 0.5 || uUseCorridorAtmo > 0.5) {
      float zGrazeAsl = grazeOrigin.y + uMinZ;
      float sunAzDeg = mod(degrees(atan(uSunDirWorld.x, -uSunDirWorld.z)) + 360.0, 360.0);
      float sunElDeg = degrees(asin(clamp(uSunDirWorld.y, -1.0, 1.0)));
      vec4 corr = sampleCorridorLut(sunAzDeg, zGrazeAsl);
      if (uHasCorridorHorizon > 0.5) {
        float farH = decodeCorridorHorizonDeg(corr.a);
        cloudTrans *= smoothstep(farH - 0.28, farH + 0.28, sunElDeg);
      }
      if (uUseCorridorAtmo > 0.5 && uUseFluidShadows > 0.5) {
        vec3 cMod = computeCorridorAtmoModulation(corr.rgb, zGrazeAsl);
        cloudTrans *= clamp(dot(cMod, vec3(0.55, 0.33, 0.12)), 0.0, 1.15);
      }
    }
  }

  void main() {
    // position.x = sliceLatOff, position.y = role, position.z = auxParam
    float latOff = position.x;
    float role = position.y;
    float aux = position.z;

    vec3 crest, leeEnd;
    float rawCt;
    solveSlice(latOff, crest, leeEnd, rawCt);
    float ct = uIsOvercast > 0.5 ? rawCt : (0.25 + 0.75 * rawCt);

    vec3 worldPt = crest;
    vec3 col = uBeamColor;
    float alpha = 0.0;

    if (role < 0.5) {
      // 0: Edge line start (crest)
      worldPt = crest;
      col = aux > 0.5 ? uEdgeColor : uBeamColor;
      alpha = (aux > 0.5 ? 0.52 : 0.28) * ct;
    } else if (role < 1.5) {
      // 1: Edge line end (leewardEnd)
      worldPt = leeEnd;
      col = aux > 0.5 ? uEdgeColor : uBeamColor;
      alpha = (aux > 0.5 ? 0.44 : 0.22) * ct;
    } else if (role < 2.5) {
      // 2: Silhouette rim vertex
      worldPt = crest;
      col = vec3(0.984, 0.749, 0.141);
      alpha = 0.65;
    } else if (role < 3.5) {
      // 3: Ground terminator vertex
      worldPt = leeEnd;
      col = vec3(0.961, 0.620, 0.043);
      alpha = 0.58;
    } else if (role < 4.5) {
      // 4: 34km Sunward feeder shaft start (subtle so rays don't white-out the low sun)
      worldPt = crest + normalize(uSunDirWorld) * 34000.0;
      col = uBeamColor;
      alpha = 0.055 * ct;
    } else if (role < 5.5) {
      // 5: Vertical curtain bottom (crest or leeEnd via aux: 0=crest, 1=leeEnd)
      worldPt = aux < 0.5 ? crest : leeEnd;
      col = uEdgeColor;
      alpha = 0.08 * ct;
    } else if (role < 6.5) {
      // 6: Vertical curtain top (aux: 0=crest+85m, 1=leeEnd+46m)
      worldPt = (aux < 0.5 ? crest + vec3(0.0, 85.0, 0.0) : leeEnd + vec3(0.0, 46.0, 0.0));
      col = uBeamColor;
      alpha = 0.015 * ct;
    } else {
      // 7: Ribbon sheet vertex (aux: 0=crest, 1=leeEnd)
      worldPt = aux < 0.5 ? crest : leeEnd;
      col = uBeamColor;
      alpha = (aux < 0.5 ? 0.11 : 0.065) * ct;
    }

    vColor = vec4(col * alpha, alpha);
    gl_Position = projectionMatrix * viewMatrix * vec4(worldPt, 1.0);
  }
`;

let gpuValleyLightMat = null;
let gpuValleyPersistentGroup = null;
let gpuValleyGapsGroup = null;
let _lastValleyGapsKey = "";

let gpuMonolithGrazingMat = null;
let gpuMonolithPersistentGroup = null;
let sunBeamsDynamicExtrasGroup = null;
let _lastSunBeamsExtrasKey = "";

function ensureGpuValleyLightField() {
  if (gpuValleyPersistentGroup) return;
  gpuValleyPersistentGroup = new THREE.Group();
  gpuValleyGapsGroup = new THREE.Group();
  lightFieldGroup.add(gpuValleyPersistentGroup);
  lightFieldGroup.add(gpuValleyGapsGroup);

  gpuValleyLightMat = new THREE.ShaderMaterial({
    vertexShader: GPU_VALLEY_LIGHT_VERTEX_SHADER,
    fragmentShader: GPU_OVERLAY_FRAGMENT_SHADER,
    uniforms: {
      uHeightTex: { value: terrainShaderMaterial?.uniforms?.uHeightTex?.value || dummyWhiteTex },
      uCloudShadowTex: { value: volumetricEngine.getShadowMapTexture() },
      uGridSize: { value: state.terrainPatch?.grid_size || 600 },
      uSpanM: { value: state.terrainPatch?.span_m || 9200 },
      uMinZ: { value: state.terrainPatch?.min_elevation_m || 0 },
      uCloudDomainM: { value: volumetricEngine.telemetry.domainXyM || 18000 },
      uUseFluidShadows: { value: 1.0 },
      uSunDirWorld: { value: new THREE.Vector3(-0.85, 0.15, 0.2).normalize() },
      uBaseColor: { value: new THREE.Color(0.99, 0.76, 0.30) },
      uGrazeColor: { value: new THREE.Color(1.0, 0.80, 0.32) },
      uIsOvercast: { value: 0.0 },
      ...volumetricEngine.getCorridorUniforms(),
    },
    transparent: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const lineVerts = [];
  const quadVerts = [];
  // Dense 57 x 49 full-park shadow-casting ray lattice covering every ridge, peak, and canyon wall
  for (let lane = -28; lane <= 28; lane++) {
    const latFrac = (lane / 28.0) * 0.94;
    for (let s = 1; s <= 49; s++) {
      const dFrac = -0.95 + (s / 50.0) * 1.90;
      // Feeder line (0 -> 1) + Leeward shadow-boundary ray line (1 -> 2)
      lineVerts.push(latFrac, dFrac, 0, latFrac, dFrac, 1);
      lineVerts.push(latFrac, dFrac, 1, latFrac, dFrac, 2);
      // Vertical sunlit-air / shadow-boundary curtain quad (3, 4, 5) + (3, 5, 6)
      quadVerts.push(
        latFrac, dFrac, 3,
        latFrac, dFrac, 4,
        latFrac, dFrac, 5,
        latFrac, dFrac, 3,
        latFrac, dFrac, 5,
        latFrac, dFrac, 6
      );
    }
  }

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(lineVerts, 3));
  const lineMesh = new THREE.LineSegments(lineGeo, gpuValleyLightMat);
  lineMesh.frustumCulled = false;
  gpuValleyPersistentGroup.add(lineMesh);

  const quadGeo = new THREE.BufferGeometry();
  quadGeo.setAttribute("position", new THREE.Float32BufferAttribute(quadVerts, 3));
  const quadMesh = new THREE.Mesh(quadGeo, gpuValleyLightMat);
  quadMesh.frustumCulled = false;
  gpuValleyPersistentGroup.add(quadMesh);
}

function ensureGpuMonolithGrazing() {
  if (gpuMonolithPersistentGroup) return;
  gpuMonolithPersistentGroup = new THREE.Group();
  sunBeamsDynamicExtrasGroup = new THREE.Group();
  sunBeamsGroup.add(gpuMonolithPersistentGroup);
  sunBeamsGroup.add(sunBeamsDynamicExtrasGroup);

  gpuMonolithGrazingMat = new THREE.ShaderMaterial({
    vertexShader: GPU_MONOLITH_GRAZING_VERTEX_SHADER,
    fragmentShader: GPU_OVERLAY_FRAGMENT_SHADER,
    uniforms: {
      uHeightTex: { value: terrainShaderMaterial?.uniforms?.uHeightTex?.value || dummyWhiteTex },
      uCloudShadowTex: { value: volumetricEngine.getShadowMapTexture() },
      uGridSize: { value: state.terrainPatch?.grid_size || 600 },
      uSpanM: { value: state.terrainPatch?.span_m || 9200 },
      uMinZ: { value: state.terrainPatch?.min_elevation_m || 0 },
      uCloudDomainM: { value: volumetricEngine.telemetry.domainXyM || 18000 },
      uUseFluidShadows: { value: 1.0 },
      uSunDirWorld: { value: new THREE.Vector3(-0.85, 0.15, 0.2).normalize() },
      uTargetWorld: { value: new THREE.Vector3(0, 400, 0) },
      uBeamColor: { value: new THREE.Color(0xfbbf24) },
      uEdgeColor: { value: new THREE.Color(0xf59e0b) },
      uIsOvercast: { value: 0.0 },
      ...volumetricEngine.getCorridorUniforms(),
    },
    transparent: true,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });

  const slices = [];
  for (let s = -1260; s <= 1260; s += 70) slices.push(s);

  const lineVerts = [];
  const quadVerts = [];
  slices.forEach((latOff, idx) => {
    const isCenterOrFlank = idx % 2 === 0 || Math.abs(latOff) <= 280 ? 1 : 0;
    // Sharp post-occlusion edge line
    lineVerts.push(latOff, 0, isCenterOrFlank, latOff, 1, isCenterOrFlank);
    // 34 km sunward shaft every 3rd slice
    if (idx % 3 === 0) {
      lineVerts.push(latOff, 4, 0, latOff, 0, 1);
    }
    // Vertical sunlit curtain every 2nd slice
    if (idx % 2 === 0) {
      quadVerts.push(
        latOff, 5, 0,
        latOff, 5, 1,
        latOff, 6, 1,
        latOff, 5, 0,
        latOff, 6, 1,
        latOff, 6, 0
      );
    }
    // Continuous inter-slice ribbon sheet + silhouette rim + ground shadow terminator
    if (idx > 0) {
      const prevOff = slices[idx - 1];
      lineVerts.push(prevOff, 2, 0, latOff, 2, 0);
      lineVerts.push(prevOff, 3, 0, latOff, 3, 0);
      quadVerts.push(
        prevOff, 7, 0,
        latOff, 7, 0,
        latOff, 7, 1,
        prevOff, 7, 0,
        latOff, 7, 1,
        prevOff, 7, 1
      );
    }
  });

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.Float32BufferAttribute(lineVerts, 3));
  const lineMesh = new THREE.LineSegments(lineGeo, gpuMonolithGrazingMat);
  lineMesh.frustumCulled = false;
  gpuMonolithPersistentGroup.add(lineMesh);

  const quadGeo = new THREE.BufferGeometry();
  quadGeo.setAttribute("position", new THREE.Float32BufferAttribute(quadVerts, 3));
  const quadMesh = new THREE.Mesh(quadGeo, gpuMonolithGrazingMat);
  quadMesh.frustumCulled = false;
  gpuMonolithPersistentGroup.add(quadMesh);
}

let isScrubbingTime = false;
let corridorGatesSubGroup = null;
let nightAstroSubGroup = null;
let _cachedCorridorGates = null;
let _lastCorridorGatesStaticKey = "";
let _lastNightAstroStaticKey = "";

function syncGpuLightOverlaysDem(heightTex, gridSize, spanM, minZ) {
  if (gpuValleyLightMat) {
    gpuValleyLightMat.uniforms.uHeightTex.value = heightTex;
    gpuValleyLightMat.uniforms.uGridSize.value = gridSize;
    gpuValleyLightMat.uniforms.uSpanM.value = spanM;
    gpuValleyLightMat.uniforms.uMinZ.value = minZ;
  }
  if (gpuMonolithGrazingMat) {
    gpuMonolithGrazingMat.uniforms.uHeightTex.value = heightTex;
    gpuMonolithGrazingMat.uniforms.uGridSize.value = gridSize;
    gpuMonolithGrazingMat.uniforms.uSpanM.value = spanM;
    gpuMonolithGrazingMat.uniforms.uMinZ.value = minZ;
  }
  _lastValleyGapsKey = "";
  _lastSunBeamsExtrasKey = "";
  _lastCorridorGatesStaticKey = "";
  _lastNightAstroStaticKey = "";
  _cachedSubjectMassifKey = "";
  _cachedSubjectMassif = null;
}

function updateValleyLightField(sunDirWorld, elevationDeg) {
  const inMapView = state.cameraMode === "orbit" || state.cameraMode === "map2d";
  if (!state.terrainPatch || !state.showLightField || !inMapView || elevationDeg <= -2.5) {
    lightFieldGroup.visible = false;
    return;
  }
  lightFieldGroup.visible = true;
  ensureGpuValleyLightField();

  const isOvercastWithGaps = state.showAtmosphere && activeMeanCloudTau >= 1.35;
  const isBlueHour = elevationDeg < 1.2;
  const isGolden = elevationDeg <= 13.0;

  // Update GPU Valley Light-Field uniforms in O(1) (0.002 ms CPU, zero geometry rebuild!)
  const u = gpuValleyLightMat.uniforms;
  if (terrainShaderMaterial?.uniforms?.uHeightTex?.value) {
    u.uHeightTex.value = terrainShaderMaterial.uniforms.uHeightTex.value;
  }
  u.uGridSize.value = state.terrainPatch.grid_size;
  u.uSpanM.value = state.terrainPatch.span_m;
  u.uMinZ.value = state.terrainPatch.min_elevation_m;
  u.uCloudDomainM.value = volumetricEngine.telemetry.domainXyM || 18000.0;
  u.uUseFluidShadows.value = state.showAtmosphere ? 1.0 : 0.0;
  u.uSunDirWorld.value.copy(sunDirWorld);
  u.uBaseColor.value.setRGB(
    isBlueHour ? 0.56 : isGolden ? 0.99 : 0.98,
    isBlueHour ? 0.74 : isGolden ? 0.76 : 0.93,
    isBlueHour ? 0.98 : isGolden ? 0.30 : 0.68
  );
  u.uGrazeColor.value.setRGB(
    isBlueHour ? 0.96 : 1.0,
    isBlueHour ? 0.58 : 0.80,
    isBlueHour ? 0.36 : 0.32
  );
  u.uIsOvercast.value = isOvercastWithGaps ? 1.0 : 0.0;

  // Keep discrete synthetic Cloud-Break cones disabled — real shadows & terrain ray casting speak for themselves
  if (gpuValleyGapsGroup) {
    gpuValleyGapsGroup.visible = false;
    if (gpuValleyGapsGroup.children.length > 0) {
      activeGodRayMaterials = [];
      disposeObjectTree(gpuValleyGapsGroup);
    }
  }
}

// ============================================================================
// Interpolate Solar Position & Update Volumetric Sun-Ray Shafts + Sky Glow
// ============================================================================
function getSolarAnglesAtMinutes(localMinutes) {
  const mNorm = ((localMinutes % 1440) + 1440) % 1440;
  const track = state.shootReport?.daily_solar_track;
  if (!track || track.length === 0) {
    return { azimuthDeg: 259.1, elevationDeg: 0.1 };
  }
  const first = track[0];
  const last = track[track.length - 1];
  if (mNorm <= first[0] || mNorm >= last[0]) {
    // Smooth nocturnal wrap across local midnight between track[last] and track[0]
    const gapTotal = Math.max(1.0, (1440 - last[0]) + first[0]);
    const elapsed = mNorm >= last[0] ? (mNorm - last[0]) : ((1440 - last[0]) + mNorm);
    const t = Math.max(0, Math.min(1, elapsed / gapTotal));
    let dAz = first[1] - last[1];
    if (dAz < -180) dAz += 360;
    if (dAz > 180) dAz -= 360;
    const az = (((last[1] + t * dAz) % 360) + 360) % 360;
    const baseEl = last[2] + t * (first[2] - last[2]);
    const nightDip = Math.sin(t * Math.PI) * 26.0;
    return {
      azimuthDeg: az,
      elevationDeg: Math.min(baseEl, -4.0) - nightDip,
    };
  }
  for (let i = 0; i < track.length - 1; i++) {
    const [m0, az0, el0] = track[i];
    const [m1, az1, el1] = track[i + 1];
    if (mNorm >= m0 && mNorm <= m1) {
      const t = (mNorm - m0) / Math.max(m1 - m0, 1e-5);
      return {
        azimuthDeg: az0 + t * (az1 - az0),
        elevationDeg: el0 + t * (el1 - el0),
      };
    }
  }
  return { azimuthDeg: 259.1, elevationDeg: 0.1 };
}

let _lastSpatialCloudKey = null;

function update3DPositionalClouds(sunDirWorld, elevationDeg, minElevM, fogBaseM, fogTopM, mistCov) {
  const wr = state.weatherReport;
  const scf = wr?.spatial_cloud_field;
  const windFromDeg = scf?.wind_dir_deg ?? 295.0;
  const windToRad = ((windFromDeg + 180.0) * Math.PI) / 180.0;
  const windEast = Math.sin(windToRad);
  const windNorth = Math.cos(windToRad);

  activeWindDirENU.set(windEast, windNorth);
  const slabTopM = Math.max(fogBaseM + 90.0, fogTopM + 35.0);
  activeFogTopLocalY = Math.max(30.0, fogTopM - minElevM);

  activeMeanCloudTau = scf?.mean_optical_depth_tau ?? 0.35;
  const rawGaps = scf?.crepuscular_gaps || [];
  const cumBaseAglM = minElevM < 200 ? 640 : 580;

  activeCloudGaps = rawGaps.slice(0, 6).map((g) => ({
    eastM: g.east_m,
    northM: g.north_m,
    wx: g.east_m,
    wz: -g.north_m,
    wy: cumBaseAglM,
    elevM: minElevM + cumBaseAglM,
    radiusM: g.radius_m || 950,
    tau: g.optical_depth_tau ?? 0.6,
    transmittancePct: g.transmittance_pct ?? 68,
  }));

  activeStratusBand = {
    baseLocalY: Math.max(10.0, fogBaseM - minElevM),
    topLocalY: Math.max(30.0, slabTopM - minElevM),
    mistCov,
    minElevM,
    windEast,
    windNorth,
  };

  if (terrainShaderMaterial) {
    const u = terrainShaderMaterial.uniforms;
    u.uWindDirENU.value.set(windEast, windNorth);
    u.uSpatialSpanM.value = scf?.span_m || 18400.0;
    u.uMeanCloudTau.value = activeMeanCloudTau;
    u.uNumCloudGaps.value = activeCloudGaps.length;
    u.uUseFluidShadows.value = state.showAtmosphere ? 1.0 : 0.0;
    u.uCloudDomainM.value = volumetricEngine.telemetry.domainXyM || 18000.0;
    if (u.uCloudGaps?.value) {
      for (let i = 0; i < 6; i++) {
        if (i < activeCloudGaps.length) {
          const g = activeCloudGaps[i];
          u.uCloudGaps.value[i].set(g.eastM, g.northM, g.elevM, g.radiusM);
        } else {
          u.uCloudGaps.value[i].set(0, 0, 600, 0);
        }
      }
    }
  }

  // Update 8x8 Sounding Texture used by optional analytical light-field diagnostics
  const cloudKey = scf
    ? `${wr.date}_${wr.phase}_${scf.cells?.length}_${scf.cells?.[0]?.stratus_pct}_${scf.mean_optical_depth_tau}_${minElevM.toFixed(0)}`
    : `fallback_${minElevM.toFixed(0)}`;

  if (cloudKey !== _lastSpatialCloudKey) {
    _lastSpatialCloudKey = cloudKey;
    activeCloudEllipsoids = [];
    if (scf?.cells && scf.cells.length === 64) {
      for (let i = 0; i < 64; i++) {
        const c = scf.cells[i];
        const midHigh = Math.max(
          c.cumulus_pct || 0,
          (c.altocumulus_pct || 0) * 0.85,
          (c.cirrus_pct || 0) * 0.45
        );
        const cellTau = c.optical_depth_tau ?? ((c.stratus_pct || 0) * 0.032 + midHigh * 0.024);
        spatialCloudData[i * 4 + 0] = Math.min(255, Math.max(0, Math.round(((c.stratus_pct || 0) / 100) * 255)));
        spatialCloudData[i * 4 + 1] = Math.min(255, Math.max(1, Math.round(((c.fog_top_m || 380) / 2500) * 255)));
        spatialCloudData[i * 4 + 2] = Math.min(255, Math.max(0, Math.round((midHigh / 100) * 255)));
        spatialCloudData[i * 4 + 3] = Math.min(255, Math.max(0, Math.round((Math.min(6.5, cellTau) / 6.5) * 255)));
      }
      spatialCloudTex.needsUpdate = true;
    }
  }
}

let _activeCorridorLutSector = null;
let _lastSyncedFluidMinutes = -999;

function sampleHourlyMetAtMinutes(minutes) {
  const wr = state.weatherReport;
  const timeline = wr?.hourly_timeline;
  if (!wr || !Array.isArray(timeline) || timeline.length < 2) return null;

  const clampedMin = Math.max(0, Math.min(1439, minutes));
  const fHour = (clampedMin - 30) / 60.0;
  const idx0 = Math.max(0, Math.min(timeline.length - 1, Math.floor(fHour)));
  const idx1 = Math.max(0, Math.min(timeline.length - 1, idx0 + 1));
  const alpha = idx0 === idx1 ? 0.0 : Math.max(0.0, Math.min(1.0, fHour - idx0));
  const row0 = timeline[idx0];
  const row1 = timeline[idx1];
  const pickRow = alpha < 0.5 ? row0 : row1;
  const lerpNum = (a, b, fallback = 0) => {
    const va = typeof a === "number" ? a : fallback;
    const vb = typeof b === "number" ? b : va;
    return va + (vb - va) * alpha;
  };
  return {
    expBeamPct: Math.round(lerpNum(row0.expected_transmittance_pct, row1.expected_transmittance_pct, wr.ray_transmittance_pct ?? 50)),
    directBeamPct: Math.round(lerpNum(row0.direct_beam_pct, row1.direct_beam_pct, wr.direct_beam_probability_pct ?? 50)),
    p10Pct: Math.round(lerpNum(row0.p10_pct, row1.p10_pct, wr.transmittance_p10_pct ?? 0)),
    p50Pct: Math.round(lerpNum(row0.p50_pct, row1.p50_pct, wr.transmittance_p50_pct ?? 50)),
    p90Pct: Math.round(lerpNum(row0.p90_pct, row1.p90_pct, wr.transmittance_p90_pct ?? 80)),
    kelvin: Math.round(lerpNum(row0.kelvin, row1.kelvin, wr.color_temperature_kelvin ?? 2400)),
    canvasGlow: Math.round(lerpNum(row0.canvas_glow_score, row1.canvas_glow_score, wr.canvas_score ?? 50)),
    fogTopFt: Math.round(lerpNum(row0.fog_top_ft, row1.fog_top_ft, wr.fog_top_ft ?? 1250)),
    cloudLowPct: Math.round(lerpNum(row0.cloud_low_pct, row1.cloud_low_pct, wr.cloud_low_pct ?? 15)),
    cloudMidPct: Math.round(lerpNum(row0.cloud_mid_pct, row1.cloud_mid_pct, wr.cloud_mid_pct ?? 15)),
    cloudHighPct: Math.round(lerpNum(row0.cloud_high_pct, row1.cloud_high_pct, wr.cloud_high_pct ?? 20)),
    fogPct: Math.round(lerpNum(row0.fog_pct, row1.fog_pct, row0.cloud_low_pct ?? wr.cloud_low_pct ?? 15)),
    highOpticalDepth: lerpNum(row0.high_optical_depth, row1.high_optical_depth, wr.fluid_atmosphere_params?.highOpticalDepth ?? 0.5),
    visibilityMiles: lerpNum(row0.visibility_miles, row1.visibility_miles, wr.visibility_miles ?? 16),
    rhPct: Math.round(lerpNum(row0.rh_pct, row1.rh_pct, wr.inversion_model?.rh_2m_pct ?? 58)),
    tempF: Math.round(lerpNum(row0.temp_f, row1.temp_f, wr.temp_sunset_f ?? 58)),
    windMph: Math.round(lerpNum(row0.wind_mph, row1.wind_mph, wr.wind_mph ?? 8)),
    aod550: lerpNum(row0.aod_550nm, row1.aod_550nm, wr.astro_atmosphere?.aod_550nm ?? 0.06),
    blockerLabel: pickRow?.blocker_label || "clear",
    blockerDistKm: pickRow?.blocker_distance_km || 0,
    hourlyArchetypes: pickRow?.light_archetypes || null,
  };
}

function applyHourlyWeatherAtMinutes(minutes) {
  const wr = state.weatherReport;
  if (!wr) return null;

  // Automatically swap between precomputed 380 km Sunrise (East) & Sunset (West) Corridor LUTs across solar noon
  const wantSector = minutes < 720 ? "sunrise" : "sunset";
  if (_activeCorridorLutSector !== wantSector) {
    const sectorLut =
      wantSector === "sunrise"
        ? wr.sunrise_corridor_lut || wr.corridor_lut
        : wr.sunset_corridor_lut || wr.corridor_lut;
    if (sectorLut) {
      volumetricEngine.setCorridorLut(sectorLut);
      _activeCorridorLutSector = wantSector;
    }
  }

  const timeline = wr.hourly_timeline;
  if (!Array.isArray(timeline) || timeline.length < 2) return null;

  // Each entry `h` in `hourly_timeline` is centered at `h * 60 + 30` minutes local
  const clampedMin = Math.max(0, Math.min(1439, minutes));
  const fHour = (clampedMin - 30) / 60.0;
  const idx0 = Math.max(0, Math.min(timeline.length - 1, Math.floor(fHour)));
  const idx1 = Math.max(0, Math.min(timeline.length - 1, idx0 + 1));
  const alpha = idx0 === idx1 ? 0.0 : Math.max(0.0, Math.min(1.0, fHour - idx0));

  const row0 = timeline[idx0];
  const row1 = timeline[idx1];
  const lerpNum = (a, b, fallback = 0) => {
    const va = typeof a === "number" ? a : fallback;
    const vb = typeof b === "number" ? b : va;
    return va + (vb - va) * alpha;
  };

  if (
    row0?.fluid_atmosphere_params &&
    row1?.fluid_atmosphere_params &&
    Math.abs(clampedMin - _lastSyncedFluidMinutes) >= 3
  ) {
    _lastSyncedFluidMinutes = clampedMin;
    const p0 = row0.fluid_atmosphere_params;
    const p1 = row1.fluid_atmosphere_params;
    const interpParams = { ...(volumetricEngine.liveWeatherParams || p0) };
    const numericKeys = [
      "surfaceTempC",
      "surfaceRhPct",
      "fogCloudPct",
      "fogBaseAslM",
      "fogTopAslM",
      "cumulusCloudPct",
      "lowCloudPct",
      "lowBaseAslM",
      "lowTopAslM",
      "midCloudPct",
      "midBaseAslM",
      "midTopAslM",
      "midIceFrac",
      "highCloudPct",
      "highBaseAslM",
      "highTopAslM",
      "highOpticalDepth",
      "inversionBaseM",
      "inversionThicknessM",
      "inversionStrengthK",
      "windSfcU",
      "windSfcV",
      "wind850U",
      "wind850V",
      "wind500U",
      "wind500V",
      "wind250U",
      "wind250V",
      "convectiveCape",
      "orographicWaveGain",
      "froudeNumber",
      "vorticityConfinement",
      "cirrusIceBoost",
      "jet250Mph",
      "jet300Mph",
    ];
    for (const k of numericKeys) {
      if (typeof p0[k] === "number" || typeof p1[k] === "number") {
        interpParams[k] = lerpNum(p0[k], p1[k], interpParams[k] ?? 0);
      }
    }
    volumetricEngine.liveWeatherParams = interpParams;
    volumetricEngine.syncWeatherParamsToWorker(false);
  }

  const pickRow = alpha < 0.5 ? row0 : row1;
  const nextAtmoLayers = pickRow?.atmospheric_layers || wr.atmospheric_layers || null;
  if (nextAtmoLayers && nextAtmoLayers !== state.activeAtmosphericLayers) {
    state.activeAtmosphericLayers = nextAtmoLayers;
    renderUnifiedAtmosphereStack(nextAtmoLayers);
  }
  return {
    expBeamPct: Math.round(lerpNum(row0.expected_transmittance_pct, row1.expected_transmittance_pct, wr.ray_transmittance_pct ?? 50)),
    directBeamPct: Math.round(lerpNum(row0.direct_beam_pct, row1.direct_beam_pct, wr.direct_beam_probability_pct ?? 50)),
    p10Pct: Math.round(lerpNum(row0.p10_pct, row1.p10_pct, wr.transmittance_p10_pct ?? 0)),
    p50Pct: Math.round(lerpNum(row0.p50_pct, row1.p50_pct, wr.transmittance_p50_pct ?? 50)),
    p90Pct: Math.round(lerpNum(row0.p90_pct, row1.p90_pct, wr.transmittance_p90_pct ?? 80)),
    kelvin: Math.round(lerpNum(row0.kelvin, row1.kelvin, wr.color_temperature_kelvin ?? 2400)),
    canvasGlow: Math.round(lerpNum(row0.canvas_glow_score, row1.canvas_glow_score, wr.canvas_score ?? 50)),
    fogTopFt: Math.round(lerpNum(row0.fog_top_ft, row1.fog_top_ft, wr.fog_top_ft ?? 1250)),
    cloudLowPct: Math.round(lerpNum(row0.cloud_low_pct, row1.cloud_low_pct, wr.cloud_low_pct ?? 15)),
    cloudMidPct: Math.round(lerpNum(row0.cloud_mid_pct, row1.cloud_mid_pct, wr.cloud_mid_pct ?? 15)),
    cloudHighPct: Math.round(lerpNum(row0.cloud_high_pct, row1.cloud_high_pct, wr.cloud_high_pct ?? 20)),
    fogPct: Math.round(lerpNum(row0.fog_pct, row1.fog_pct, row0.cloud_low_pct ?? wr.cloud_low_pct ?? 15)),
    highOpticalDepth: lerpNum(row0.high_optical_depth, row1.high_optical_depth, wr.fluid_atmosphere_params?.highOpticalDepth ?? 0.5),
    visibilityMiles: lerpNum(row0.visibility_miles, row1.visibility_miles, wr.visibility_miles ?? 16),
    rhPct: Math.round(lerpNum(row0.rh_pct, row1.rh_pct, wr.inversion_model?.rh_2m_pct ?? 58)),
    tempF: Math.round(lerpNum(row0.temp_f, row1.temp_f, wr.temp_sunset_f ?? 58)),
    windMph: Math.round(lerpNum(row0.wind_mph, row1.wind_mph, wr.wind_mph ?? 8)),
    aod550: lerpNum(row0.aod_550nm, row1.aod_550nm, wr.astro_atmosphere?.aod_550nm ?? 0.06),
    blockerLabel: pickRow?.blocker_label || "clear",
    blockerDistKm: pickRow?.blocker_distance_km || 0,
    hourlyArchetypes: pickRow?.light_archetypes || null,
  };
}

function resolveActiveLightArchetype(minutes, elevationDeg, hourlyMet) {
  const wr = state.weatherReport;
  const inv = wr?.inversion_model || {};
  const lmElevFt =
    state.shootReport?.target_landmark?.summit_elevation_ft ??
    inv.target_elev_ft ??
    (state.terrainPatch?.max_elevation_m ? state.terrainPatch.max_elevation_m * 3.28084 : 1500);

  // If scrubbing near the exact primary golden-hour peak and backend provided calibrated primary archetypes, use it directly
  let dist = null;
  if (wr?.light_archetypes?.probabilities) {
    const phaseKey = String(wr.phase || "sunset").toLowerCase().includes("sunrise") ? "sunrise" : "sunset";
    const win = state.shootReport?.golden_hour_windows?.find((g) => g.phase.toLowerCase().includes(phaseKey));
    const peakMin = win ? parseHHMMToMinutes(win.peak_time_local) : null;
    if (peakMin != null && Math.abs(minutes - peakMin) <= 8) {
      dist = wr.light_archetypes;
    }
  }

  if (!dist) {
    if (hourlyMet) {
      dist = computeClientLightArchetypes({
        sunElDeg: elevationDeg,
        p10Pct: hourlyMet.p10Pct,
        p50Pct: hourlyMet.p50Pct,
        p90Pct: hourlyMet.p90Pct,
        cloudLowPct: hourlyMet.cloudLowPct,
        cloudMidPct: hourlyMet.cloudMidPct,
        cloudHighPct: hourlyMet.cloudHighPct,
        fogPct: hourlyMet.fogPct,
        fogTopFt: hourlyMet.fogTopFt,
        targetElevFt: lmElevFt,
        canvasGlowScore: hourlyMet.canvasGlow,
        aod550: hourlyMet.aod550,
        highOpticalDepth: hourlyMet.highOpticalDepth,
        inversionDeltaTF: inv.inversion_delta_t_f ?? 0,
        visibilityMiles: hourlyMet.visibilityMiles,
        rhPct: hourlyMet.rhPct,
        directBeamPct: hourlyMet.directBeamPct,
        isCoastal: Boolean(inv.is_coastal),
      });
    } else if (wr?.light_archetypes?.probabilities) {
      dist = wr.light_archetypes;
    } else {
      // Clean solar-geometry fallback while weather corridor is still streaming in
      dist = computeClientLightArchetypes({
        sunElDeg: elevationDeg,
        p10Pct: 35,
        p50Pct: 62,
        p90Pct: 86,
        cloudLowPct: 18,
        cloudMidPct: 15,
        cloudHighPct: 35,
        fogTopFt: 0,
        targetElevFt: lmElevFt,
        canvasGlowScore: 60,
        aod550: 0.08,
      });
    }
  }

  state.activeArchetypeDist = dist;
  const activeId =
    state.pinnedArchetypeId && ARCHETYPE_VISUAL_PROFILES[state.pinnedArchetypeId]
      ? state.pinnedArchetypeId
      : dist.dominant_id;
  state.activeArchetypeId = activeId;
  return { dist, activeId };
}

function updateHybridGodRayShafts(profile, sunDirWorld, visualElDeg, minElevM, maxElevM) {
  const strength = profile?.godRayStrength || 0;
  if (strength <= 0.02 || !state.terrainPatch || visualElDeg <= -1.0) {
    hybridGodRaysGroup.visible = false;
    return;
  }
  hybridGodRaysGroup.visible = true;

  const spanM = state.terrainPatch.span_m || 28000;
  const lm = state.shootReport?.target_landmark;
  const targetPos = lm
    ? latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m)
    : new THREE.Vector3(0, Math.max(200, (maxElevM - minElevM) * 0.7), 0);

  // Quantize rebuild key so scrubbing & orbiting stays silky 60 FPS with minimal allocations
  const rayKey = [
    state.activeArchetypeId,
    Math.round(spanM),
    Math.round(targetPos.x / 50),
    Math.round(targetPos.z / 50),
    sunDirWorld.x.toFixed(2),
    sunDirWorld.y.toFixed(2),
    sunDirWorld.z.toFixed(2),
    strength.toFixed(2),
  ].join("_");
  if (rayKey === _lastHybridGodRaysKey) {
    return;
  }
  _lastHybridGodRaysKey = rayKey;

  activeHybridGodRayMaterials = [];
  disposeObjectTree(hybridGodRaysGroup);

  const effElRad = (Math.max(7.5, Math.min(48.0, visualElDeg)) * Math.PI) / 180;
  const horizSun = new THREE.Vector2(sunDirWorld.x, sunDirWorld.z);
  if (horizSun.lengthSq() < 1e-5) horizSun.set(-0.9, 0.2);
  horizSun.normalize();
  const rayDir = new THREE.Vector3(
    horizSun.x * Math.cos(effElRad),
    Math.sin(effElRad),
    horizSun.y * Math.cos(effElRad)
  ).normalize();
  const perp = new THREE.Vector2(-horizSun.y, horizSun.x);
  const scaleR = Math.max(0.75, Math.min(2.2, spanM / 18000));
  const cloudDeckY = Math.max(1600, (maxElevM - minElevM) + 1750 * scaleR);

  // Use real crepuscular gaps if available, else dramatic breaks framing the target peak & coastal ridges
  const shaftAnchors =
    activeCloudGaps.length >= 3 && state.activeArchetypeId === "clearing_storm"
      ? activeCloudGaps.slice(0, 5).map((g, idx) => ({
          x: g.wx,
          z: g.wz,
          r: Math.max(340, g.radiusM * 0.78),
          op: idx === 0 ? 1.0 : 0.85,
        }))
      : [
          { x: targetPos.x, z: targetPos.z, r: 460 * scaleR, op: 1.0 },
          { x: targetPos.x + perp.x * 1350 * scaleR - horizSun.x * 500 * scaleR, z: targetPos.z + perp.y * 1350 * scaleR - horizSun.y * 500 * scaleR, r: 410 * scaleR, op: 0.90 },
          { x: targetPos.x - perp.x * 1550 * scaleR + horizSun.x * 450 * scaleR, z: targetPos.z - perp.y * 1550 * scaleR + horizSun.y * 450 * scaleR, r: 430 * scaleR, op: 0.92 },
          { x: targetPos.x + perp.x * 3100 * scaleR + horizSun.x * 1000 * scaleR, z: targetPos.z + perp.y * 3100 * scaleR + horizSun.y * 1000 * scaleR, r: 510 * scaleR, op: 0.78 },
          { x: targetPos.x - perp.x * 2900 * scaleR - horizSun.x * 950 * scaleR, z: targetPos.z - perp.y * 2900 * scaleR - horizSun.y * 950 * scaleR, r: 490 * scaleR, op: 0.76 },
        ];

  const nowSec = performance.now() * 0.001;
  const beamHex = profile.godRayColor || 0xffd578;
  const baseOpacity = strength * (state.activeArchetypeId === "clearing_storm" ? 0.58 : 0.20);

  for (const a of shaftAnchors) {
    const groundY = sampleLocalTerrainY(a.x, -a.z);
    const landPt = new THREE.Vector3(a.x, groundY + 4.0, a.z);
    const riseY = Math.max(900, cloudDeckY - landPt.y);
    const tRay = riseY / Math.max(0.14, rayDir.y);
    const originPt = landPt.clone().addScaledVector(rayDir, Math.min(tRay, spanM * 0.75));
    const beamVec = landPt.clone().sub(originPt);
    const beamLen = beamVec.length();
    if (beamLen < 120) continue;

    const topR = Math.max(150, a.r * 0.42);
    const botR = Math.max(360, a.r * 1.28);
    const coneGeo = new THREE.CylinderGeometry(topR, botR, beamLen, 20, 1, true);
    const coneMat = new THREE.ShaderMaterial({
      vertexShader: GODRAY_VERTEX_SHADER,
      fragmentShader: GODRAY_FRAGMENT_SHADER,
      uniforms: {
        uBeamColor: { value: new THREE.Color(beamHex) },
        uBaseOpacity: { value: baseOpacity * a.op },
        uCloudTime: { value: nowSec },
        uWindDirENU: { value: activeWindDirENU.clone() },
      },
      transparent: true,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    activeHybridGodRayMaterials.push(coneMat);
    const mesh = new THREE.Mesh(coneGeo, coneMat);
    mesh.renderOrder = 3;
    mesh.position.copy(originPt).addScaledVector(beamVec, 0.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), beamVec.clone().normalize());
    hybridGodRaysGroup.add(mesh);
  }
}

const _hudTextCache = {
  localTime: "",
  phaseBadge: "",
  sunAz: "",
  sunEl: "",
  cliffLit: "",
  scrubberOut: "",
};

function setTextIfChanged(el, cacheField, nextVal) {
  if (el && _hudTextCache[cacheField] !== nextVal) {
    _hudTextCache[cacheField] = nextVal;
    el.textContent = nextVal;
  }
}

function _lerpColorHex(hexA, hexB, t, out = new THREE.Color()) {
  const cA = new THREE.Color(hexA);
  const cB = new THREE.Color(hexB);
  return out.copy(cA).lerp(cB, _lfClamp(t, 0, 1));
}

function computePhysicalAtmosphereState(minutes, elevationDeg, hourlyMet, realization = "p50") {
  const wr = state.weatherReport;
  const hasWeather = Boolean(wr || hourlyMet);
  const inv = wr?.inversion_model || {};
  const realKey = realization === "p10" || realization === "p90" ? realization : "p50";
  const lmElevFt =
    state.shootReport?.target_landmark?.summit_elevation_ft ??
    inv.target_elev_ft ??
    (state.terrainPatch?.max_elevation_m ? state.terrainPatch.max_elevation_m * 3.28084 : 1500);

  // Pull raw hourly or primary forecast fields (NEVER invent fake storm-break clouds if weather hasn't loaded!)
  const baseP10 = hasWeather ? (hourlyMet?.p10Pct ?? wr?.calibrated_probabilities?.transmittance_p10_pct ?? wr?.transmittance_p10_pct ?? 84) : 88;
  const baseP50 = hasWeather ? (hourlyMet?.p50Pct ?? wr?.calibrated_probabilities?.transmittance_p50_pct ?? wr?.transmittance_p50_pct ?? 90) : 92;
  const baseP90 = hasWeather ? (hourlyMet?.p90Pct ?? wr?.calibrated_probabilities?.transmittance_p90_pct ?? wr?.transmittance_p90_pct ?? 95) : 96;
  const baseLow = hasWeather ? (hourlyMet?.cloudLowPct ?? wr?.cloud_low_pct ?? 0) : 0;
  const baseMid = hasWeather ? (hourlyMet?.cloudMidPct ?? wr?.cloud_mid_pct ?? 0) : 0;
  const baseHigh = hasWeather ? (hourlyMet?.cloudHighPct ?? wr?.cloud_high_pct ?? 0) : 0;
  const baseFogPct = hasWeather ? (hourlyMet?.fogPct ?? wr?.valley_inversion_fog_pct ?? baseLow) : 0;
  const baseHighTau = hasWeather ? (hourlyMet?.highOpticalDepth ?? wr?.fluid_atmosphere_params?.highOpticalDepth ?? (baseHigh / 100) * 1.1) : 0.0;
  const baseVisMi = hasWeather ? (hourlyMet?.visibilityMiles ?? wr?.visibility_miles ?? 24) : 25;
  const baseRh = hasWeather ? (hourlyMet?.rhPct ?? inv.rh_2m_pct ?? 48) : 45;
  const baseAod = hasWeather ? (hourlyMet?.aod550 ?? wr?.astro_atmosphere?.aod_550nm ?? 0.06) : 0.06;
  const baseCanvas = hasWeather ? (hourlyMet?.canvasGlow ?? wr?.canvas_score ?? 35) : 20;
  const fogP50Ft = hasWeather ? (hourlyMet?.fogTopFt ?? inv.fog_top_p50_ft ?? inv.fog_top_ft ?? 0) : 0;
  const fogP10Ft = inv.fog_top_p10_ft ?? (fogP50Ft > 0 ? Math.max(120, fogP50Ft - 320) : 0);
  const fogP90Ft = inv.fog_top_p90_ft ?? (fogP50Ft > 0 ? fogP50Ft + 320 : 0);

  // Realization shifts the genuine physical forecast ensemble envelope (P10 = thicker/higher fog/lower beam, P90 = clearer/lower fog/higher beam)
  const beamPct = realKey === "p10" ? baseP10 : realKey === "p90" ? baseP90 : baseP50;
  const beamTrans = _lfClamp(beamPct / 100, 0.02, 1.0);
  const spreadPct = Math.max(0, baseP90 - baseP10);
  const beamSpread = _lfClamp(spreadPct / 68.0, 0.0, 1.0);

  const cloudShift = hasWeather ? (realKey === "p10" ? 16 : realKey === "p90" ? -16 : 0) : 0;
  const lowPct = _lfClamp(baseLow + cloudShift, 0, 100);
  const midPct = _lfClamp(baseMid + cloudShift * 0.75, 0, 100);
  const highPct = _lfClamp(baseHigh + cloudShift * 0.35, 0, 100);
  const fogPct = _lfClamp(baseFogPct + cloudShift * 0.85, 0, 100);
  const visMi = _lfClamp(baseVisMi * (realKey === "p10" ? 0.68 : realKey === "p90" ? 1.32 : 1.0), 0.3, 45.0);
  const fogTopFt = realKey === "p10" ? fogP90Ft : realKey === "p90" ? fogP10Ft : fogP50Ft;

  const lowCloud = lowPct / 100;
  const midCloud = midPct / 100;
  const highCloud = highPct / 100;
  const highTau = Math.max(0, baseHighTau * (realKey === "p10" ? 1.25 : realKey === "p90" ? 0.78 : 1.0));
  const canvasGlow = _lfClamp((baseCanvas / 100) * (0.30 + 0.70 * beamTrans), 0, 1);

  const clearanceFt = fogTopFt > 0 ? lmElevFt - fogTopFt : 9999;
  const aboveFogSea = fogTopFt > 0 && clearanceFt >= 120;
  const lowOverhead = aboveFogSea && (inv.is_coastal || (inv.inversion_delta_t_f ?? 0) >= 1.2) ? lowCloud * 0.22 : lowCloud;
  const opaqueOverhead = 1.0 - (1.0 - lowOverhead) * (1.0 - midCloud);
  const lowMidCover = Math.max(lowCloud, midCloud * 0.75);

  // Local fog immersion & aerosol Mie haze
  const visFog = _lfSmoothstep(10.0, 1.2, visMi);
  const buriedFog = fogTopFt > 0 ? _lfSmoothstep(220, -220, clearanceFt) * (fogPct / 100) : 0;
  const fogImmersion = _lfClamp(Math.max(visFog * 0.92, buriedFog * 0.88), 0, 1);
  const aodHaze = _lfClamp(
    _lfSmoothstep(0.04, 0.42, baseAod) * 0.65 + _lfSmoothstep(20.0, 4.0, visMi) * 0.45 + _lfSmoothstep(62, 95, baseRh) * 0.28,
    0,
    1
  );

  // Solar phase blending weights
  const el = elevationDeg;
  const tNight = 1.0 - _lfSmoothstep(-10.5, -2.5, el);
  const tBlueHour = _lfSmoothstep(-10.5, -3.5, el) * (1.0 - _lfSmoothstep(-0.5, 6.5, el));
  const tGolden = _lfSmoothstep(-2.8, 2.2, el) * (1.0 - _lfSmoothstep(8.5, 18.0, el));
  const tDay = _lfSmoothstep(7.0, 20.0, el);

  // Continuous physical regimes (no hardcoded snaps — every mix blends smoothly!)
  const overcastWrap = _lfSmoothstep(0.55, 0.94, opaqueOverhead) * (1.0 - _lfSmoothstep(0.28, 0.70, beamTrans));
  const cirrusScrim = _lfSmoothstep(0.24, 0.75, highCloud) * (1.0 - _lfSmoothstep(3.2, 6.5, highTau)) * (1.0 - overcastWrap);
  const brokenStorm =
    _lfSmoothstep(0.16, 0.50, lowMidCover) *
    (1.0 - _lfSmoothstep(0.84, 0.98, lowCloud * (1.0 - beamSpread * 0.45))) *
    _lfSmoothstep(0.14, 0.48, beamTrans) *
    _lfSmoothstep(-1.0, 4.0, el) *
    (0.35 + 0.65 * beamSpread);

  // 1. Direct Key Solar Color (physical Kelvin progression from crimson-amber horizon to crisp 5500K midday)
  const keyTint = _lerpColorHex(0xff6b35, 0xffa84c, _lfSmoothstep(-1.0, 5.5, el));
  keyTint.lerp(new THREE.Color(0xfff5e6), _lfSmoothstep(5.5, 16.0, el));
  keyTint.lerp(new THREE.Color(0xffffff), _lfSmoothstep(16.0, 32.0, el));
  // In thick overcast or Blue Hour, direct key shifts cool & diffuse
  keyTint.lerp(new THREE.Color(0xb8c8dc), overcastWrap * 0.68);
  keyTint.lerp(new THREE.Color(0x5c7be0), tBlueHour * (1.0 - tGolden * 0.65));

  // 2. Diffuse Sky & Cloud-Canvas Shadow Fill Color (coupled to what the sky is actually doing!)
  const shadowTint = _lerpColorHex(0x162244, 0x2f4888, tBlueHour);
  shadowTint.lerp(new THREE.Color(0x283e6a), tGolden * 0.75);
  shadowTint.lerp(new THREE.Color(0x3a547d), tDay * 0.85);
  // Warm rose/crimson/violet sky-bounce when mid/high sunset clouds are burning overhead!
  const sunsetCloudBounce = tGolden * canvasGlow * _lfSmoothstep(0.12, 0.65, midCloud + highCloud * 0.85) * beamTrans;
  shadowTint.lerp(new THREE.Color(0x5c3a5e), _lfClamp(sunsetCloudBounce * 0.75, 0, 0.68));
  // Soft scrim warm-neutral fill
  shadowTint.lerp(new THREE.Color(0x6c7c8e), cirrusScrim * tDay * 0.45);
  // Thick uniform overcast wrap (cool 6800K shadowless softbox)
  shadowTint.lerp(new THREE.Color(0x8fa3ba), overcastWrap * (0.45 + 0.55 * _lfSmoothstep(-4.0, 6.0, el)) * 0.82);
  // Luminous fog diffusion fill
  shadowTint.lerp(new THREE.Color(0x88a0b6), fogImmersion * (0.30 + 0.70 * _lfSmoothstep(-4.0, 6.0, el)) * 0.72);

  // 3. Direct vs. Ambient Ratio, Shadow Penumbra Sharpness, Micro-Contrast & Broken Cloud Spotlight Drama
  const sunAbove = _lfSmoothstep(-1.4, 2.6, el);
  const directWeight = _lfClamp(
    sunAbove * (0.14 + 1.18 * beamTrans * (1.0 - overcastWrap * 0.78) * (1.0 - cirrusScrim * 0.24) * (1.0 - fogImmersion * 0.52)),
    0.08,
    1.40
  );
  const ambientWeight = _lfClamp(
    0.24 +
      0.56 * overcastWrap +
      0.28 * cirrusScrim +
      0.38 * fogImmersion +
      0.52 * tBlueHour * (1.0 - sunAbove * 0.5) +
      0.16 * sunsetCloudBounce,
    0.20,
    0.88
  );
  const shadowSharpness = _lfClamp(
    (1.18 - 0.96 * overcastWrap - 0.48 * cirrusScrim - 0.64 * fogImmersion) * sunAbove + 0.14 * (1.0 - sunAbove),
    0.08,
    1.32
  );
  const microContrast = _lfClamp(1.04 + 0.24 * overcastWrap + 0.18 * tGolden * beamTrans, 0.96, 1.32);
  const spotlightDrama = _lfClamp(brokenStorm * 0.92, 0.0, 0.92);
  const warmth = _lfClamp(
    tGolden * (0.35 + 0.65 * beamTrans) - tBlueHour * 0.55 - overcastWrap * 0.35,
    -0.55,
    1.0
  );

  // 4. Seamless Horizon / Scene Fog Color & Aerial Depth
  const fogColor = _lerpColorHex(0x131e38, 0x283a72, tBlueHour);
  fogColor.lerp(new THREE.Color(0x6e4d46), tGolden * (0.35 + 0.65 * beamTrans) * (1.0 - overcastWrap * 0.75));
  fogColor.lerp(new THREE.Color(0x527aa6), tDay * (1.0 - overcastWrap * 0.6));
  fogColor.lerp(new THREE.Color(0x7c8b9c), overcastWrap * (0.25 + 0.75 * _lfSmoothstep(-4.0, 6.0, el)) * 0.85);
  fogColor.lerp(new THREE.Color(0x9cb3c6), fogImmersion * (0.25 + 0.75 * _lfSmoothstep(-4.0, 6.0, el)) * 0.85);
  fogColor.lerp(new THREE.Color(0x8899aa), aodHaze * tDay * 0.42);

  const fogDensity =
    0.000011 +
    fogImmersion * 0.000062 +
    aodHaze * 0.000024 +
    overcastWrap * 0.000014;
  const aerialLayerStrength = _lfClamp(0.20 + fogImmersion * 0.72 + aodHaze * 0.32 + overcastWrap * 0.18, 0.18, 0.95);

  // 5. Compute the honest Light Mix translation for this realization (used for Field Reference & Mix Readout)
  let lightMix = null;
  if (realKey === "p50" && wr?.light_archetypes?.probabilities) {
    const phaseKey = String(wr.phase || "sunset").toLowerCase().includes("sunrise") ? "sunrise" : "sunset";
    const win = state.shootReport?.golden_hour_windows?.find((g) => g.phase.toLowerCase().includes(phaseKey));
    const peakMin = win ? parseHHMMToMinutes(win.peak_time_local) : null;
    if (peakMin != null && Math.abs(minutes - peakMin) <= 8) {
      lightMix = wr.light_archetypes;
    }
  }
  if (!lightMix) {
    lightMix = computeClientLightArchetypes({
      sunElDeg: elevationDeg,
      p10Pct: realKey === "p10" ? Math.max(0, beamPct - 10) : realKey === "p90" ? Math.max(0, beamPct - 14) : baseP10,
      p50Pct: beamPct,
      p90Pct: realKey === "p10" ? Math.min(100, beamPct + 14) : realKey === "p90" ? Math.min(100, beamPct + 8) : baseP90,
      cloudLowPct: lowPct,
      cloudMidPct: midPct,
      cloudHighPct: highPct,
      fogPct,
      fogTopFt,
      targetElevFt: lmElevFt,
      canvasGlowScore: canvasGlow * 100,
      aod550: baseAod,
      highOpticalDepth: highTau,
      inversionDeltaTF: inv.inversion_delta_t_f ?? 0,
      visibilityMiles: visMi,
      rhPct: baseRh,
      directBeamPct: beamPct,
      isCoastal: Boolean(inv.is_coastal),
    });
  }

  return {
    hasWeather,
    realization: realKey,
    beamPct: Math.round(beamPct),
    beamTrans,
    beamSpread,
    lowPct: Math.round(lowPct),
    midPct: Math.round(midPct),
    highPct: Math.round(highPct),
    lowCloud,
    midCloud,
    highCloud,
    highTau,
    fogPct: Math.round(fogPct),
    fogTopFt: Math.round(fogTopFt),
    fogImmersion,
    visMi: Math.round(visMi * 10) / 10,
    aod550: Math.round(baseAod * 100) / 100,
    aodHaze,
    canvasGlow,
    overcastWrap,
    cirrusScrim,
    brokenStorm,
    keyTint,
    shadowTint,
    directWeight,
    ambientWeight,
    shadowSharpness,
    microContrast,
    spotlightDrama,
    warmth,
    fogColor,
    fogDensity,
    aerialLayerStrength,
    lightMix,
  };
}

function updateSunRaysAndShader() {
  const hourlyMet = applyHourlyWeatherAtMinutes(state.currentMinutes);
  const { azimuthDeg, elevationDeg } = getSolarAnglesAtMinutes(state.currentMinutes);
  const phys = computePhysicalAtmosphereState(
    state.currentMinutes,
    elevationDeg,
    hourlyMet,
    state.forecastRealization || "p50"
  );
  state.activePhysicalAtmo = phys;
  state.activeArchetypeDist = phys.lightMix;
  state.activeArchetypeId = phys.lightMix?.dominant_id || "filtered_gold";

  const azRad = (azimuthDeg * Math.PI) / 180;
  const elRad = (elevationDeg * Math.PI) / 180;

  const sunEast = Math.sin(azRad) * Math.cos(elRad);
  const sunNorth = Math.cos(azRad) * Math.cos(elRad);
  const sunUp = Math.sin(elRad);
  const sunDirWorld = new THREE.Vector3(sunEast, sunUp, -sunNorth).normalize();

  const wr = state.weatherReport;
  const inv = wr?.inversion_model;

  if (terrainShaderMaterial) {
    const tu = terrainShaderMaterial.uniforms;
    tu.uSunDirENU.value.set(sunEast, sunNorth, sunUp).normalize();
    tu.uHighlightZone.value = state.highlightLandingZone ? 1.0 : 0.0;
    tu.uShowViewshed.value = state.showViewshed ? 1.0 : 0.0;
    tu.uSurfaceStyle.value = state.surfaceStyle;
    tu.uArchKeyTint.value.copy(phys.keyTint);
    tu.uArchShadowTint.value.copy(phys.shadowTint);
    tu.uArchDirectWeight.value = phys.directWeight;
    tu.uArchAmbientWeight.value = phys.ambientWeight;
    tu.uArchShadowSharpness.value = phys.shadowSharpness;
    tu.uArchMicroContrast.value = phys.microContrast;
    tu.uArchSpotlightDrama.value = phys.spotlightDrama;
    tu.uArchWarmth.value = phys.warmth;
    tu.uSceneFogColor.value.copy(phys.fogColor);
    tu.uSceneFogDensity.value = phys.fogDensity;
    tu.uAerialLayerStrength.value = phys.aerialLayerStrength;
    volumetricEngine.updateTerrainBakeUniforms({
      sunDirENU: tu.uSunDirENU.value,
      showViewshed: state.showViewshed,
      isScrubbing: isScrubbingTime || state.isPlayingSun,
    });
  }

  // Compute Lunar Ephemeris Vector for Nocturnal Cloud Scattering & Sky Dome Lunar Disk
  const astroSummary = state.shootReport?.astro_night_summary;
  const celTrack = astroSummary?.nightly_celestial_track || [];
  let moonAz = 240.0;
  let moonEl = -12.0;
  let moonIllum = (astroSummary?.moon_illumination_pct ?? 20.0) / 100.0;
  if (celTrack.length > 0) {
    let bestRow = celTrack[0];
    for (const row of celTrack) {
      if (Math.abs(row[0] - state.currentMinutes) < Math.abs(bestRow[0] - state.currentMinutes)) {
        bestRow = row;
      }
    }
    moonAz = bestRow[1] ?? 240.0;
    moonEl = bestRow[2] ?? -12.0;
  }
  const mAzRad = (moonAz * Math.PI) / 180;
  const mElRad = (moonEl * Math.PI) / 180;
  const moonDirWorld = new THREE.Vector3(
    Math.sin(mAzRad) * Math.cos(mElRad),
    Math.sin(mElRad),
    -Math.cos(mAzRad) * Math.cos(mElRad)
  ).normalize();

  // Update Unified Continuous Physical Sky Dome (3 cloud decks + 380 km corridor LUT + radial Mie scattering)
  atmosphereGroup.visible = true;
  const su = skyDomeMat.uniforms;
  su.uSunDirWorld.value.copy(sunDirWorld);
  su.uSunElDeg.value = elevationDeg;
  su.uSunAzDeg.value = azimuthDeg;
  su.uMoonDirWorld.value.copy(moonDirWorld);
  su.uMoonElDeg.value = moonEl;
  su.uMoonIllum.value = moonIllum;
  su.uWindDirENU.value.copy(activeWindDirENU);
  su.uBeamTrans.value = phys.beamTrans;
  su.uBeamSpread.value = phys.beamSpread;
  su.uLowCloud.value = phys.lowCloud;
  su.uMidCloud.value = phys.midCloud;
  su.uHighCloud.value = phys.highCloud;
  su.uHighTau.value = phys.highTau;
  su.uFogImmersion.value = phys.fogImmersion;
  su.uAodHaze.value = phys.aodHaze;
  su.uCanvasGlow.value = phys.canvasGlow;
  su.uVolumetricActive.value = state.showAtmosphere ? 1.0 : 0.0;
  su.uHorizonTint.value.copy(phys.fogColor);

  // Crepuscular scattering now emerges physically in the 3D volumetric raymarcher — disable legacy geometric cones on terrain
  hybridGodRaysGroup.visible = false;

  // Sync Solar & Lunar Vectors to the GPU WebGL2 Volumetric Cloud & Terrain-Edge Light-Shaft Raymarcher
  volumetricEngine.updateCelestialUniforms({
    sunDirWorld,
    sunElDeg: elevationDeg,
    moonDirWorld,
    moonElDeg: moonEl,
    moonIllum,
  });

  const mistCov = _lfClamp(
    Math.max(0.10, (phys.fogPct * 0.8 + phys.lowPct * 0.3 + (inv?.cloud_sea_score || 0) * 0.25) / 110),
    0.08,
    0.92
  );

  if (state.terrainPatch) {
    const minElevM = state.terrainPatch.min_elevation_m ?? 0.0;
    const maxElevM =
      state.terrainPatch.max_elevation_m ??
      state.shootReport?.target_landmark?.summit_elevation_m ??
      (minElevM + 800);
    const band = state.fogSliceBand || "p50";
    // When Fog band isn't manually turned off, track the active realization's fog lid smoothly
    const activeFogTopFt =
      band === "p10"
        ? (inv?.fog_top_p10_ft ?? Math.max(120, phys.fogTopFt - 320))
        : band === "p90"
          ? (inv?.fog_top_p90_ft ?? (phys.fogTopFt + 320))
          : phys.fogTopFt;
    const fogBaseFt = inv?.fog_base_ft ?? Math.max(80, activeFogTopFt - 650);
    const fogTopM = activeFogTopFt / 3.28084;
    const fogBaseM = fogBaseFt / 3.28084;

    update3DPositionalClouds(sunDirWorld, elevationDeg, minElevM, fogBaseM, fogTopM, mistCov);

    volumetricEngine.setScrubberKinematics?.({
      minutesLocal: state.currentMinutes,
      lowPct: phys.lowPct,
      midPct: phys.midPct,
      highPct: phys.highPct,
      fogPct: phys.fogPct,
      aodHaze: phys.aodHaze,
      beamTrans: phys.beamTrans,
      isScrubbing: isScrubbingTime || state.isPlayingSun,
    });

    // Lightweight translucent 3D Fog-Sea Elevation Slice driven by physical inversion lid
    const isLowInversionLayer = fogTopM <= maxElevM + 260.0;
    const fogSliceVisible =
      band !== "off" &&
      isLowInversionLayer &&
      activeFogTopFt > minElevM * 3.28084 + 35 &&
      (phys.fogPct >= 18 || phys.fogImmersion >= 0.25);
    const spanM = state.terrainPatch.span_m || 28000;
    fogSeaSliceMesh.visible = fogSliceVisible;
    if (fogSliceVisible) {
      const sliceY = Math.max(8.0, fogTopM - minElevM);
      fogSeaSliceMesh.scale.set(spanM * 1.06, spanM * 1.06, 1);
      fogSeaSliceMesh.position.set(0, sliceY, 0);
      fogSeaSliceMat.uniforms.uColor.value.copy(phys.fogColor).lerp(new THREE.Color(0xdce8f2), 0.55);
      fogSeaSliceMat.uniforms.uRimColor.value.setHex(
        band === "p90" ? 0xf87171 : band === "p10" ? 0x38bdf8 : phys.warmth > 0.25 ? 0xff9f38 : 0x7dd3fc
      );
      fogSeaSliceMat.uniforms.uBandTint.value = band === "p10" ? 0.0 : band === "p90" ? 1.0 : 0.5;
      fogSeaSliceMat.uniforms.uDiffusionMode.value = phys.fogImmersion;
      fogSeaSliceMat.uniforms.uOpacity.value = state.showAtmosphere
        ? Math.min(0.24, mistCov * 0.36)
        : _lfClamp(0.22 + mistCov * 0.44 + phys.fogImmersion * 0.20, 0.20, 0.68);
    }

    const hudFogLabel = document.getElementById("hud-fog-alt-readout");
    if (hudFogLabel) {
      const bandLabel =
        band === "off"
          ? "Fog Off"
          : isLowInversionLayer
            ? `Fog ${band.toUpperCase()} · ${Math.round(activeFogTopFt).toLocaleString()} ft`
            : `Fog ${band.toUpperCase()} · High`;
      setTextIfChanged(hudFogLabel, "hudFogAlt", bandLabel);
    }

    if (terrainShaderMaterial) {
      terrainShaderMaterial.uniforms.uFogBaseM.value = fogBaseM;
      terrainShaderMaterial.uniforms.uFogTopM.value = fogTopM;
      terrainShaderMaterial.uniforms.uFogStrength.value = state.showAtmosphere
        ? Math.min(0.92, mistCov * 1.1)
        : fogSliceVisible
          ? _lfClamp(Math.max(phys.fogImmersion * 0.72, mistCov * 0.76), 0.0, 0.86)
          : 0.0;
    }
  }

  // Sync scene.fog & scene.background seamlessly with continuous physical atmosphere
  scene.fog.density = phys.fogDensity;
  scene.fog.color.copy(phys.fogColor);
  scene.background.copy(phys.fogColor);

  // Sync Forecast Realization switcher, Physical Telemetry, Light Mix & Field Reference live
  renderLightArchetypeScenarioUI(phys.lightMix, state.activeArchetypeId, hourlyMet, phys);

  // Update Valley-Wide 3D Solar Light Field on GPU when enabled
  updateValleyLightField(sunDirWorld, elevationDeg);

  // Update GPU-driven Monolith Grazing Crepuscular Silhouettes & Sky Corridor Gates
  ensureGpuMonolithGrazing();
  if (!corridorGatesSubGroup) {
    corridorGatesSubGroup = new THREE.Group();
    nightAstroSubGroup = new THREE.Group();
    sunBeamsDynamicExtrasGroup.add(corridorGatesSubGroup);
    sunBeamsDynamicExtrasGroup.add(nightAstroSubGroup);
  }

  const labDrawerVisible = Boolean(
    document.getElementById("lab-drawer") && !document.getElementById("lab-drawer").hidden
  );
  const astroDisclosureEl = document.getElementById("astro-disclosure");
  const inMapView = state.cameraMode === "orbit" || state.cameraMode === "map2d";
  const shouldBuildSunBeams =
    inMapView &&
    (state.showSunBeams ||
      (labDrawerVisible && (Boolean(weatherDisclosure?.open) || Boolean(astroDisclosureEl?.open))));

  const hasDaySunBeams = Boolean(
    shouldBuildSunBeams && state.shootReport && state.terrainPatch && elevationDeg > -1.0
  );
  gpuMonolithPersistentGroup.visible = hasDaySunBeams;

  const lm = state.shootReport?.target_landmark;
  const targetWorld =
    lm && state.terrainPatch
      ? latLonElevToWorld(lm.upper_face_lat, lm.upper_face_lon, lm.upper_face_z_m)
      : null;

  if (hasDaySunBeams && targetWorld) {
    const isGolden = elevationDeg <= 12.5;
    const isOvercast = state.showAtmosphere && activeMeanCloudTau >= 1.35;

    const mu = gpuMonolithGrazingMat.uniforms;
    if (terrainShaderMaterial?.uniforms?.uHeightTex?.value) {
      mu.uHeightTex.value = terrainShaderMaterial.uniforms.uHeightTex.value;
    }
    mu.uCloudShadowTex.value = volumetricEngine.getShadowMapTexture();
    mu.uGridSize.value = state.terrainPatch.grid_size;
    mu.uSpanM.value = state.terrainPatch.span_m;
    mu.uMinZ.value = state.terrainPatch.min_elevation_m;
    mu.uCloudDomainM.value = volumetricEngine.telemetry.domainXyM || 18000.0;
    mu.uUseFluidShadows.value = state.showAtmosphere ? 1.0 : 0.0;
    mu.uSunDirWorld.value.copy(sunDirWorld);
    mu.uTargetWorld.value.copy(targetWorld);
    mu.uBeamColor.value.setHex(isGolden ? 0xfbbf24 : 0xfde047);
    mu.uEdgeColor.value.setHex(isGolden ? 0xf59e0b : 0xfef08a);
    mu.uIsOvercast.value = isOvercast ? 1.0 : 0.0;
  }

  // Zero-allocation 3D Corridor Gates & Night Astro Streamlines
  const astroAtm = state.weatherReport?.astro_atmosphere;
  const astroGeo = state.shootReport?.astro_night_summary;
  const showCorridorGates = Boolean(
    hasDaySunBeams &&
      targetWorld &&
      (state.showAtmosphere || weatherDisclosure?.open) &&
      (state.weatherReport?.corridor_raycast || state.weatherReport?.ray_path_stations?.length === 3)
  );
  // Strictly opt-in: only show 3D Night Astro overlay when the user explicitly opens Astrophotography in Lab
  const showNightAstro = Boolean(
    shouldBuildSunBeams &&
      targetWorld &&
      state.terrainPatch &&
      labDrawerVisible &&
      astroDisclosureEl?.open &&
      astroAtm
  );

  if (!showCorridorGates && !showNightAstro) {
    sunBeamsDynamicExtrasGroup.visible = false;
  } else {
    sunBeamsDynamicExtrasGroup.visible = true;
    const lmName = lm?.name || "";

    // F. Dynamic Causal 3D Corridor Marker — replaces hardcoded 15/190 km gates with the true dominant
    // blocker or clear-corridor keyhole from the continuous 0-380 km multi-layer raymarch!
    corridorGatesSubGroup.visible = showCorridorGates;
    if (showCorridorGates) {
      const cr = wr?.corridor_raycast || {};
      const blkLbl = String(cr.dominant_blocker_label || "clear_corridor");
      const blkDistKm = Math.round(Number(cr.dominant_blocker_distance_km || 0));
      const blkAltFt = Math.round(Number(cr.dominant_blocker_altitude_m || 0) * 3.28084);
      const blkLoss = Math.round(Number(cr.dominant_blocker_loss_pct || 0));
      const isClear = !blkLbl || blkLbl === "clear_corridor" || blkLbl === "clear" || blkLoss < 8;
      const directProb = Math.round(Number(wr?.direct_beam_probability_pct ?? wr?.ray_transmittance_pct ?? 0));
      const kelvinVal = Math.round(Number(wr?.color_temperature_kelvin ?? 2800));
      const gridTag = wr?.used_nested_grid ? "2D GRID" : "CORRIDOR";

      const corridorStaticKey = `${lmName}_${blkLbl}_${blkDistKm}_${blkAltFt}_${blkLoss}_${directProb}_${kelvinVal}_${inv?.fog_top_ft || 0}`;

      if (corridorStaticKey !== _lastCorridorGatesStaticKey || !_cachedCorridorGates) {
        _lastCorridorGatesStaticKey = corridorStaticKey;
        disposeObjectTree(corridorGatesSubGroup);

        const ringHex = isClear ? 0x34d399 : blkLbl === "terrain" ? 0xf59e0b : 0x38bdf8;
        const borderHex = isClear ? "#34d399" : blkLbl === "terrain" ? "#f59e0b" : "#38bdf8";
        const textHex = isClear ? "#d1fae5" : blkLbl === "terrain" ? "#fef3c7" : "#e0f2fe";

        const causalRingGeo = new THREE.RingGeometry(480, 860, 32);
        const causalRingMat = new THREE.MeshBasicMaterial({
          color: ringHex,
          transparent: true,
          opacity: 0.24,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        const causalRing = new THREE.Mesh(causalRingGeo, causalRingMat);
        corridorGatesSubGroup.add(causalRing);

        const labelText = isClear
          ? `CLEAR 380km ${gridTag}: ${directProb}% DIRECT · ${kelvinVal} K`
          : `${blkLbl.toUpperCase()} GATE @ ${blkDistKm} km (${blkAltFt.toLocaleString()} ft) · -${blkLoss}% BEAM`;
        const causalSprite = makeTextSprite(labelText, "#0f172a", borderHex, textHex, {
          restPxHeight: 28,
          hoverPxHeight: 54,
        });
        corridorGatesSubGroup.add(causalSprite);

        let fogSprite = null;
        if (inv) {
          const sign = inv.inversion_delta_t_f >= 0 ? "+" : "";
          fogSprite = makeTextSprite(
            `FOG ${inv.fog_top_ft.toLocaleString()} ft • ΔT ${sign}${inv.inversion_delta_t_f}°F • ${wr.temp_sunset_f}°F`,
            "#0f172a",
            "#34d399",
            "#d1fae5",
            { restPxHeight: 25, hoverPxHeight: 50 }
          );
          corridorGatesSubGroup.add(fogSprite);
        }

        // Map real blocker distance [0..380 km] nonlinearly into visible 3D scene distance [7.5 km..22 km]
        const sceneDistM = isClear
          ? 14500
          : Math.round(7500 + 14500 * Math.min(1.0, Math.sqrt(Math.max(0, blkDistKm) / 360.0)));

        _cachedCorridorGates = {
          causalRing,
          causalSprite,
          sceneDistM,
          fogSprite,
        };
      }

      // Fast O(1) transform update along live solar azimuth/elevation (zero allocations!)
      const cg = _cachedCorridorGates;
      cg.causalRing.position.copy(targetWorld).addScaledVector(sunDirWorld, cg.sceneDistM);
      cg.causalRing.lookAt(targetWorld);
      cg.causalSprite.position.copy(cg.causalRing.position);
      cg.causalSprite.position.y += 720;

      if (cg.fogSprite) {
        cg.fogSprite.position.set(
          targetWorld.x + sunDirWorld.x * 1350,
          activeFogTopLocalY + 95,
          targetWorld.z + sunDirWorld.z * 1350
        );
      }
    }

    // Opt-in Night Astrophotography Galactic Core Vector (jet stream & AOD graphs live cleanly inside Lab → Astrophotography)
    nightAstroSubGroup.visible = showNightAstro;
    if (showNightAstro) {
      const nightStaticKey = `${lmName}_${astroGeo?.galactic_core_peak_az_deg ?? 205}_${astroGeo?.galactic_core_peak_el_deg ?? 14}`;
      if (nightStaticKey !== _lastNightAstroStaticKey) {
        _lastNightAstroStaticKey = nightStaticKey;
        disposeObjectTree(nightAstroSubGroup);

        if (astroGeo) {
          const gcPeakAz = astroGeo.galactic_core_peak_az_deg ?? 205;
          const gcPeakEl = astroGeo.galactic_core_peak_el_deg ?? 14;
          const gcClearDeg = astroGeo.galactic_core_clearance_deg ?? 0;
          const gcAzRad = (gcPeakAz * Math.PI) / 180;
          const gcElRad = (Math.max(6, gcPeakEl) * Math.PI) / 180;
          const gcDirWorld = new THREE.Vector3(
            Math.sin(gcAzRad) * Math.cos(gcElRad),
            Math.sin(gcElRad),
            -Math.cos(gcAzRad) * Math.cos(gcElRad)
          ).normalize();
          const gcEnd = targetWorld.clone().addScaledVector(gcDirWorld, 3400);
          const gcCurve = new THREE.LineCurve3(targetWorld, gcEnd);
          const gcTube = new THREE.TubeGeometry(gcCurve, 12, 8, 8, false);
          const gcMat = new THREE.MeshBasicMaterial({
            color: 0xc084fc,
            transparent: true,
            opacity: 0.36,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          });
          nightAstroSubGroup.add(new THREE.Mesh(gcTube, gcMat));

          const gcSprite = makeTextSprite(
            `🌌 GALACTIC CORE (AZ ${gcPeakAz}° • +${gcClearDeg}° CLEAR)`,
            "#0f172a",
            "#c084fc",
            "#f3e8ff",
            { restPxHeight: 28, hoverPxHeight: 54 }
          );
          gcSprite.position.copy(gcEnd).add(new THREE.Vector3(0, 90, 0));
          nightAstroSubGroup.add(gcSprite);
        }
      }
    }
  }

  sunBeamsGroup.visible = shouldBuildSunBeams;

  // Update unified bottom Scrubber & telemetry readouts (concise so slider width never squishes)
  const hhmm = formatMinutesToHHMM(state.currentMinutes);
  const comp = compassLabel(azimuthDeg);
  const elSign = elevationDeg >= 0 ? "+" : "";

  let phaseLabel = "Daylight High Sun";
  let shortPhase = "Daylight";
  let cliffLitLabel = hourlyMet ? `${hourlyMet.expBeamPct}%` : "82%";
  if (elevationDeg < -0.5) {
    const astro = state.shootReport?.astro_night_summary;
    const track = astro?.nightly_celestial_track || [];
    let bestCel = null;
    for (const row of track) {
      if (!bestCel || Math.abs(row[0] - state.currentMinutes) < Math.abs(bestCel[0] - state.currentMinutes)) {
        bestCel = row;
      }
    }
    if (elevationDeg >= -5.5 && hourlyMet) {
      phaseLabel = state.currentMinutes >= 720 ? "Civil Twilight / Afterglow" : "Pre-Dawn Twilight";
      shortPhase = state.currentMinutes >= 720 ? "Twilight" : "Dawn";
      cliffLitLabel = `Glow ${hourlyMet.canvasGlow}`;
    } else if (bestCel && astro) {
      const [, moonAz, moonEl, gcAz, gcEl] = bestCel;
      if (astro.galactic_core_visible && gcEl > 2.0) {
        phaseLabel = `Nightscape · Galactic Core Az ${gcAz.toFixed(0)}°`;
        shortPhase = "Milky Way";
      } else if (moonEl > 0.0) {
        phaseLabel = `Nightscape · ${astro.moon_phase_name} (${astro.moon_illumination_pct}%)`;
        shortPhase = "Moonlit";
      } else {
        phaseLabel = "Deep Alpine Dark Sky";
        shortPhase = "Dark Sky";
      }
      cliffLitLabel = moonEl > 2.0 ? `${astro.moon_illumination_pct}% Moon` : "Stars";
    } else {
      phaseLabel = "Blue Hour / Night";
      shortPhase = "Night";
      cliffLitLabel = "Night";
    }
  } else if (elevationDeg <= 13.5 && state.currentMinutes >= 900) {
    phaseLabel = "Sunset Golden Hour";
    shortPhase = "Sunset";
    if (!hourlyMet) cliffLitLabel = "96%";
  } else if (elevationDeg <= 13.5 && state.currentMinutes < 720) {
    phaseLabel = "Sunrise Golden Hour";
    shortPhase = "Sunrise";
    if (!hourlyMet) cliffLitLabel = "88%";
  }

  setTextIfChanged(document.getElementById("hud-local-time"), "localTime", `${hhmm} Local`);
  setTextIfChanged(document.getElementById("hud-phase-badge"), "phaseBadge", phaseLabel);
  setTextIfChanged(document.getElementById("hud-sun-az"), "sunAz", `${Math.round(azimuthDeg)}° ${comp}`);
  setTextIfChanged(document.getElementById("hud-sun-el"), "sunEl", `${elSign}${elevationDeg.toFixed(1)}°`);
  setTextIfChanged(document.getElementById("hud-cliff-lit"), "cliffLit", cliffLitLabel);
  setTextIfChanged(timeOutput, "scrubberOut", `${hhmm} · ${shortPhase}`);
  if (timeOutput && timeOutput.title !== `${hhmm} · ${phaseLabel}`) {
    timeOutput.title = `${hhmm} · ${phaseLabel}`;
  }
  updateQuietPinGlowForTime(state.currentMinutes);
  updateParkTrailShaderUniforms(sunDirWorld, elevationDeg);
  wakeRenderLoop(false);
}

function syncWebcamGhostOverlay() {
  if (!webcamGhostOverlayEl) return;
  const cam =
    state.webcamReport?.cameras?.[state.selectedWebcamIdx] ||
    state.webcamReport?.primary_camera;
  const frames = cam?.timeline_frames || [];
  const activeFrame =
    (state.selectedWebcamFrameIdx >= 0 && frames[state.selectedWebcamFrameIdx]) ||
    cam?.primary_frame;
  const shouldShow =
    Boolean(state.webcamGhostEnabled) &&
    state.cameraMode === "webcam-snap" &&
    Boolean(activeFrame?.proxy_url);

  if (!shouldShow) {
    webcamGhostOverlayEl.hidden = true;
    return;
  }
  if (webcamGhostOverlayEl.dataset.activeSrc !== activeFrame.proxy_url) {
    webcamGhostOverlayEl.dataset.activeSrc = activeFrame.proxy_url;
    webcamGhostOverlayEl.src = activeFrame.proxy_url;
  }
  webcamGhostOverlayEl.style.opacity = String(state.webcamGhostOpacity);
  webcamGhostOverlayEl.hidden = false;
}

// ============================================================================
// Full-Frame 35mm Camera Lens Optics (16 / 24 / 35 / 50 / 70 / 200 mm)
// ============================================================================
const FULL_FRAME_FOCAL_LENGTHS = [16, 24, 35, 50, 70, 200];

function focalLengthToFov(focalMm) {
  const f = Math.max(12, Math.min(400, Number(focalMm) || 35));
  const vfovDeg = (2.0 * Math.atan(24.0 / (2.0 * f)) * 180.0) / Math.PI;
  const hfovDeg = (2.0 * Math.atan(36.0 / (2.0 * f)) * 180.0) / Math.PI;
  return { focalMm: f, vfovDeg, hfovDeg };
}

function pickRecommendedPrimeMm(focalText) {
  const m = String(focalText || "").match(/(\d{2,3})/);
  if (!m) return 35;
  const raw = parseInt(m[1], 10);
  let best = 35;
  let bestDiff = Infinity;
  for (const prime of FULL_FRAME_FOCAL_LENGTHS) {
    const diff = Math.abs(prime - raw);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = prime;
    }
  }
  return best;
}

function updateViewfinderReadout() {
  if (!vfHudReadout || state.cameraMode === "orbit" || state.cameraMode === "webcam-snap") return;
  const { focalMm, vfovDeg, hfovDeg } = focalLengthToFov(state.focalLengthMm);
  const fovReadoutEl = document.getElementById("vf-fov-readout");
  if (fovReadoutEl) {
    fovReadoutEl.textContent = `${Math.round(hfovDeg)}° × ${Math.round(vfovDeg)}°`;
  }
  const wr = state.weatherReport;
  const cal = wr?.calibrated_probabilities;
  const p50 = Math.round(cal?.transmittance_p50_pct ?? wr?.transmittance_p50_pct ?? wr?.ray_transmittance_pct ?? 0);
  const p10 = Math.round(cal?.transmittance_p10_pct ?? wr?.transmittance_p10_pct ?? 0);
  const p90 = Math.round(cal?.transmittance_p90_pct ?? wr?.transmittance_p90_pct ?? p50);
  const lightTag = wr ? `Light ${p10}–${p90}% (P50 ${p50}%)` : "Calibrating Light…";

  if (state.cameraMode === "custom-tripod" && state.customTripodReport) {
    const rep = state.customTripodReport;
    vfHudReadout.textContent =
      `TRIPOD · ${focalMm}mm FF (${Math.round(hfovDeg)}°×${Math.round(vfovDeg)}°) · ${rep.sightline.bearing_to_landmark_deg}° ${rep.sightline.compass_direction} · ${rep.sightline.distance_to_landmark_miles} mi · ${lightTag}`;
    return;
  }

  const vpIdx = parseInt(String(state.cameraMode).replace("vp-", ""), 10);
  const vp = state.shootReport?.top_viewpoints?.[Number.isFinite(vpIdx) ? vpIdx : 0];
  if (vp) {
    const vpShort = (vp.viewpoint_label || "").split("(")[0].trim();
    vfHudReadout.textContent =
      `VP${vp.viewpoint_rank} ${vpShort} · ${focalMm}mm FF · ${vp.sightline.bearing_to_landmark_deg}° ${vp.sightline.compass_direction} · ${vp.sightline.distance_to_landmark_miles} mi · ${lightTag}`;
  }
}

function applyViewfinderFocalLength(focalMm, refreshReadout = true) {
  const { focalMm: f, vfovDeg, hfovDeg } = focalLengthToFov(focalMm);
  state.focalLengthMm = f;
  document.querySelectorAll("#vf-lens-bar [data-focal-mm]").forEach((btn) => {
    btn.classList.toggle("is-active", Number(btn.dataset.focalMm) === f);
  });
  const fovReadoutEl = document.getElementById("vf-fov-readout");
  if (fovReadoutEl) {
    fovReadoutEl.textContent = `${Math.round(hfovDeg)}° × ${Math.round(vfovDeg)}°`;
  }
  if (state.cameraMode !== "orbit" && state.cameraMode !== "webcam-snap") {
    camera.fov = Math.max(6.0, Math.min(82.0, vfovDeg));
    camera.updateProjectionMatrix();
    volumetricEngine.invalidateTemporalHistory();
    if (refreshReadout) updateViewfinderReadout();
    wakeRenderLoop(true);
  }
}

// ============================================================================
// Camera Mode Switching (3D Map Aerial Overview vs. Ground-Level Tripod Lens)
// ============================================================================
const btnEnterVpVf = document.getElementById("btn-enter-vp-vf");

function configureControlsForMode(isTripod) {
  if (isTripod) {
    // Tripod-head pan/tilt: camera pivots smoothly in place instead of orbiting 2 miles away
    controls.enablePan = false;
    controls.enableZoom = false;
    controls.rotateSpeed = -0.35;
    controls.minDistance = 1.0;
    controls.maxDistance = 3.0;
    controls.minPolarAngle = 0.08;
    controls.maxPolarAngle = Math.PI - 0.08;
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_ROTATE,
    };
  } else {
    // Free map exploration: Left-drag pans horizontally across terrain; hold Cmd/Ctrl/Shift or Right-drag to rotate
    controls.enablePan = true;
    controls.enableZoom = true;
    controls.screenSpacePanning = false;
    controls.panSpeed = 1.25;
    controls.rotateSpeed = 2.1;
    controls.minDistance = 2.5;
    controls.maxDistance = 95000;
    controls.minPolarAngle = 0.04;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.PAN,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    controls.touches = {
      ONE: THREE.TOUCH.PAN,
      TWO: THREE.TOUCH.DOLLY_ROTATE,
    };
  }
}

function aimTripodCamera(eyeWorld, targetOrDir, isDirection = false) {
  const dir = isDirection
    ? targetOrDir.clone().normalize()
    : targetOrDir.clone().sub(eyeWorld).normalize();
  if (dir.lengthSq() < 1e-6) dir.set(0, 0, -1);
  configureControlsForMode(true);
  camera.position.copy(eyeWorld);
  // Place orbit pivot 2.0m ahead along sightline so dragging smoothly pans/tilts the tripod head
  controls.target.copy(eyeWorld).addScaledVector(dir, 2.0);
  controls.update();
}

function syncCameraModeButtons() {
  const isMap2d = state.cameraMode === "map2d";
  const isOrbit = state.cameraMode === "orbit";
  const isTripod = !isMap2d && !isOrbit;
  if (btnMap2dMode) {
    btnMap2dMode.classList.toggle("is-active", isMap2d);
    btnMap2dMode.setAttribute("aria-pressed", String(isMap2d));
  }
  if (btnOrbitMode) {
    btnOrbitMode.hidden = false;
    btnOrbitMode.classList.toggle("is-active", isOrbit);
    btnOrbitMode.setAttribute("aria-pressed", String(isOrbit));
  }
  if (btnEnterVpVf) {
    btnEnterVpVf.classList.toggle("is-active", isTripod);
    btnEnterVpVf.setAttribute("aria-pressed", String(isTripod));
  }
  const vpCount = state.shootReport?.top_viewpoints?.length || 0;
  document.querySelectorAll("#vf-vp-switcher [data-vf-vp]").forEach((btn) => {
    const idx = Number(btn.dataset.vfVp);
    btn.hidden = idx >= vpCount;
    btn.classList.toggle("is-active", state.cameraMode === `vp-${idx}`);
  });
}

// Step through full-frame focal lengths on mouse wheel while standing at a Tripod Viewfinder
let _lastVfWheelMs = 0;
renderer.domElement.addEventListener(
  "wheel",
  (e) => {
    if (state.cameraMode === "orbit" || state.cameraMode === "map2d" || state.cameraMode === "webcam-snap") return;
    e.preventDefault();
    const now = performance.now();
    if (now - _lastVfWheelMs < 130) return;
    _lastVfWheelMs = now;
    const curIdx = FULL_FRAME_FOCAL_LENGTHS.indexOf(state.focalLengthMm);
    const baseIdx = curIdx >= 0 ? curIdx : 2;
    const delta = e.deltaY < 0 ? 1 : -1; // Scroll up = zoom in (longer focal length)
    const nextIdx = Math.max(0, Math.min(FULL_FRAME_FOCAL_LENGTHS.length - 1, baseIdx + delta));
    if (nextIdx !== baseIdx) {
      applyViewfinderFocalLength(FULL_FRAME_FOCAL_LENGTHS[nextIdx], true);
    }
  },
  { passive: false }
);

function applyActiveCameraSurfaceStyle() {
  const inVf = isViewfinderCameraMode(state.cameraMode);
  state.surfaceStyle = inVf ? state.viewfinderSurfaceStyle : state.orbitSurfaceStyle;
  const btns = [
    document.getElementById("btn-surf-granite"),
    document.getElementById("btn-surf-aerial"),
    document.getElementById("btn-surf-topo"),
  ];
  btns.forEach((b, idx) => b?.classList.toggle("is-active", idx === state.surfaceStyle));

  const vfSurfBtn = document.getElementById("btn-vf-surface-toggle");
  if (vfSurfBtn) {
    const label = state.viewfinderSurfaceStyle === 1 ? "Satellite" : state.viewfinderSurfaceStyle === 2 ? "Topo" : "Relief";
    vfSurfBtn.textContent = label;
    vfSurfBtn.classList.toggle("is-active", state.viewfinderSurfaceStyle === 0);
  }
  const vfCanopyBtn = document.getElementById("btn-vf-canopy-band");
  if (vfCanopyBtn) {
    vfCanopyBtn.textContent = state.showViewfinderCanopyBand ? "Canopy: Band" : "Canopy: Off";
    vfCanopyBtn.classList.toggle("is-active", state.showViewfinderCanopyBand);
  }
  if (terrainShaderMaterial?.uniforms?.uSurfaceStyle) {
    terrainShaderMaterial.uniforms.uSurfaceStyle.value = state.surfaceStyle;
  }
}

function setCameraMode(mode) {
  state.cameraMode = mode;
  volumetricEngine.invalidateTemporalHistory();
  if (btnResetWebcamSnap) {
    btnResetWebcamSnap.hidden = mode !== "webcam-snap";
  }
  syncWebcamGhostOverlay();

  if (mode === "map2d") {
    configureControlsForMode(false);
    if (hudClickModeGroup) hudClickModeGroup.hidden = false;
    viewportStageEl?.classList.remove("is-viewfinder", "is-webcam-snap");
    vfOverlay.hidden = true;
    viewfinderCanopyGroup.visible = false;
    updateViewfinderCanopyBadge(null);
    trailsGroup.visible = state.showSightlines;
    parkTrailsGroup.visible = state.showParkTrails;
    quietPinsGroup.visible = state.showQuietPins;
    customPinGroup.visible = true;
    recommendedTrailGroup.visible = true;
    camera.near = 2.0;
    camera.fov = 40;
    camera.updateProjectionMatrix();
    applyActiveCameraSurfaceStyle();

    if (state.shootReport && state.terrainPatch) {
      const lm = state.shootReport.target_landmark;
      const targetPos = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
      const spanM = state.terrainPatch.span_m || 28000;
      const altY = Math.min(36000, Math.max(9500, spanM * 0.85));
      controls.target.copy(targetPos);
      // North-up (+Z is South in Three.js world because Z = -northMeters, so +Z puts North at top)
      camera.position.set(targetPos.x, targetPos.y + altY, targetPos.z + altY * 0.08);
      controls.update();
    }
    syncCameraModeButtons();
    updateSunRaysAndShader();
    wakeRenderLoop(true);
    return;
  }

  if (mode === "orbit") {
    configureControlsForMode(false);
    if (hudClickModeGroup) hudClickModeGroup.hidden = false;
    viewportStageEl?.classList.remove("is-viewfinder", "is-webcam-snap");
    vfOverlay.hidden = true;
    viewfinderCanopyGroup.visible = false;
    updateViewfinderCanopyBadge(null);
    trailsGroup.visible = state.showSightlines;
    parkTrailsGroup.visible = state.showParkTrails;
    quietPinsGroup.visible = state.showQuietPins;
    customPinGroup.visible = true;
    recommendedTrailGroup.visible = true;
    camera.near = 2.0;
    camera.fov = 48;
    camera.updateProjectionMatrix();
    applyActiveCameraSurfaceStyle();

    if (state.shootReport && state.terrainPatch) {
      const lm = state.shootReport.target_landmark;
      const targetPos = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
      const spanM = state.terrainPatch.span_m || 28000;
      const orbitDist = Math.min(8200, Math.max(3600, spanM * 0.21));
      controls.target.copy(targetPos).add(new THREE.Vector3(0, 260, 0));
      camera.position.copy(targetPos).add(
        new THREE.Vector3(-orbitDist * 0.74, orbitDist * 0.44, -orbitDist * 0.68)
      );
      controls.update();
    }
    syncCameraModeButtons();
    updateSunRaysAndShader();
    wakeRenderLoop(true);
    return;
  }

  if (hudClickModeGroup) hudClickModeGroup.hidden = true;
  viewportStageEl?.classList.add("is-viewfinder");
  viewportStageEl?.classList.toggle("is-webcam-snap", mode === "webcam-snap");
  trailsGroup.visible = false;
  parkTrailsGroup.visible = false;
  quietPinsGroup.visible = false;
  customPinGroup.visible = false;
  recommendedTrailGroup.visible = false;
  lightFieldGroup.visible = false;
  sunBeamsGroup.visible = false;
  camera.near = 0.8;
  applyActiveCameraSurfaceStyle();

  const lm = state.shootReport?.target_landmark;
  if (!lm) {
    syncCameraModeButtons();
    return;
  }

  if (mode === "webcam-snap") {
    const cam =
      state.webcamReport?.cameras?.[state.selectedWebcamIdx] ||
      state.webcamReport?.primary_camera;
    if (!cam || !state.terrainPatch) return;

    const patch = state.terrainPatch;
    const hfovDeg = Math.max(24.0, Math.min(92.0, Number(cam.hfov_deg || 62.0)));
    const hfovRad = (hfovDeg * Math.PI) / 180.0;
    const vfovDeg =
      (2.0 * Math.atan(Math.tan(hfovRad * 0.5) / Math.max(0.45, camera.aspect)) * 180.0) /
      Math.PI;
    camera.fov = Math.max(20.0, Math.min(76.0, vfovDeg));
    camera.updateProjectionMatrix();

    const candWorld = latLonElevToWorld(cam.lat, cam.lon, cam.elev_m);
    const halfSpan = patch.span_m * 0.5;
    const insidePatch =
      Math.abs(candWorld.x) <= halfSpan * 1.15 && Math.abs(candWorld.z) <= halfSpan * 1.15;

    let camWorld;
    if (insidePatch) {
      const clampedX = Math.max(-halfSpan * 0.98, Math.min(halfSpan * 0.98, candWorld.x));
      const clampedZ = Math.max(-halfSpan * 0.98, Math.min(halfSpan * 0.98, candWorld.z));
      const terrY = sampleLocalTerrainY(clampedX, -clampedZ);
      camWorld = new THREE.Vector3(clampedX, Math.max(candWorld.y, terrY + 12.0), clampedZ);
    } else {
      const vp0 =
        state.shootReport?.top_viewpoints?.[Math.max(0, state.selectedVpIndex)] ||
        state.shootReport?.top_viewpoints?.[0];
      if (vp0) {
        camWorld = latLonElevToWorld(vp0.viewpoint_lat, vp0.viewpoint_lon, vp0.viewpoint_elevation_m);
      } else {
        camWorld = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
      }
      const terrY = sampleLocalTerrainY(camWorld.x, -camWorld.z);
      camWorld.y = Math.max(camWorld.y, terrY) + 14.0;
    }

    const lookAzDeg = Number(cam.azimuth_deg ?? state.weatherReport?.sun_azimuth_deg ?? 259.0);
    const tiltDeg = Math.max(-12.0, Math.min(8.0, Number(cam.tilt_deg ?? -1.2)));
    const azRad = (lookAzDeg * Math.PI) / 180.0;
    const tiltRad = (tiltDeg * Math.PI) / 180.0;
    const cosT = Math.cos(tiltRad);
    const dirWorld = new THREE.Vector3(
      Math.sin(azRad) * cosT,
      Math.sin(tiltRad),
      -Math.cos(azRad) * cosT
    ).normalize();

    aimTripodCamera(camWorld, dirWorld, true);

    // Sync solar timeline to the active webcam frame timestamp on historical replays
    const frames = cam.timeline_frames || [];
    const activeFrame =
      (state.selectedWebcamFrameIdx >= 0 && frames[state.selectedWebcamFrameIdx]) ||
      cam.primary_frame;
    if (isPastShootDate(state.date) && activeFrame?.minutes_local != null) {
      state.currentMinutes = Math.max(0, Math.min(1440, Number(activeFrame.minutes_local)));
      timeScrubber.value = String(Math.round(state.currentMinutes));
      syncSliderValue(timeScrubber);
    }
    syncCameraModeButtons();
    updateSunRaysAndShader();

    const posTag = insidePatch ? "EXACT WEBCAM GPS" : "MATCHED AZIMUTH/FOV";
    vfOverlay.hidden = false;
    viewfinderCanopyGroup.visible = false;
    updateViewfinderCanopyBadge(null);
    vfHudReadout.textContent = `WEBCAM SNAP (${posTag}) · ${cam.short_name || cam.camera_id} · Az ${lookAzDeg.toFixed(1)}° (${compassLabel(lookAzDeg)}) · HFOV ${Math.round(hfovDeg)}°`;
    wakeRenderLoop(true);
    return;
  }

  if (mode === "custom-tripod" && state.customTripodReport) {
    const rep = state.customTripodReport;
    const vpWorld = latLonElevToWorld(rep.tripod_lat, rep.tripod_lon, rep.tripod_elevation_m);
    const meshY = Math.max(
      sampleLocalTerrainY(vpWorld.x, -vpWorld.z),
      sampleRenderedTerrainMeshY(vpWorld.x, vpWorld.z)
    );
    vpWorld.y = Math.max(vpWorld.y, meshY) + 2.4;

    const targetWorld = latLonElevToWorld(lm.upper_face_lat, lm.upper_face_lon, lm.upper_face_z_m);
    aimTripodCamera(vpWorld, targetWorld, false);

    vfOverlay.hidden = false;
    syncCameraModeButtons();
    applyViewfinderFocalLength(pickRecommendedPrimeMm(rep.sightline.recommended_focal_length_mm), true);
    updateSunRaysAndShader();
    loadViewfinderCanopyHorizon(rep.tripod_lat, rep.tripod_lon, vpWorld, {
      lat: lm.upper_face_lat ?? lm.summit_lat,
      lon: lm.upper_face_lon ?? lm.summit_lon,
      elevM: lm.upper_face_z_m ?? lm.summit_elevation_m,
      name: lm.name,
    });
    return;
  }

  // First-person tripod mode from VP1, VP2, or VP3
  const vpIdx = parseInt(mode.replace("vp-", ""), 10);
  state.selectedVpIndex = vpIdx;
  highlightSelectedVpCard();

  const vp = state.shootReport?.top_viewpoints?.[vpIdx];
  if (!vp) {
    syncCameraModeButtons();
    return;
  }

  const vpWorld = latLonElevToWorld(
    vp.viewpoint_lat,
    vp.viewpoint_lon,
    vp.viewpoint_elevation_m
  );
  const meshY = Math.max(
    sampleLocalTerrainY(vpWorld.x, -vpWorld.z),
    sampleRenderedTerrainMeshY(vpWorld.x, vpWorld.z)
  );
  vpWorld.y = Math.max(vpWorld.y, meshY) + 2.4;

  const targetWorld = latLonElevToWorld(
    lm.upper_face_lat,
    lm.upper_face_lon,
    lm.upper_face_z_m
  );

  aimTripodCamera(vpWorld, targetWorld, false);

  vfOverlay.hidden = false;
  syncCameraModeButtons();
  applyViewfinderFocalLength(pickRecommendedPrimeMm(vp.sightline.recommended_focal_length_mm), true);
  updateSunRaysAndShader();
  buildTrailsAndSightlines();
  loadViewfinderCanopyHorizon(vp.viewpoint_lat, vp.viewpoint_lon, vpWorld, {
    lat: lm.upper_face_lat ?? lm.summit_lat,
    lon: lm.upper_face_lon ?? lm.summit_lon,
    elevM: lm.upper_face_z_m ?? lm.summit_elevation_m,
    name: lm.name,
  });
}

function selectViewpoint(idx, focusOrbit = true) {
  state.selectedVpIndex = idx;
  inspectorCard.hidden = true;
  disposeObjectTree(customPinGroup);
  highlightSelectedVpCard();
  buildTrailsAndSightlines();

  const vp = state.shootReport?.top_viewpoints?.[idx];
  const lm = state.shootReport?.target_landmark;
  if (focusOrbit && vp && lm) {
    volumetricEngine.invalidateTemporalHistory();
    state.cameraMode = "orbit";
    configureControlsForMode(false);
    if (hudClickModeGroup) hudClickModeGroup.hidden = false;
    viewportStageEl?.classList.remove("is-viewfinder");
    vfOverlay.hidden = true;
    viewfinderCanopyGroup.visible = false;
    updateViewfinderCanopyBadge(null);
    trailsGroup.visible = state.showSightlines;
    customPinGroup.visible = true;
    camera.near = 2.0;
    camera.fov = 48;
    camera.updateProjectionMatrix();
    applyActiveCameraSurfaceStyle();

    const vpWorld = latLonElevToWorld(
      vp.viewpoint_lat,
      vp.viewpoint_lon,
      vp.viewpoint_elevation_m
    );
    const lmWorld = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
    const midPoint = vpWorld.clone().lerp(lmWorld, 0.55);
    controls.target.copy(midPoint);
    camera.position.copy(vpWorld).add(new THREE.Vector3(-900, 1450, 1200));
    controls.update();
    syncCameraModeButtons();
    updateSunRaysAndShader();
  }
}

// ============================================================================
// Render Sidebar Summary, Weather Disclosure & Collapsible VP1..VP3 Cards
// ============================================================================
function highlightSelectedVpCard() {
  document.querySelectorAll(".vp-card").forEach((el, idx) => {
    const isSel = idx === state.selectedVpIndex;
    el.classList.toggle("is-selected", isSel);
    el.setAttribute("aria-expanded", String(isSel));
  });
}

function renderWeatherCard(w) {
  if (!w) return;
  document.getElementById("weather-verdict").textContent = w.verdict;
  document.getElementById("weather-score-badge").textContent = `${w.alpenglow_score} / 100`;
  document.getElementById("weather-recommendation").textContent = String(w.recommendation || "").replace(/`([^`]+)`/g, "$1");

  const summarySub = document.getElementById("weather-summary-sub");
  if (summarySub) {
    summarySub.textContent = `${w.ray_transmittance_pct}% Beam • ${w.temp_sunset_f}°F • 380 km ray corridor`;
  }

  document.getElementById("raypath-azimuth-label").textContent =
    `${w.phase} Ray Corridor: Az ${w.sun_azimuth_deg}° ${w.corridor_direction} (El +${w.sun_elevation_deg}°)`;
  document.getElementById("raypath-trans-pill").textContent =
    `End-to-End Beam: ${w.ray_transmittance_pct}%`;

  // Populate 380 km Curved-Earth Bimodal & Spectral Telemetry (#corridor-bimodal-box)
  const nowcastPillEl = document.getElementById("corridor-nowcast-pill");
  if (nowcastPillEl) {
    if (w.historical_replay?.is_observed_truth && w.nowcast_status?.active) {
      const stId = w.nowcast_status.metar_station?.id || "ABI";
      const raobId = w.nowcast_status.raob_station?.id ? `+${w.nowcast_status.raob_station.id}` : "";
      nowcastPillEl.textContent = `Observed Truth (${stId}${raobId})`;
    } else if ((w.historical_replay?.hindcast_lead_days || 0) > 0) {
      nowcastPillEl.textContent = `+${w.historical_replay.hindcast_lead_days * 24}h Hindcast`;
    } else if (w.nowcast_status?.active) {
      const stId = w.nowcast_status.metar_station?.id || "ABI";
      const wtPct = Math.round((w.nowcast_status.nowcast_blend_weight || 0) * 100);
      nowcastPillEl.textContent = `GOES-18 + ${stId} (${wtPct}%)`;
    } else if (w.inversion_model?.is_historical) {
      nowcastPillEl.textContent = "Historical Archive";
    } else {
      nowcastPillEl.textContent = "6-Station 380 km";
    }
  }
  const directProbEl = document.getElementById("val-direct-beam-prob");
  if (directProbEl) {
    directProbEl.textContent = `${w.direct_beam_probability_pct ?? w.ray_transmittance_pct}%`;
  }
  const quantEl = document.getElementById("val-bimodal-quantiles");
  if (quantEl) {
    const p10 = w.transmittance_p10_pct ?? 0;
    const p50 = w.transmittance_p50_pct ?? w.ray_transmittance_pct;
    const p90 = w.transmittance_p90_pct ?? w.ray_transmittance_pct;
    quantEl.textContent = `${p10} / ${p50} / ${p90}%`;
  }
  const kelvEl = document.getElementById("val-kelvin-canvas");
  if (kelvEl) {
    kelvEl.textContent = `${w.color_temperature_kelvin ?? 2400} K · ${w.canvas_score ?? 50}/100`;
  }
  const blockerEl = document.getElementById("val-dominant-blocker");
  if (blockerEl) {
    const blkLbl = w.corridor_raycast?.dominant_blocker_label || "";
    const blkDist = Math.round(w.corridor_raycast?.dominant_blocker_distance_km || 0);
    if ((w.ray_transmittance_pct ?? 0) >= 65 && (!blkLbl || blkLbl === "clear_corridor")) {
      blockerEl.textContent = "Clear 380 km";
    } else if (!blkLbl || blkLbl === "clear_corridor") {
      blockerEl.textContent = "Clear / Haze";
    } else {
      blockerEl.textContent = `${blkLbl.toUpperCase()} @ ${blkDist} km`;
    }
  }

  // Render continuous 0–380 km distance-vs-altitude cross-section (fallback to legacy 3-station schematic)
  const svg = document.getElementById("raypath-svg");
  const crossSec = Array.isArray(w.corridor_cross_section) ? w.corridor_cross_section : [];
  const stations = w.ray_path_stations || [];
  const nowPillEl = document.getElementById("corridor-nowcast-pill");
  if (nowPillEl) {
    if (w.used_nested_grid) {
      const nHrs = Array.isArray(w.hrrr_bracket_hours) ? w.hrrr_bracket_hours.length : 0;
      nowPillEl.textContent = nHrs > 1 ? `Nested 2D · ${nHrs}h HRRR` : "Nested 2D Grid";
    } else if (Array.isArray(w.corridor_stations_6) && w.corridor_stations_6.length >= 10) {
      nowPillEl.textContent = `${w.corridor_stations_6.length}-Gate Backoff`;
    }
  }

  if (svg && crossSec.length >= 4) {
    const padL = 26;
    const padR = 10;
    const padT = 12;
    const padB = 18;
    const plotW = 360 - padL - padR;
    const plotH = 116 - padT - padB;
    const maxDistKm = Math.max(180, Math.min(380, crossSec[crossSec.length - 1].distance_km || 380));
    const maxAltM = 12500;
    // Far horizon (maxDistKm) on left -> 0 km target on right (incoming sunlight flows left -> right)
    const xOf = (dKm) => padL + plotW * (1.0 - Math.max(0, Math.min(maxDistKm, dKm)) / maxDistKm);
    const yOf = (zM) => padT + plotH * (1.0 - Math.max(0, Math.min(maxAltM, zM)) / maxAltM);

    const colW = Math.max(3.5, (plotW / Math.max(8, crossSec.length - 1)) + 0.9);
    let cloudLayerRects = "";
    const terrainPts = [];
    for (const s of crossSec) {
      const cx = xOf(s.distance_km);
      const rx = cx - colW * 0.5;
      terrainPts.push(`${cx.toFixed(1)},${yOf(s.terrain_asl_m || 0).toFixed(1)}`);

      // High cirrus band (5.8..12.5 km)
      if ((s.high_cf || 0) > 0.04) {
        const yTop = yOf(11500);
        const yBot = yOf(6200);
        const op = Math.min(0.68, 0.12 + s.high_cf * 0.56).toFixed(2);
        cloudLayerRects += `<rect x="${rx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW.toFixed(1)}" height="${(yBot - yTop).toFixed(1)}" fill="rgba(251,191,36,${op})" />`;
      }
      // Mid altocumulus/altostratus band (2.5..5.8 km)
      if ((s.mid_cf || 0) > 0.04) {
        const yTop = yOf(5800);
        const yBot = yOf(2600);
        const op = Math.min(0.74, 0.14 + s.mid_cf * 0.60).toFixed(2);
        cloudLayerRects += `<rect x="${rx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW.toFixed(1)}" height="${(yBot - yTop).toFixed(1)}" fill="rgba(148,163,184,${op})" />`;
      }
      // Low cloud band (1.2..2.5 km)
      if ((s.low_cf || 0) > 0.04) {
        const yTop = yOf(2500);
        const yBot = yOf(Math.max(1200, s.terrain_asl_m || 0));
        if (yBot > yTop + 0.5) {
          const op = Math.min(0.72, 0.14 + s.low_cf * 0.58).toFixed(2);
          cloudLayerRects += `<rect x="${rx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW.toFixed(1)}" height="${(yBot - yTop).toFixed(1)}" fill="rgba(56,189,248,${op})" />`;
        }
      }
      // Sharp boundary-layer marine/valley fog deck (terrain -> bl_top_asl_m)
      if ((s.bl_cf || 0) > 0.04 && (s.bl_top_asl_m || 0) > (s.terrain_asl_m || 0) + 40) {
        const yTop = yOf(s.bl_top_asl_m);
        const yBot = yOf(s.terrain_asl_m || 0);
        const op = Math.min(0.82, 0.22 + s.bl_cf * 0.60).toFixed(2);
        cloudLayerRects += `<rect x="${rx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${colW.toFixed(1)}" height="${Math.max(1.5, yBot - yTop).toFixed(1)}" fill="rgba(45,212,191,${op})" />`;
      }
    }

    // Terrain polygon closed to baseline
    const baseY = yOf(0).toFixed(1);
    const terrainPath = `M ${xOf(crossSec[0].distance_km).toFixed(1)} ${baseY} L ${terrainPts.join(" L ")} L ${xOf(crossSec[crossSec.length - 1].distance_km).toFixed(1)} ${baseY} Z`;

    // Refracted solar ray drawn segment-by-segment colored by Rust live spectral beam_rgb
    let raySegs = "";
    for (let i = 0; i < crossSec.length - 1; i++) {
      const a = crossSec[i];
      const b = crossSec[i + 1];
      const rgb = Array.isArray(b.beam_rgb) ? b.beam_rgb : [1.0, 0.72, 0.25];
      const rC = Math.round(Math.min(255, Math.max(90, rgb[0] * 255 + 45)));
      const gC = Math.round(Math.min(245, Math.max(55, rgb[1] * 235 + 20)));
      const bC = Math.round(Math.min(220, Math.max(30, rgb[2] * 220)));
      const op = Math.max(0.28, Math.min(0.98, 0.24 + (b.cumulative_survival ?? 0.5) * 0.76)).toFixed(2);
      raySegs += `<line x1="${xOf(a.distance_km).toFixed(1)}" y1="${yOf(a.ray_altitude_asl_m).toFixed(1)}" x2="${xOf(b.distance_km).toFixed(1)}" y2="${yOf(b.ray_altitude_asl_m).toFixed(1)}" stroke="rgba(${rC},${gC},${bC},${op})" stroke-width="2.4" stroke-linecap="round" />`;
    }

    // Dominant causal blocker pin (if any)
    let blockerPin = "";
    const cr = w.corridor_raycast || {};
    const blkLbl = String(cr.dominant_blocker_label || "");
    const blkDist = Number(cr.dominant_blocker_distance_km || 0);
    const blkAlt = Number(cr.dominant_blocker_altitude_m || 0);
    const blkLoss = Math.round(Number(cr.dominant_blocker_loss_pct || 0));
    if (blkLbl && blkLbl !== "clear_corridor" && blkLbl !== "clear" && blkLoss >= 8 && blkDist <= maxDistKm) {
      const bx = xOf(blkDist);
      const by = yOf(blkAlt);
      const anchor = bx < 110 ? "start" : bx > 270 ? "end" : "middle";
      const tx = bx < 110 ? bx + 5 : bx > 270 ? bx - 5 : bx;
      blockerPin = `
        <line x1="${bx.toFixed(1)}" y1="${padT}" x2="${bx.toFixed(1)}" y2="${baseY}" stroke="rgba(248,113,113,0.45)" stroke-width="0.9" stroke-dasharray="2,2" />
        <circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="3.6" fill="#f87171" stroke="#0f172a" stroke-width="1" />
        <text x="${tx.toFixed(1)}" y="${Math.max(padT + 8, by - 6).toFixed(1)}" fill="#fecaca" font-size="6.8" font-weight="700" text-anchor="${anchor}">${blkLbl.toUpperCase()} @ ${Math.round(blkDist)}km (-${blkLoss}%)</text>
      `;
    }

    const lmShort = escapeHtmlText((state.landmark || "Target").length > 13 ? `${state.landmark.slice(0, 12)}…` : (state.landmark || "Target"));
    svg.innerHTML = `
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="rgba(15,23,42,0.58)" rx="4" />
      <!-- Altitude reference lines (4 km / 8 km / 12 km ASL) -->
      <line x1="${padL}" y1="${yOf(4000).toFixed(1)}" x2="${360 - padR}" y2="${yOf(4000).toFixed(1)}" stroke="rgba(148,163,184,0.18)" stroke-width="0.6" stroke-dasharray="2,2" />
      <line x1="${padL}" y1="${yOf(8000).toFixed(1)}" x2="${360 - padR}" y2="${yOf(8000).toFixed(1)}" stroke="rgba(148,163,184,0.18)" stroke-width="0.6" stroke-dasharray="2,2" />
      <text x="${padL - 3}" y="${(yOf(12000) + 3).toFixed(1)}" fill="#64748b" font-size="6.2" text-anchor="end">12k</text>
      <text x="${padL - 3}" y="${(yOf(8000) + 2).toFixed(1)}" fill="#64748b" font-size="6.2" text-anchor="end">8km</text>
      <text x="${padL - 3}" y="${(yOf(4000) + 2).toFixed(1)}" fill="#64748b" font-size="6.2" text-anchor="end">4km</text>
      <text x="${padL - 3}" y="${baseY}" fill="#64748b" font-size="6.2" text-anchor="end">0</text>
      <!-- Continuous multi-layer cloud density slabs -->
      ${cloudLayerRects}
      <!-- True SRTM/1m terrain silhouette -->
      <path d="${terrainPath}" fill="rgba(15,23,42,0.92)" stroke="#64748b" stroke-width="1" />
      <!-- Curved refracted solar ray -->
      ${raySegs}
      <circle cx="${xOf(0).toFixed(1)}" cy="${yOf(crossSec[0].ray_altitude_asl_m).toFixed(1)}" r="3.4" fill="#f97316" stroke="#fff7ed" stroke-width="0.8" />
      ${blockerPin}
      <!-- Distance ticks & legend -->
      <text x="${padL + 2}" y="112" fill="#94a3b8" font-size="6.6" font-weight="700">${Math.round(maxDistKm)} km</text>
      <text x="${xOf(maxDistKm * 0.66).toFixed(1)}" y="112" fill="#64748b" font-size="6.4" text-anchor="middle">${Math.round(maxDistKm * 0.66)} km</text>
      <text x="${xOf(maxDistKm * 0.33).toFixed(1)}" y="112" fill="#64748b" font-size="6.4" text-anchor="middle">${Math.round(maxDistKm * 0.33)} km</text>
      <text x="${360 - padR}" y="112" fill="#fde68a" font-size="6.8" font-weight="700" text-anchor="end">0 km ${lmShort}</text>
      <text x="${padL + 3}" y="9" fill="#94a3b8" font-size="5.8">■ Fog  <tspan fill="#38bdf8">■ Low</tspan>  <tspan fill="#cbd5e1">■ Mid</tspan>  <tspan fill="#fbbf24">■ High Cirrus</tspan></text>
    `;
  } else if (svg && stations.length === 3) {
    const [stFar, stMid, st0] = stations;
    svg.innerHTML = `
      <defs>
        <linearGradient id="beamGrad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#fde047" stop-opacity="0.95" />
          <stop offset="55%" stop-color="#fbbf24" stop-opacity="0.9" />
          <stop offset="100%" stop-color="#f97316" stop-opacity="0.95" />
        </linearGradient>
      </defs>
      <path d="M 8 100 L 8 84 L 125 78 L 172 68 L 235 88 L 316 44 L 348 100 Z"
            fill="rgba(30,41,59,0.88)" stroke="#64748b" stroke-width="1.2" />
      <line x1="16" y1="50" x2="172" y2="62" stroke="url(#beamGrad)" stroke-width="3" />
      <line x1="172" y1="62" x2="316" y2="48" stroke="url(#beamGrad)" stroke-width="3" />
      <text x="14" y="109" fill="#94a3b8" font-size="7" font-weight="700">${stFar.distance_km} km Entry</text>
      <text x="168" y="109" fill="#94a3b8" font-size="7" font-weight="700" text-anchor="middle">${stMid.distance_km} km Gate</text>
      <text x="352" y="109" fill="#fde68a" font-size="7" font-weight="700" text-anchor="end">0 km Target</text>
    `;
  }

  // Render Station Summary Cards
  const gridEl = document.getElementById("raypath-stations-grid");
  if (gridEl && stations.length === 3) {
    gridEl.innerHTML = stations
      .map((st, idx) => {
        const badgeText =
          idx === 2 ? `Canvas ${st.canvas_score || 90}%` : `${st.gate_transmittance_pct}% Pass`;
        return `
          <div class="station-mini-card">
            <div class="station-mini-top">
              <span>${st.distance_km} km</span>
              <span class="station-mini-pass">${badgeText}</span>
            </div>
            <div class="station-mini-sub" title="${st.region}">${st.name}</div>
            <div class="station-cloud-pills">
              <div><span>Ray Alt:</span> <strong>${st.ray_altitude_ft.toLocaleString()} ft</strong></div>
              <div><span>High/Mid:</span> <strong>${st.cloud_high_pct}% / ${st.cloud_mid_pct}%</strong></div>
              <div><span>Low Cloud:</span> <strong>${st.cloud_low_pct}%</strong></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // Render Directional Sky-Dome Fire Compass (Primary vs Post-Sunset / Pre-Sunrise Alpenglow)
  const domeCardEl = document.getElementById("skydome-fire-card");
  const domeSvgEl = document.getElementById("skydome-compass-svg");
  const domePillEl = document.getElementById("skydome-best-pill");
  const dome = w.sky_dome_fire;
  if (domeCardEl && domeSvgEl && dome && Array.isArray(dome.sectors) && dome.sectors.length > 0) {
    domeCardEl.hidden = false;
    if (domePillEl) {
      domePillEl.textContent = `Best Burn: ${dome.alpenglow_best_direction || dome.best_direction} (${Math.round(dome.alpenglow_best_score ?? dome.best_fire_score ?? 0)}/100)`;
    }
    const polarXY = (cx, cy, r, azDeg) => {
      const rad = ((azDeg - 90) * Math.PI) / 180;
      return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
    };
    const wedgePath = (cx, cy, rIn, rOut, az0, az1) => {
      const [x0, y0] = polarXY(cx, cy, rOut, az0);
      const [x1, y1] = polarXY(cx, cy, rOut, az1);
      const [x2, y2] = polarXY(cx, cy, rIn, az1);
      const [x3, y3] = polarXY(cx, cy, rIn, az0);
      return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${rOut} ${rOut} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} A ${rIn} ${rIn} 0 0 0 ${x3.toFixed(1)} ${y3.toFixed(1)} Z`;
    };
    const sectorFill = (rgb, score) => {
      const s = Math.max(0, Math.min(100, Number(score || 0))) / 100;
      if (s < 0.08) return "rgba(30,41,59,0.55)";
      const rC = Math.round(Math.min(255, 165 + (rgb?.[0] ?? 0.9) * 90));
      const gC = Math.round(Math.min(220, 48 + (rgb?.[1] ?? 0.45) * 145));
      const bC = Math.round(Math.min(180, 32 + (rgb?.[2] ?? 0.25) * 95));
      return `rgba(${rC},${gC},${bC},${(0.22 + s * 0.74).toFixed(2)})`;
    };
    const renderDial = (cx, cy, title, isAlpenglow) => {
      let out = `<text x="${cx}" y="11" fill="#cbd5e1" font-size="7.2" font-weight="700" text-anchor="middle">${title}</text>`;
      for (const sec of dome.sectors) {
        const sc = isAlpenglow ? sec.alpenglow_fire_score : sec.primary_fire_score;
        const rgb = isAlpenglow ? sec.alpenglow_rgb : sec.primary_rgb;
        const fill = sectorFill(rgb, sc);
        if (sec.ring_km === 0) {
          out += `<circle cx="${cx}" cy="${cy}" r="12" fill="${fill}" stroke="rgba(148,163,184,0.35)" stroke-width="0.7"><title>Overhead: ${Math.round(sc)}/100 (${sec.dominant_band})</title></circle>`;
        } else {
          const rIn = sec.ring_km <= 40 ? 12 : 24;
          const rOut = sec.ring_km <= 40 ? 24 : 36;
          const d = wedgePath(cx, cy, rIn, rOut, sec.azimuth_deg - 22.5, sec.azimuth_deg + 22.5);
          out += `<path d="${d}" fill="${fill}" stroke="rgba(15,23,42,0.75)" stroke-width="0.7"><title>${sec.sector} ${sec.ring_km}km: ${Math.round(sc)}/100 (${sec.dominant_band})</title></path>`;
        }
      }
      // Sun bearing dot on outer rim
      const [sx, sy] = polarXY(cx, cy, 40, w.sun_azimuth_deg || 270);
      out += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="2.8" fill="#fde047" stroke="#0f172a" stroke-width="0.7" />`;
      out += `<text x="${cx}" y="${cy - 39}" fill="#94a3b8" font-size="6.4" text-anchor="middle">N</text>`;
      out += `<text x="${cx + 42}" y="${cy + 2.5}" fill="#94a3b8" font-size="6.4" text-anchor="middle">E</text>`;
      out += `<text x="${cx}" y="${cy + 45}" fill="#94a3b8" font-size="6.4" text-anchor="middle">S</text>`;
      out += `<text x="${cx - 42}" y="${cy + 2.5}" fill="#94a3b8" font-size="6.4" text-anchor="middle">W</text>`;
      return out;
    };
    const elLbl = Number(dome.alpenglow_eval_el_deg ?? -1.8).toFixed(1);
    domeSvgEl.innerHTML =
      renderDial(92, 60, `Golden Hour (${Number(w.sun_elevation_deg || 0).toFixed(1)}°)`, false) +
      renderDial(268, 60, `Alpenglow (${elLbl}°)`, true) +
      `<text x="180" y="108" fill="#64748b" font-size="6" text-anchor="middle">Inner: 0–30 km · Outer: 80 km · Yellow dot: Sun Az</text>`;
  } else if (domeCardEl) {
    domeCardEl.hidden = true;
  }

  document.getElementById("val-lcl-base").textContent =
    `${(w.lcl_cloud_base_ft || 6850).toLocaleString()} ft ASL`;
  document.getElementById("val-visibility").textContent = `${w.visibility_miles} mi`;
  document.getElementById("val-inversion").textContent = `${w.valley_inversion_fog_pct}%`;
  document.getElementById("val-temp-wind").textContent = `${w.temp_sunset_f}°F • ${w.wind_mph} mph`;

  const inv = w.inversion_model;
  if (inv) {
    const hdrEl = document.getElementById("inversion-header-label");
    const clrEl = document.getElementById("inversion-clearance-pill");
    const bandEl = document.getElementById("val-fog-band");
    const dtEl = document.getElementById("val-inv-deltat");
    const csEl = document.getElementById("val-cloud-sea-score");
    const udEl = document.getElementById("val-under-deck-score");

    if (hdrEl) {
      const modeTag = inv.is_historical ? "Historical Archive" : "Live Sounding";
      hdrEl.textContent = inv.is_coastal
        ? `Marine Layer Inversion (${modeTag})`
        : `Valley Radiation Inversion (${modeTag})`;
    }
    if (clrEl) {
      const sign = inv.summit_clearance_ft >= 0 ? "+" : "";
      clrEl.textContent =
        inv.summit_clearance_ft >= 0
          ? `Peak +${inv.summit_clearance_ft.toLocaleString()} ft Above Fog`
          : `Peak ${sign}${inv.summit_clearance_ft.toLocaleString()} ft Inside Deck`;
    }
    if (bandEl) {
      bandEl.textContent = `${inv.fog_base_ft.toLocaleString()} – ${inv.fog_top_ft.toLocaleString()} ft ASL`;
    }
    if (dtEl) {
      const sign = inv.inversion_delta_t_f >= 0 ? "+" : "";
      dtEl.textContent = `${sign}${inv.inversion_delta_t_f}°F (${inv.temp_2m_f}°→${inv.temp_925hpa_f}°F)`;
    }
    if (csEl) {
      csEl.textContent = `${inv.cloud_sea_score} / 100`;
    }
    if (udEl) {
      udEl.textContent = `${inv.under_deck_sunset_score} / 100`;
    }

    const vpWeatherPill = document.getElementById("viewport-weather-pill");
    if (vpWeatherPill) {
      const sign = inv.inversion_delta_t_f >= 0 ? "+" : "";
      const scf = w.spatial_cloud_field;
      const gapCount = scf?.crepuscular_gaps?.length || 0;
      const tauVal = scf?.mean_optical_depth_tau;
      const aiEng = w.ai_ensemble?.selected_engine || w.ai_ensemble?.active_engine || state.weatherEngine;
      const engLabelMap = {
        ensemble: "⚡ Hybrid",
        graphcast: "🧠 AI Forecast",
        hrrr: "🛰️ HRRR",
        ecmwf: "🌍 ECMWF",
        nowcast: "📡 Nowcast",
      };
      const engTag = engLabelMap[aiEng] ? `${engLabelMap[aiEng]} · ` : "";
      const tauTag =
        tauVal !== undefined
          ? ` • 3D τ=${tauVal} (${gapCount} Gap${gapCount === 1 ? "" : "s"})`
          : "";
      vpWeatherPill.textContent = `${engTag}🌤️ ${w.temp_sunset_f}°F · 💨 ${w.wind_mph} mph · ☀️ ${w.alpenglow_score}/100`;
      vpWeatherPill.title = `${engTag}${w.temp_sunset_f}°F • Wind ${w.wind_mph} mph • Fog ${inv.fog_base_ft.toLocaleString()}–${inv.fog_top_ft.toLocaleString()} ft (ΔT ${sign}${inv.inversion_delta_t_f}°F)${tauTag} — Click to inspect 380 km ray corridor`;
    }
  }

  // Render Multi-Model AI Weather Engine & 3D Atmospheric Feel Synthesizer (#ai-ensemble-box)
  const ai = w.ai_ensemble;
  if (ai) {
    const activeEng = ai.selected_engine || ai.active_engine || state.weatherEngine || "ensemble";
    const agreeEl = document.getElementById("ai-ensemble-agreement-pill");
    const archEl = document.getElementById("ai-feel-archetype");
    const noteEl = document.getElementById("ai-feel-note");
    const modelsGrid = document.getElementById("ai-models-comparison-grid");

    if (agreeEl && ai.ensemble_agreement_pct !== undefined) {
      agreeEl.textContent = `${ai.ensemble_agreement_pct}% Agreement`;
    }
    if (archEl && ai.atmospheric_feel_archetype) {
      archEl.textContent = `✨ ${ai.atmospheric_feel_archetype}`;
    }
    if (noteEl && ai.synthesis_note) {
      noteEl.textContent = ai.synthesis_note;
    }

    document.querySelectorAll("#ai-engine-selector-bar [data-weather-engine]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.weatherEngine === activeEng);
    });

    if (modelsGrid && Array.isArray(ai.models)) {
      modelsGrid.innerHTML = ai.models
        .slice(0, 4)
        .map((m) => {
          const isSel = m.id === activeEng;
          const selClass = isSel ? " is-selected-model" : "";
          const lowP = m.low ?? m.cloud_low_pct ?? 0;
          const midP = m.mid ?? m.cloud_mid_pct ?? 0;
          const highP = m.high ?? m.cloud_high_pct ?? 0;
          const shortTitle = m.short_name || m.name;
          const resShort = (m.resolution_3d || m.resolution || "").split("×")[0].trim();
          return `
            <div class="station-mini-card${selClass}" data-select-engine="${m.id}" style="padding: 6px; cursor: pointer;" title="${m.provider || ""} — Click to simulate this model in 3D">
              <div class="station-mini-top" style="font-size: 0.65rem;">
                <span>${shortTitle}</span>
              </div>
              <div class="station-mini-sub" style="font-size: 0.62rem;">${resShort}</div>
              <div class="station-cloud-pills" style="font-size: 0.63rem;">
                <div><span>3D τ</span> <strong>${m.optical_depth_tau}</strong></div>
                <div><span>L/M/H</span> <strong>${lowP}/${midP}/${highP}%</strong></div>
                <div><span>Score</span> <strong>${m.alpenglow_score}/100</strong></div>
              </div>
            </div>
          `;
        })
        .join("");
    }
  }

  // Render 5-Station West -> East Positional 3D Cloud & Fog Transect
  const transectGrid = document.getElementById("spatial-transect-grid");
  const transectPill = document.getElementById("spatial-transect-pill");
  const scf = w.spatial_cloud_field;
  const mcg = w.mesoscale_cloud_grid;
  if (transectGrid && scf?.transect_west_to_east) {
    if (transectPill) {
      const gapCount = scf?.crepuscular_gaps?.length || 0;
      const gSize = mcg?.grid_size || 64;
      const tauStr = scf?.mean_optical_depth_tau !== undefined ? ` • τ=${scf.mean_optical_depth_tau} (${gapCount} Gaps)` : "";
      transectPill.textContent = `Wind ${Math.round(scf.wind_dir_deg || 295)}° • ${gSize}×${gSize} (1.75 km)${tauStr}`;
    }
    transectGrid.innerHTML = scf.transect_west_to_east
      .map((pt) => {
        const shortLoc = pt.label.replace("11km W ", "").replace("5.5km W ", "").replace("0km ", "").replace("5.5km E ", "").replace("11km E ", "");
        const distTag = pt.east_km === 0 ? "0km" : pt.east_km < 0 ? `${pt.east_km}km W` : `+${pt.east_km}km E`;
        const lowPct = pt.low_cloud_pct ?? pt.cloud_low_pct ?? 0;
        const midPct = pt.mid_cloud_pct ?? pt.cloud_mid_pct ?? 0;
        const hiPct = pt.high_cloud_pct ?? pt.cloud_high_pct ?? 0;
        return `
          <div class="station-mini-card" style="padding: 6px 6px;">
            <div class="station-mini-top" style="font-size: 0.66rem;">
              <span>${distTag}</span>
              <span class="station-mini-pass">${lowPct}%Fog</span>
            </div>
            <div class="station-mini-sub" style="font-size: 0.65rem;">${shortLoc}</div>
            <div class="station-cloud-pills" style="font-size: 0.64rem;">
              <div><span>Top:</span> <strong>${pt.fog_top_ft.toLocaleString()}ft</strong></div>
              <div><span>RH975:</span> <strong>${pt.rh_975_pct}%</strong></div>
              <div><span>Mid/Hi:</span> <strong>${midPct}/${hiPct}%</strong></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  state.activeAtmosphericLayers = w.atmospheric_layers || null;
  renderUnifiedAtmosphereStack(state.activeAtmosphericLayers);
  renderHistoricalReplayPanel(w);
  renderAstroCard(w, state.shootReport);
  updateViewfinderReadout();
  syncBriefVerdictHero(w);
}

let _lastArchetypeUiKey = "";
let _lastChaptersRenderKey = "";
let _lastRibbonRenderKey = "";
let _cachedRibbonSlices = [];
let _archetypeDelegationBound = false;

const CHAPTER_SHORT_ARCH_LABEL = {
  giant_softbox: "Overcast",
  clearing_storm: "Storm",
  atmospheric_diffusion: "Mist",
  high_thin_veil: "Veil",
  filtered_gold: "Gold",
  blue_hour: "Blue",
  harsh_sun: "Sun",
};

function computeArchetypeDistAtMinute(minutes) {
  const wr = state.weatherReport;
  const inv = wr?.inversion_model || {};
  const lmElevFt =
    state.shootReport?.target_landmark?.summit_elevation_ft ??
    inv.target_elev_ft ??
    (state.terrainPatch?.max_elevation_m ? state.terrainPatch.max_elevation_m * 3.28084 : 1500);

  if (wr?.light_archetypes?.probabilities) {
    const phaseKey = String(wr.phase || "sunset").toLowerCase().includes("sunrise") ? "sunrise" : "sunset";
    const win = state.shootReport?.golden_hour_windows?.find((g) => g.phase.toLowerCase().includes(phaseKey));
    const peakMin = win ? parseHHMMToMinutes(win.peak_time_local) : null;
    if (peakMin != null && Math.abs(minutes - peakMin) <= 8) {
      return wr.light_archetypes;
    }
  }

  const { elevationDeg } = getSolarAnglesAtMinutes(minutes);
  const hm = sampleHourlyMetAtMinutes(minutes);
  if (hm) {
    return computeClientLightArchetypes({
      sunElDeg: elevationDeg,
      p10Pct: hm.p10Pct,
      p50Pct: hm.p50Pct,
      p90Pct: hm.p90Pct,
      cloudLowPct: hm.cloudLowPct,
      cloudMidPct: hm.cloudMidPct,
      cloudHighPct: hm.cloudHighPct,
      fogPct: hm.fogPct,
      fogTopFt: hm.fogTopFt,
      targetElevFt: lmElevFt,
      canvasGlowScore: hm.canvasGlow,
      aod550: hm.aod550,
      highOpticalDepth: hm.highOpticalDepth,
      inversionDeltaTF: inv.inversion_delta_t_f ?? 0,
      visibilityMiles: hm.visibilityMiles,
      rhPct: hm.rhPct,
      directBeamPct: hm.directBeamPct,
      isCoastal: Boolean(inv.is_coastal),
    });
  }
  return computeClientLightArchetypes({
    sunElDeg: elevationDeg,
    p10Pct: 88,
    p50Pct: 92,
    p90Pct: 96,
    cloudLowPct: 0,
    cloudMidPct: 0,
    cloudHighPct: 0,
    fogTopFt: 0,
    targetElevFt: lmElevFt,
    canvasGlowScore: 20,
    aod550: 0.06,
  });
}

function getDayLightChapters() {
  const wr = state.weatherReport;
  if (Array.isArray(wr?.light_chapters) && wr.light_chapters.length >= 4) {
    return wr.light_chapters;
  }

  // Deterministic client-side solar-ephemeris chapters while weather corridor loads
  const samples = [];
  for (let m = 0; m < 1440; m += 4) {
    const { azimuthDeg, elevationDeg } = getSolarAnglesAtMinutes(m);
    samples.push({ m, az: azimuthDeg, el: elevationDeg });
  }
  const noon = samples.reduce((best, s) => (s.el > best.el ? s : best), samples[0]);
  const am = samples.filter((s) => s.m <= noon.m);
  const pm = samples.filter((s) => s.m >= noon.m);

  const pickWindow = (pool, elLo, elHi, targetEl, fallbackMin) => {
    const hits = pool.filter((s) => s.el >= elLo && s.el <= elHi);
    if (hits.length) {
      const peak = hits.reduce((best, s) => (Math.abs(s.el - targetEl) < Math.abs(best.el - targetEl) ? s : best), hits[0]);
      return { start: hits[0].m, peak: peak.m, end: hits[hits.length - 1].m, az: peak.az, el: peak.el };
    }
    const peak = pool.reduce((best, s) => (Math.abs(s.m - fallbackMin) < Math.abs(best.m - fallbackMin) ? s : best), pool[0] || { m: fallbackMin, az: 180, el: 0 });
    return { start: Math.max(0, peak.m - 24), peak: peak.m, end: Math.min(1438, peak.m + 24), az: peak.az, el: peak.el };
  };

  const sr = am.reduce((best, s) => (Math.abs(s.el) < Math.abs(best.el) ? s : best), am[0] || { m: 390, el: 0 });
  const ss = pm.reduce((best, s) => (Math.abs(s.el) < Math.abs(best.el) ? s : best), pm[0] || { m: 1050, el: 0 });

  const specs = [
    { id: "dawn_blue", label: "Dawn Blue", full_label: "Dawn Blue Hour", w: pickWindow(am, -8.5, -1.5, -5.0, Math.max(0, sr.m - 30)) },
    { id: "morning_gold", label: "AM Gold", full_label: "Morning Golden Hour", w: pickWindow(am, -0.8, 10.0, 3.0, Math.min(700, sr.m + 22)) },
    { id: "midday", label: "Midday", full_label: "Midday Light", w: pickWindow(samples, 10.0, 90.0, noon.el, noon.m) },
    { id: "evening_gold", label: "PM Gold", full_label: "Evening Golden Hour", w: pickWindow(pm, -0.8, 10.0, 3.0, Math.max(740, ss.m - 22)) },
    { id: "dusk_blue", label: "Dusk Blue", full_label: "Dusk Blue Hour", w: pickWindow(pm, -8.5, -1.5, -5.0, Math.min(1438, ss.m + 30)) },
  ];

  return specs.map(({ id, label, full_label, w }) => {
    const dist = computeArchetypeDistAtMinute(w.peak);
    return {
      id,
      label,
      full_label,
      start_minutes: w.start,
      peak_minutes: w.peak,
      end_minutes: w.end,
      start_local: formatMinutesToHHMM(w.start),
      peak_local: formatMinutesToHHMM(w.peak),
      end_local: formatMinutesToHHMM(w.end),
      sun_az_deg: Math.round(w.az * 10) / 10,
      sun_el_deg: Math.round(w.el * 10) / 10,
      light_archetypes: {
        probabilities: dist.probabilities,
        dominant_id: dist.dominant_id,
        dominant_pct: dist.dominant_pct,
        viable_ids: dist.viable_ids,
      },
    };
  });
}

function getActiveLightChapter(minutes, chapters) {
  if (!Array.isArray(chapters) || !chapters.length) return null;
  // First check strict containment; when golden/blue touches midday boundary, prefer the narrower golden/blue chapter
  const strictMatches = chapters.filter((ch) => minutes >= ch.start_minutes && minutes <= ch.end_minutes);
  if (strictMatches.length === 1) return strictMatches[0];
  if (strictMatches.length > 1) {
    strictMatches.sort((a, b) => (a.end_minutes - a.start_minutes) - (b.end_minutes - b.start_minutes));
    return strictMatches[0];
  }
  // If between adjacent solar chapters (small transition gap), snap to nearest within 24 min
  let best = null;
  let bestDist = Infinity;
  for (const ch of chapters) {
    const d = Math.min(Math.abs(minutes - ch.start_minutes), Math.abs(minutes - ch.end_minutes));
    if (d < bestDist) {
      bestDist = d;
      best = ch;
    }
  }
  return bestDist <= 24 ? best : null;
}

function jumpToLightChapter(chapterId) {
  const chapters = getDayLightChapters();
  const ch = chapters.find((c) => c.id === chapterId);
  if (!ch) return;

  state.pinnedArchetypeId = null;
  _lastArchetypeUiKey = "";
  _lastHybridGodRaysKey = "";
  state.currentMinutes = Math.max(0, Math.min(1440, Number(ch.peak_minutes)));
  if (timeScrubber) {
    timeScrubber.value = String(Math.round(state.currentMinutes));
    syncSliderValue(timeScrubber);
  }
  if (chapterId === "morning_gold" || chapterId === "dawn_blue") {
    markActiveTimePreset?.(document.getElementById("btn-jump-sunrise"));
  } else if (chapterId === "evening_gold") {
    markActiveTimePreset?.(document.getElementById("btn-jump-sunset"));
  } else if (chapterId === "dusk_blue") {
    markActiveTimePreset?.(document.getElementById("btn-jump-bluehour"));
  } else {
    markActiveTimePreset?.(null);
  }
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

function renderLightChaptersStrip(minutes) {
  const stripEl = document.getElementById("light-chapters-strip");
  const rangeEl = document.getElementById("active-chapter-window");
  if (!stripEl) return;

  const chapters = getDayLightChapters();
  const activeCh = getActiveLightChapter(minutes, chapters);
  if (rangeEl) {
    if (activeCh) {
      rangeEl.textContent = `${activeCh.label} · ${activeCh.start_local}–${activeCh.end_local}`;
      rangeEl.title = `${activeCh.full_label} · ${activeCh.start_local}–${activeCh.end_local}`;
    } else {
      const { elevationDeg } = getSolarAnglesAtMinutes(minutes);
      rangeEl.textContent =
        elevationDeg < -12
          ? `Astronomical Night · ${formatMinutesToHHMM(minutes)}`
          : `Transition · ${formatMinutesToHHMM(minutes)}`;
    }
  }

  const activeId = activeCh?.id || "";
  const hasWeather = Boolean(state.weatherReport);
  const key = `${hasWeather ? "live" : state.weatherLoadState}|${activeId}|${chapters
    .map((c) => {
      const a = c.light_archetypes || {};
      const pct = a.dominant_pct ?? a.dominant_probability_pct ?? (a.probabilities?.[a.dominant_id] || 0);
      return `${c.id}:${c.peak_minutes}:${a.dominant_id}:${pct}`;
    })
    .join(",")}`;
  if (key === _lastChaptersRenderKey) return;
  _lastChaptersRenderKey = key;

  stripEl.innerHTML = chapters
    .map((ch) => {
      const isAct = ch.id === activeId;
      if (!hasWeather) {
        const statusTxt = state.weatherLoadState === "error" ? "No forecast" : "Loading…";
        const tip = `${ch.full_label} (${ch.start_local}–${ch.end_local}) · ${statusTxt}`;
        return `
          <button
            type="button"
            class="light-chapter-btn${isAct ? " is-active" : ""}"
            data-chapter-jump="${escapeHtmlText(ch.id)}"
            aria-pressed="${isAct ? "true" : "false"}"
            title="${escapeHtmlText(tip)}"
            style="--chap-col:#64748b;"
          >
            <span class="light-chapter-name">${escapeHtmlText(ch.label)}</span>
            <span class="light-chapter-time">${escapeHtmlText(ch.peak_local)}</span>
            <span class="light-chapter-odds">${statusTxt}</span>
          </button>`;
      }
      const arch = ch.light_archetypes || {};
      const domId = arch.dominant_id || "filtered_gold";
      const domPct = arch.dominant_pct ?? arch.dominant_probability_pct ?? (arch.probabilities?.[domId] || 0);
      const meta = getArchetypeMeta(domId);
      const shortArch = CHAPTER_SHORT_ARCH_LABEL[domId] || meta.short_name;
      const tip = `${ch.full_label} (${ch.start_local}–${ch.end_local}) · ${meta.name} ${domPct}%`;
      return `
        <button
          type="button"
          class="light-chapter-btn${isAct ? " is-active" : ""}"
          data-chapter-jump="${escapeHtmlText(ch.id)}"
          aria-pressed="${isAct ? "true" : "false"}"
          title="${escapeHtmlText(tip)}"
          style="--chap-col:${escapeHtmlText(meta.accent_hex)};"
        >
          <span class="light-chapter-name">${escapeHtmlText(ch.label)}</span>
          <span class="light-chapter-time">${escapeHtmlText(ch.peak_local)}</span>
          <span class="light-chapter-odds">${escapeHtmlText(shortArch)} ${domPct}%</span>
        </button>`;
    })
    .join("");
}

function renderTimelineArchetypeRibbon() {
  const canvas = document.getElementById("timeline-archetype-ribbon");
  const ticksEl = document.getElementById("timeline-ribbon-ticks");
  if (!canvas) return;

  const wr = state.weatherReport;
  const chapters = getDayLightChapters();
  const ribbonKey = [
    state.landmark,
    state.date,
    wr ? `${wr.phase}|${wr.source}|${wr.hourly_timeline?.length || 0}` : `pending:${state.weatherLoadState}`,
    chapters
      .map((c) => {
        const a = c.light_archetypes || {};
        const pct = a.dominant_pct ?? a.dominant_probability_pct ?? (a.probabilities?.[a.dominant_id] || 0);
        return `${c.peak_minutes}:${a.dominant_id}:${pct}`;
      })
      .join(","),
  ].join("||");
  if (ribbonKey === _lastRibbonRenderKey) return;
  _lastRibbonRenderKey = ribbonKey;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Never paint fake clear-sky golden bars while real NWP weather is still syncing
  if (!wr) {
    ctx.fillStyle = "rgba(100, 116, 139, 0.35)";
    ctx.fillRect(0, 0, W, H);
    _cachedRibbonSlices = [];
    return;
  }

  // Sample 144 slices across 0..1440 min (every 10 minutes) for smooth stacked 100% archetype bands
  const nSlices = 144;
  const stepMin = 1440 / nSlices;
  const slices = [];
  const sliceW = W / nSlices;

  for (let i = 0; i < nSlices; i++) {
    const m = (i + 0.5) * stepMin;
    const { elevationDeg } = getSolarAnglesAtMinutes(m);
    const dist = computeArchetypeDistAtMinute(m);
    const probs = dist.probabilities || {};
    slices.push({ m, el: elevationDeg, dist });

    // Sort descending so dominant archetype occupies the main vertical core & secondary viable scenarios stack cleanly
    const ordered = [...LIGHT_ARCHETYPE_ORDER].sort((a, b) => (probs[b] || 0) - (probs[a] || 0));
    const x0 = Math.floor(i * sliceW);
    const x1 = Math.ceil((i + 1) * sliceW);
    const w = Math.max(1, x1 - x0);
    let yCursor = H;

    for (const aid of ordered) {
      const pct = Number(probs[aid]) || 0;
      if (pct <= 0) continue;
      const segH = (pct / 100) * H;
      const yTop = Math.max(0, yCursor - segH);
      const meta = getArchetypeMeta(aid);
      ctx.fillStyle = meta.accent_hex;
      ctx.fillRect(x0, yTop, w, Math.max(1, yCursor - yTop));
      yCursor = yTop;
    }

    // Subtle deep-night dimming (el < -11 deg) so Dawn Blue, Gold, Midday, and Dusk Blue glow cleanly
    if (elevationDeg < -10.5) {
      const nightDim = Math.min(0.68, ((-10.5 - elevationDeg) / 14.0) * 0.68);
      ctx.fillStyle = `rgba(6, 10, 22, ${nightDim.toFixed(3)})`;
      ctx.fillRect(x0, 0, w, H);
    }
  }
  _cachedRibbonSlices = slices;

  // Draw crisp vertical hairline ticks on the ribbon for key solar chapter peaks
  const markerColors = {
    dawn_blue: "rgba(165, 180, 252, 0.75)",
    morning_gold: "rgba(253, 230, 138, 0.85)",
    midday: "rgba(255, 255, 255, 0.35)",
    evening_gold: "rgba(253, 230, 138, 0.85)",
    dusk_blue: "rgba(165, 180, 252, 0.75)",
  };
  for (const ch of chapters) {
    const px = Math.round((ch.peak_minutes / 1440) * W);
    ctx.fillStyle = markerColors[ch.id] || "rgba(255,255,255,0.4)";
    ctx.fillRect(px, 0, 1.5, H);
  }

  // Render subtle tick labels below the ribbon
  if (ticksEl) {
    const se = wr?.sun_events;
    const amGold = chapters.find((c) => c.id === "morning_gold");
    const midday = chapters.find((c) => c.id === "midday");
    const pmGold = chapters.find((c) => c.id === "evening_gold");
    const duskBlue = chapters.find((c) => c.id === "dusk_blue");
    const dawnBlue = chapters.find((c) => c.id === "dawn_blue");

    const tickItems = [
      { min: se?.dawn_blue_min ?? dawnBlue?.peak_minutes ?? 360, lbl: "", dot: "#6366f1" },
      { min: se?.sunrise_min ?? amGold?.peak_minutes ?? 420, lbl: amGold?.peak_local || "Rise", dot: "#f59e0b" },
      { min: se?.solar_noon_min ?? midday?.peak_minutes ?? 720, lbl: "12:00", dot: "" },
      { min: se?.sunset_min ?? pmGold?.peak_minutes ?? 1020, lbl: pmGold?.peak_local || "Set", dot: "#f59e0b" },
      { min: se?.dusk_blue_min ?? duskBlue?.peak_minutes ?? 1060, lbl: "", dot: "#6366f1" },
    ];
    ticksEl.innerHTML = tickItems
      .map((tk) => {
        const leftPct = Math.max(4, Math.min(96, (tk.min / 1440) * 100));
        const dotHtml = tk.dot ? `<span class="timeline-tick-dot" style="background:${tk.dot};"></span>` : "";
        return `<span class="timeline-tick" style="left:${leftPct.toFixed(1)}%;">${dotHtml}${escapeHtmlText(tk.lbl)}</span>`;
      })
      .join("");
  }
}

function selectForecastRealization(realization) {
  const next = realization === "p10" || realization === "p90" ? realization : "p50";
  state.forecastRealization = next;
  state.pinnedArchetypeId = null;
  _lastArchetypeUiKey = "";
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

function selectLightArchetype(archetypeIdOrNull) {
  if (archetypeIdOrNull === "p10" || archetypeIdOrNull === "p50" || archetypeIdOrNull === "p90") {
    selectForecastRealization(archetypeIdOrNull);
    return;
  }
  state.forecastRealization = "p50";
  state.pinnedArchetypeId =
    archetypeIdOrNull && LIGHT_ARCHETYPE_META[archetypeIdOrNull]
      ? archetypeIdOrNull
      : null;
  _lastArchetypeUiKey = "";
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

function bindArchetypeSwitcherEvents() {
  if (_archetypeDelegationBound) return;
  _archetypeDelegationBound = true;

  const autoBtn = document.getElementById("btn-archetype-auto");
  autoBtn?.addEventListener("click", () => selectForecastRealization("p50"));

  const onRealizationClick = (e) => {
    const retryBtn = e.target.closest("[data-weather-retry]");
    if (retryBtn) {
      const phase = state.currentMinutes < 12 * 60 ? "sunrise" : "sunset";
      fetchWeatherForCorridor(phase);
      return;
    }
    const rBtn = e.target.closest("[data-realization]");
    if (rBtn) {
      selectForecastRealization(rBtn.dataset.realization);
      return;
    }
    const btn = e.target.closest("[data-archetype-action]");
    if (!btn) return;
    const act = btn.dataset.archetypeAction;
    if (act === "auto" || act === "p50") {
      selectForecastRealization("p50");
    } else if (act === "p10" || act === "p90") {
      selectForecastRealization(act);
    }
  };

  document.getElementById("scenario-cards-list")?.addEventListener("click", onRealizationClick);
  document.getElementById("viewport-scenario-pills")?.addEventListener("click", onRealizationClick);
  document.getElementById("light-chapters-strip")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-chapter-jump]");
    if (!btn) return;
    jumpToLightChapter(btn.dataset.chapterJump);
  });

  // Live hover preview tooltip over the 24-hour probability ribbon
  const scrubberEl = document.getElementById("time-scrubber");
  const tipEl = document.getElementById("timeline-hover-tip");
  if (scrubberEl && tipEl) {
    scrubberEl.addEventListener("pointermove", (e) => {
      if (!_cachedRibbonSlices.length) return;
      const rect = scrubberEl.getBoundingClientRect();
      if (rect.width <= 0) return;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const hoverMin = Math.round(frac * 1440);
      const idx = Math.max(0, Math.min(_cachedRibbonSlices.length - 1, Math.floor(frac * _cachedRibbonSlices.length)));
      const sl = _cachedRibbonSlices[idx];
      if (!sl?.dist) return;
      const domId = sl.dist.dominant_id;
      const domPct = sl.dist.dominant_pct ?? sl.dist.probabilities?.[domId] ?? 0;
      const meta = getArchetypeMeta(domId);
      const ch = getActiveLightChapter(hoverMin, getDayLightChapters());
      const chPrefix = ch ? `${ch.label} · ` : "";
      tipEl.textContent = `${formatMinutesToHHMM(hoverMin)} · ${chPrefix}${meta.name} ${domPct}%`;
      tipEl.style.left = `${(Math.max(0.08, Math.min(0.92, frac)) * 100).toFixed(1)}%`;
      tipEl.hidden = false;
    });
    scrubberEl.addEventListener("pointerleave", () => {
      tipEl.hidden = true;
    });
  }
}

function renderLightArchetypeScenarioUI(dist, activeId, hourlyMet = null, physState = null) {
  if (!dist || !dist.probabilities) return;
  bindArchetypeSwitcherEvents();
  renderLightChaptersStrip(state.currentMinutes);
  renderTimelineArchetypeRibbon();

  const realKey = state.forecastRealization || "p50";
  const isExpected = realKey === "p50";
  const timeTxt = formatMinutesToHHMM(state.currentMinutes);
  const probs = dist.probabilities;
  const rankedIds =
    Array.isArray(dist.ranked_ids) && dist.ranked_ids.length === 7
      ? dist.ranked_ids
      : [...LIGHT_ARCHETYPE_ORDER].sort((a, b) => (probs[b] || 0) - (probs[a] || 0));

  const phys =
    physState ||
    state.activePhysicalAtmo ||
    computePhysicalAtmosphereState(
      state.currentMinutes,
      getSolarAnglesAtMinutes(state.currentMinutes).elevationDeg,
      hourlyMet,
      realKey
    );

  const uiKey = `${state.weatherLoadState}|${state.weatherErrorMsg}|${state.weatherReport?.data_provenance?.trust_badge || ""}|${realKey}|${activeId}|${timeTxt}|${phys.beamPct}|${phys.lowPct}/${phys.midPct}/${phys.highPct}|${rankedIds.map((k) => `${k}:${probs[k]}`).join(",")}`;
  if (uiKey === _lastArchetypeUiKey) return;
  _lastArchetypeUiKey = uiKey;

  const activeMeta = getArchetypeMeta(activeId);
  const secondaryId = rankedIds[1];
  const secondaryPct = secondaryId ? probs[secondaryId] || 0 : 0;
  const secondaryMeta = secondaryId ? getArchetypeMeta(secondaryId) : null;
  const mixHeadline =
    secondaryMeta && secondaryPct >= 20
      ? `${activeMeta.name} + ${secondaryMeta.short_name || secondaryMeta.name}`
      : activeMeta.name;

  // 1. Header row (P10/P50/P90 Realization + Blended Light Mix + time chip + P50 reset)
  const dotEl = document.getElementById("archetype-active-dot");
  if (dotEl) {
    const dotCol =
      state.weatherLoadState === "error"
        ? "#ef4444"
        : state.weatherLoadState === "loading" && !state.weatherReport
          ? "#64748b"
          : activeMeta.accent_hex;
    dotEl.style.background = dotCol;
    dotEl.style.boxShadow = `0 0 8px ${dotCol}88`;
  }
  const modeLabelEl = document.getElementById("archetype-mode-label");
  if (modeLabelEl) {
    if (state.weatherLoadState === "error" && !state.weatherReport) {
      modeLabelEl.textContent = "Forecast unavailable";
    } else if (state.weatherLoadState === "loading" && !state.weatherReport) {
      modeLabelEl.textContent = "Syncing HRRR 3 km + GOES…";
    } else {
      modeLabelEl.textContent = mixHeadline;
      modeLabelEl.title = `${realKey.toUpperCase()} · ${mixHeadline}`;
    }
  }
  const timeChipEl = document.getElementById("archetype-time-chip");
  if (timeChipEl) timeChipEl.textContent = timeTxt;

  const autoBtnEl = document.getElementById("btn-archetype-auto");
  if (autoBtnEl) {
    autoBtnEl.classList.toggle("is-active", isExpected);
    autoBtnEl.classList.toggle("is-reset-cta", !isExpected);
    autoBtnEl.textContent = isExpected ? "P50" : "↺ P50";
    autoBtnEl.setAttribute("aria-pressed", String(isExpected));
  }

  // 2. Physical Forecast Realization Switcher (P10 Thicker | P50 Expected | P90 Clearer) + Honest Provenance Strip
  const { elevationDeg } = getSolarAnglesAtMinutes(state.currentMinutes);
  const realStates = {
    p10: realKey === "p10" ? phys : computePhysicalAtmosphereState(state.currentMinutes, elevationDeg, hourlyMet, "p10"),
    p50: realKey === "p50" ? phys : computePhysicalAtmosphereState(state.currentMinutes, elevationDeg, hourlyMet, "p50"),
    p90: realKey === "p90" ? phys : computePhysicalAtmosphereState(state.currentMinutes, elevationDeg, hourlyMet, "p90"),
  };

  const realSpecs = [
    { id: "p10", badge: "P10", sub: "Thicker", st: realStates.p10 },
    { id: "p50", badge: "P50", sub: "Expected", st: realStates.p50 },
    { id: "p90", badge: "P90", sub: "Clearer", st: realStates.p90 },
  ];

  const cardsEl = document.getElementById("scenario-cards-list");
  if (cardsEl) {
    if (state.weatherLoadState === "error" && !state.weatherReport) {
      cardsEl.innerHTML = `
        <div class="weather-status-banner is-error">
          <div class="weather-status-text">
            <strong>Live weather forecast unavailable</strong>
            <span>${escapeHtmlText(state.weatherErrorMsg || "Upstream weather feed did not respond. No fake forecast is shown.")}</span>
          </div>
          <button type="button" class="btn-subtle btn-xs" data-weather-retry="1">Retry</button>
        </div>`;
    } else if (state.weatherLoadState === "loading" && !state.weatherReport) {
      cardsEl.innerHTML = `
        <div class="scenario-card-skeleton">Syncing live NOAA HRRR 3 km + GOES satellite + 380 km solar corridor…</div>`;
    } else {
      const cardsHtml = realSpecs
        .map(({ id, badge, sub, st }) => {
          const domId = st.lightMix?.dominant_id || "filtered_gold";
          const domMeta = getArchetypeMeta(domId);
          const isAct = id === realKey;
          const shortLbl = CHAPTER_SHORT_ARCH_LABEL[domId] || domMeta.short_name;
          const tip = `${badge} ${sub}: Corridor beam ${st.beamPct}%, Clouds ${st.lowPct}%L / ${st.midPct}%M / ${st.highPct}%H, Fog ${st.fogTopFt} ft`;
          return `
            <button
              type="button"
              class="realization-card${isAct ? " is-active" : ""}"
              data-realization="${id}"
              aria-pressed="${isAct ? "true" : "false"}"
              title="${escapeHtmlText(tip)}"
              style="--real-col:${escapeHtmlText(domMeta.accent_hex)};"
            >
              <span class="realization-top">
                <span class="realization-badge">${badge}</span>
                <span class="realization-sub">${sub}</span>
              </span>
              <span class="realization-beam">Beam ${st.beamPct}%</span>
              <span class="realization-mix">
                <span class="realization-dot" style="background:${escapeHtmlText(domMeta.accent_hex)};"></span>
                <span>${escapeHtmlText(shortLbl)}</span>
              </span>
            </button>`;
        })
        .join("");

      const prov = state.weatherReport?.data_provenance || {};
      const provBadge = prov.trust_badge || prov.nwp_source || state.weatherReport?.source || "Live NWP";
      const provPrefix = prov.is_live === false ? "Replay" : "Live";
      const provClass = prov.is_live === false ? "is-replay" : "is-live";
      const provenanceHtml = `
        <div class="atmo-provenance-strip ${provClass}" title="${escapeHtmlText(prov.nwp_source || provBadge)}">
          <span class="prov-dot" aria-hidden="true"></span>
          <span class="prov-tag">${provPrefix}</span>
          <span class="prov-models">${escapeHtmlText(provBadge)}</span>
        </div>`;

      const telemetryHtml = `
        <div class="atmo-telemetry-strip" title="Continuous physical parameters driving the live 3D volumetric clouds &amp; terrain shader">
          <span>Beam <strong>${phys.beamPct}%</strong></span>
          <span>Clouds <strong>${phys.lowPct}L · ${phys.midPct}M · ${phys.highPct}H</strong></span>
          <span>Vis <strong>${phys.visMi}mi</strong></span>
          <span>AOD <strong>${phys.aod550.toFixed(2)}</strong></span>
        </div>`;

      cardsEl.innerHTML = `<div class="realization-grid">${cardsHtml}</div>${telemetryHtml}${provenanceHtml}`;
    }
  }

  // 3. Active Field Reference (Shadow Edge, Contrast, Color Cast, Best For, Tactical Lever)
  const fr = activeMeta.field_reference || {};
  const shadowEl = document.getElementById("ref-shadow-edge");
  const contrastEl = document.getElementById("ref-contrast");
  const colorEl = document.getElementById("ref-color-cast");
  const bestEl = document.getElementById("ref-best-for");
  const leverEl = document.getElementById("ref-tactical-lever");
  if (shadowEl) shadowEl.textContent = fr.shadow_edge || "--";
  if (contrastEl) contrastEl.textContent = fr.contrast || "--";
  if (colorEl) colorEl.textContent = fr.color_cast || "--";
  if (bestEl) bestEl.textContent = fr.best_for || "--";
  if (leverEl) leverEl.textContent = fr.tactical_lever || "--";

  // 4. Collapsible Holistic Light Mix Breakdown Bar (100% continuous composition)
  const totalPct = LIGHT_ARCHETYPE_ORDER.reduce((acc, k) => acc + (Number(probs[k]) || 0), 0);
  const sumEl = document.getElementById("archetype-sum-label");
  if (sumEl) sumEl.textContent = `${totalPct}%`;

  const stackedBarEl = document.getElementById("archetype-stacked-bar");
  if (stackedBarEl) {
    stackedBarEl.innerHTML = rankedIds
      .filter((k) => (probs[k] || 0) > 0)
      .map((k) => {
        const meta = getArchetypeMeta(k);
        const pct = probs[k] || 0;
        return `<span class="archetype-stacked-seg" style="width:${pct}%;background:${escapeHtmlText(meta.accent_hex)};" title="${escapeHtmlText(meta.name)} ${pct}%"></span>`;
      })
      .join("");
  }

  const all7El = document.getElementById("archetype-all7-list");
  if (all7El) {
    all7El.innerHTML = rankedIds
      .map((k) => {
        const meta = getArchetypeMeta(k);
        const pct = probs[k] || 0;
        const isDom = k === activeId;
        return `
          <div
            class="archetype-all7-row is-readonly${isDom ? " is-active" : ""}"
            title="${escapeHtmlText(meta.name)} contributes ${pct}% to this continuous light mix"
          >
            <span class="archetype-all7-dot" style="background:${escapeHtmlText(meta.accent_hex)};"></span>
            <span class="archetype-all7-name">${escapeHtmlText(meta.name)}</span>
            <span class="archetype-all7-track"><span class="archetype-all7-fill" style="width:${pct}%;background:${escapeHtmlText(meta.accent_hex)};"></span></span>
            <span class="archetype-all7-pct">${pct}%</span>
          </div>`;
      })
      .join("");
  }

  // 5. Floating P10 / P50 Expected / P90 Realization Pills on the 3D Viewport (3D Map & Tripod Modes)
  const vpPillsEl = document.getElementById("viewport-scenario-pills");
  if (vpPillsEl) {
    const pillsHtml = realSpecs
      .map(({ id, badge, sub, st }) => {
        const isAct = id === realKey;
        const domId = st.lightMix?.dominant_id || "filtered_gold";
        const domMeta = getArchetypeMeta(domId);
        return `
          <button
            type="button"
            class="vp-scenario-pill${isAct ? " is-active" : ""}"
            data-realization="${id}"
            aria-pressed="${isAct ? "true" : "false"}"
            style="--arch-accent:${escapeHtmlText(domMeta.accent_hex)};"
            title="${badge} ${sub} — Beam ${st.beamPct}%, Clouds ${st.lowPct}L/${st.midPct}M/${st.highPct}H"
          >
            <span class="vp-scenario-pill-dot" style="background:${escapeHtmlText(domMeta.accent_hex)};"></span>
            <span>${badge}${id === "p50" ? " Expected" : ""}</span>
            <span class="vp-scenario-pill-pct">${st.beamPct}%</span>
          </button>`;
      })
      .join("");
    const mixChipHtml = `<span class="vp-scenario-divider" aria-hidden="true"></span><span class="vp-mix-readout">${escapeHtmlText(mixHeadline)}</span>`;
    vpPillsEl.innerHTML = pillsHtml + mixChipHtml;
  }

  // Live conditions update when scrubbing hourly timeline (include live cloud deck % so overcast/rain is unmistakable)
  const condEl = document.getElementById("brief-temp-wind");
  if (condEl) {
    if (!state.weatherReport) {
      condEl.textContent = state.weatherLoadState === "error" ? "Unavailable" : "Loading…";
    } else if (hourlyMet && Number.isFinite(hourlyMet.tempF) && Number.isFinite(hourlyMet.windMph)) {
      const maxCloud = Math.round(
        Math.max(hourlyMet.cloudLowPct || 0, hourlyMet.cloudMidPct || 0, hourlyMet.cloudHighPct || 0)
      );
      const skyTag = maxCloud >= 75 ? `☁ ${maxCloud}%` : maxCloud >= 30 ? `⛅ ${maxCloud}%` : `☀ ${maxCloud}%`;
      condEl.textContent = `${skyTag} · ${hourlyMet.tempF}°F · ${hourlyMet.windMph} mph`;
    }
  }
}

function syncBriefVerdictHero(w) {
  if (!w) return;
  const inv = w.inversion_model || {};

  const peakEl = document.getElementById("brief-peak-time");
  if (peakEl) {
    const phaseKey = String(w.phase || "sunset").toLowerCase().includes("sunrise") ? "sunrise" : "sunset";
    const win = state.shootReport?.golden_hour_windows?.find((g) => g.phase.toLowerCase().includes(phaseKey));
    peakEl.textContent = win?.peak_time_local || formatMinutesToHHMM(state.currentMinutes);
  }

  const fogEl = document.getElementById("brief-fog-clearance");
  if (fogEl) {
    const fogP50 = Math.round(inv.fog_top_p50_ft ?? inv.fog_top_ft ?? 0);
    const lmElevFt = Math.round(state.shootReport?.target_landmark?.summit_elevation_ft ?? 0);
    if (fogP50 > 0 && lmElevFt > 0) {
      const diff = lmElevFt - fogP50;
      if (diff >= 0) {
        fogEl.textContent = `${fogP50.toLocaleString()} ft (+${diff.toLocaleString()})`;
      } else if (diff < -1500) {
        fogEl.textContent = `${fogP50.toLocaleString()} ft · Deck`;
      } else {
        fogEl.textContent = `${fogP50.toLocaleString()} ft · Over`;
      }
      fogEl.title = `Fog top ${fogP50.toLocaleString()} ft ASL vs landmark ${lmElevFt.toLocaleString()} ft`;
    } else if (fogP50 > 0) {
      fogEl.textContent = `${fogP50.toLocaleString()} ft`;
    } else {
      fogEl.textContent = "Clear";
    }
  }

  const condEl = document.getElementById("brief-temp-wind");
  if (condEl) {
    const maxCloud = Math.round(
      Math.max(w.cloud_low_pct || 0, w.cloud_mid_pct || 0, w.cloud_high_pct || 0)
    );
    const skyTag = maxCloud >= 75 ? `☁ ${maxCloud}%` : maxCloud >= 30 ? `⛅ ${maxCloud}%` : `☀ ${maxCloud}%`;
    const temp = w.temp_sunset_f != null ? `${Math.round(w.temp_sunset_f)}°F` : "--";
    const wind = w.wind_mph != null ? `${Math.round(w.wind_mph)} mph` : "--";
    condEl.textContent = `${skyTag} · ${temp} · ${wind}`;
  }

  _lastArchetypeUiKey = "";
  _lastChaptersRenderKey = "";
  _lastRibbonRenderKey = "";
  if (w.light_archetypes?.probabilities) {
    const activeId = state.pinnedArchetypeId || w.light_archetypes.dominant_id;
    renderLightArchetypeScenarioUI(w.light_archetypes, activeId);
  }
}

function formatSignedInt(val, suffix = "") {
  const n = Math.round(val || 0);
  return `${n >= 0 ? "+" : ""}${n.toLocaleString()}${suffix}`;
}

function renderHistoricalReplayPanel(w) {
  const panelEl = document.getElementById("historical-replay-panel");
  if (!panelEl) return;
  if (!isPastShootDate(state.date)) {
    panelEl.hidden = true;
    return;
  }
  panelEl.hidden = false;

  const activeMode = state.replayMode || "truth";
  panelEl.querySelectorAll("[data-replay-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.replayMode === activeMode);
  });

  const badgeEl = document.getElementById("historical-replay-badge");
  if (badgeEl) {
    if (activeMode === "truth") {
      badgeEl.textContent = "Observed Truth";
      badgeEl.className = "conf-pill conf-high";
    } else if (activeMode === "nowcast_1h") {
      badgeEl.textContent = "+1h vs. Truth";
      badgeEl.className = "conf-pill conf-high";
    } else if (activeMode === "hindcast_24h") {
      badgeEl.textContent = "+24h vs. Truth";
      badgeEl.className = "conf-pill conf-moderate";
    } else {
      badgeEl.textContent = "+72h vs. Truth";
      badgeEl.className = "conf-pill conf-low";
    }
  }

  const deltaEl = document.getElementById("historical-delta-strip");
  if (!deltaEl) return;
  const truth = state.cachedTruthReport;
  if (activeMode === "truth" || !w || !truth) {
    deltaEl.hidden = true;
    return;
  }

  const dLow = (w.cloud_low_pct ?? 0) - (truth.cloud_low_pct ?? 0);
  const dHigh = (w.cloud_high_pct ?? 0) - (truth.cloud_high_pct ?? 0);
  const wLid = w.inversion_model?.fog_top_ft ?? w.fog_top_ft ?? 0;
  const tLid = truth.inversion_model?.fog_top_ft ?? truth.fog_top_ft ?? 0;
  const dLid = wLid - tLid;
  const dBeam = (w.ray_transmittance_pct ?? 0) - (truth.ray_transmittance_pct ?? 0);
  const dGlow = (w.alpenglow_score ?? 0) - (truth.alpenglow_score ?? 0);

  const clsPct = (err) => (Math.abs(err) <= 12 ? "delta-good" : Math.abs(err) >= 28 ? "delta-warn" : "");
  const clsFt = (err) => (Math.abs(err) <= 350 ? "delta-good" : Math.abs(err) >= 900 ? "delta-warn" : "");

  deltaEl.hidden = false;
  deltaEl.innerHTML = `
    <div class="hist-delta-cell" title="Forecast Low/Fog coverage minus Observed Truth (${truth.cloud_low_pct ?? 0}%)">
      <span>Low/Fog Δ</span>
      <strong class="${clsPct(dLow)}">${formatSignedInt(dLow, "pp")}</strong>
    </div>
    <div class="hist-delta-cell" title="Forecast High Cirrus coverage minus Observed Truth (${truth.cloud_high_pct ?? 0}%)">
      <span>Cirrus Δ</span>
      <strong class="${clsPct(dHigh)}">${formatSignedInt(dHigh, "pp")}</strong>
    </div>
    <div class="hist-delta-cell" title="Forecast Fog/Inversion Lid minus Balloon+ASOS Observed Lid (${tLid.toLocaleString()} ft)">
      <span>Fog Lid Δ</span>
      <strong class="${clsFt(dLid)}">${formatSignedInt(dLid, " ft")}</strong>
    </div>
    <div class="hist-delta-cell" title="Forecast Beam Transmittance &amp; Alpenglow Score minus Observed Truth">
      <span>Beam / Glow Δ</span>
      <strong class="${clsPct(dBeam)}">${formatSignedInt(dBeam, "%")} · ${formatSignedInt(dGlow)}</strong>
    </div>
  `;
}

function escapeHtmlText(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setHoveredCloudLayerHighlight(layerId) {
  if (state.hoveredCloudLayerId === layerId) return;
  state.hoveredCloudLayerId = layerId || null;
  const stackEl = document.getElementById("unified-layer-stack");
  if (!stackEl) return;
  stackEl.querySelectorAll(".atmo-layer-row[data-layer-id]").forEach((row) => {
    row.classList.toggle("is-hovered-layer", row.dataset.layerId === state.hoveredCloudLayerId);
  });
}

function renderUnifiedAtmosphereStack(atmoLayers) {
  if (!atmoLayers || !Array.isArray(atmoLayers.layers)) return;

  const pipelineEl = document.getElementById("atmo-pipeline-label");
  const overallPillEl = document.getElementById("atmo-overall-conf-pill");
  const simDiscEl = document.getElementById("atmo-sim-disclosure");
  const regimeTitleEl = document.getElementById("fluid-regime-title");
  const stackEl = document.getElementById("unified-layer-stack");

  if (pipelineEl && atmoLayers.primary_pipeline_label) {
    pipelineEl.textContent = atmoLayers.primary_pipeline_label;
  }
  if (overallPillEl && typeof atmoLayers.overall_confidence_pct === "number") {
    const tier = atmoLayers.overall_confidence_tier || "moderate";
    overallPillEl.textContent = `${Math.round(atmoLayers.overall_confidence_pct)}% Conf`;
    overallPillEl.className = `conf-pill conf-${tier}`;
  }
  if (simDiscEl && atmoLayers.simulation_note) {
    simDiscEl.textContent = atmoLayers.simulation_note;
  }

  if (regimeTitleEl) {
    const activeDecks = atmoLayers.layers.filter((l) => (l.coverage_pct ?? 0) >= 8);
    if (activeDecks.length === 0) {
      regimeTitleEl.textContent = `Clear Column (${Math.round(atmoLayers.overall_confidence_pct ?? 80)}% Conf)`;
    } else if (activeDecks.length === 1) {
      regimeTitleEl.textContent = `${activeDecks[0].short_name} (${Math.round(activeDecks[0].coverage_pct)}%)`;
    } else if (activeDecks.length === 2) {
      regimeTitleEl.textContent = `${activeDecks[0].short_name} + ${activeDecks[1].short_name}`;
    } else {
      regimeTitleEl.textContent = `${activeDecks.length}-Layer Cloud Column (${activeDecks[0].short_name} + ${activeDecks[activeDecks.length - 1].short_name})`;
    }
  }

  if (stackEl) {
    stackEl.innerHTML = atmoLayers.layers
      .map((layer) => {
        const cov = Math.round(layer.coverage_pct ?? 0);
        const conf = Math.round(layer.confidence_pct ?? 60);
        const tier = layer.confidence_tier || (conf >= 75 ? "high" : conf >= 52 ? "moderate" : "low");
        const baseFt = Math.round(layer.base_ft ?? (layer.base_asl_m || 0) * 3.28084).toLocaleString();
        const topFt = Math.round(layer.top_ft ?? (layer.top_asl_m || 0) * 3.28084).toLocaleString();
        const baseKm = ((layer.base_asl_m || 0) / 1000).toFixed(1);
        const topKm = ((layer.top_asl_m || 0) / 1000).toFixed(1);
        const primarySrc = layer.sources?.[0] || "";
        const isTrace = cov <= 3;
        const isHovered = state.hoveredCloudLayerId === layer.id;
        const rowClasses = [
          "atmo-layer-row",
          isTrace ? "is-trace" : "",
          isHovered ? "is-hovered-layer" : "",
        ]
          .filter(Boolean)
          .join(" ");

        return `
          <div class="${rowClasses}" role="listitem" data-layer-id="${escapeHtmlText(layer.id)}" title="${escapeHtmlText(layer.hover_disclosure || "")}">
            <div class="atmo-layer-main">
              <span class="atmo-layer-name">${escapeHtmlText(layer.short_name || layer.name)}</span>
              <span class="atmo-layer-alt">${baseFt}–${topFt} ft ASL (${baseKm}–${topKm} km)</span>
              ${primarySrc ? `<span class="atmo-layer-source">${escapeHtmlText(primarySrc)}</span>` : ""}
            </div>
            <div class="atmo-layer-metrics">
              <span class="atmo-layer-cov">${cov}%</span>
              <span class="conf-pill conf-${escapeHtmlText(tier)}" title="Layer data confidence: ${conf}%">${conf}%</span>
            </div>
          </div>
        `;
      })
      .join("");
  }
}

function renderAstroCard(w, shootReport) {
  const astroAtm = w?.astro_atmosphere;
  const astroGeo = shootReport?.astro_night_summary;
  if (!astroAtm && !astroGeo) return;

  const atmScore = astroAtm ? astroAtm.astro_atmosphere_score : 84;
  const darkBonus =
    astroGeo && astroGeo.shadowed_dark_sky_duration_minutes >= 180
      ? 6
      : astroGeo?.lunar_alpenglow_window
        ? 4
        : 0;
  const compositeScore = Math.min(98, Math.round(atmScore * 0.88 + 8 + darkBonus));

  const verdictEl = document.getElementById("astro-verdict");
  const badgeEl = document.getElementById("astro-score-badge");
  const subEl = document.getElementById("astro-summary-sub");
  const recEl = document.getElementById("astro-recommendation");
  const gridEl = document.getElementById("astro-pillars-grid");

  if (verdictEl) {
    verdictEl.textContent = astroGeo?.astro_geometry_verdict || "Alpine Dark-Sky & Seeing Forecast";
  }
  if (badgeEl) {
    badgeEl.textContent = `${compositeScore} / 100`;
  }
  if (subEl && astroAtm) {
    const moonStr = astroGeo
      ? `${astroGeo.moon_phase_name} (${Math.round(astroGeo.moon_illumination_pct)}%)`
      : "Moon Ephemeris";
    subEl.textContent = `250hPa Jet ${astroAtm.jet_stream_250hpa_mph} mph • AOD ${astroAtm.aod_550nm} • ${moonStr}`;
  }
  if (recEl) {
    const geoText = astroGeo ? astroGeo.astro_geometry_summary : "";
    const seeText = astroAtm ? `${astroAtm.seeing_note} ${astroAtm.haze_note}` : "";
    recEl.textContent = `${geoText} ${seeText}`.trim();
  }

  // Render Vertical Atmospheric Column & 3D Lunar/Galactic Horizon SVG (#astro-column-svg)
  const colSvg = document.getElementById("astro-column-svg");
  const colLabel = document.getElementById("astro-column-label");
  const seePill = document.getElementById("astro-seeing-pill");
  if (colLabel && astroAtm) {
    colLabel.textContent = `250hPa Jet: ${astroAtm.jet_stream_250hpa_mph} mph (Δv ${astroAtm.vertical_wind_shear_mph} mph) • AOD: ${astroAtm.aod_550nm}`;
  }
  if (seePill && astroAtm) {
    seePill.textContent = `Seeing ${astroAtm.seeing_score}% • Haze ${astroAtm.transparency_score}%`;
  }
  if (colSvg && astroAtm) {
    const isCalmJet = astroAtm.seeing_score >= 75;
    const jetWavePath = isCalmJet
      ? "M 10 18 Q 95 14, 180 18 T 350 18"
      : "M 10 18 Q 52 8, 95 22 T 180 14 T 265 23 T 350 15";
    const hazeFill =
      astroAtm.aod_550nm < 0.09
        ? "rgba(52, 211, 153, 0.13)"
        : astroAtm.aod_550nm < 0.18
          ? "rgba(251, 191, 36, 0.20)"
          : "rgba(244, 63, 94, 0.26)";
    const hazeStroke =
      astroAtm.aod_550nm < 0.09 ? "#34d399" : astroAtm.aod_550nm < 0.18 ? "#f59e0b" : "#fb7185";
    const moonsetStr = astroGeo?.terrain_moonset_local || "21:42";
    const leadStr =
      astroGeo?.terrain_moonset_lead_minutes != null
        ? `-${astroGeo.terrain_moonset_lead_minutes}m vs flat`
        : "DEM Shielded";

    colSvg.innerHTML = `
      <!-- Band 1: 30,000-35,000 ft (250hPa) Jet Stream & Seeing Shear Layer -->
      <rect x="8" y="6" width="344" height="23" rx="5" fill="rgba(99,102,241,0.14)" stroke="rgba(129,140,248,0.45)" stroke-width="0.8" />
      <path d="${jetWavePath}" fill="none" stroke="#818cf8" stroke-width="1.8" stroke-dasharray="4,2" />
      <text x="16" y="16" fill="#c7d2fe" font-size="7.2" font-weight="700">
        34k ft (250hPa) Jet Stream: ${astroAtm.jet_stream_250hpa_mph} mph (Shear Δv ${astroAtm.vertical_wind_shear_mph} mph)
      </text>

      <!-- Band 2: 8,000-16,000 ft (700hPa) Free Troposphere Aerosol / Smoke Plume (AOD 550nm) -->
      <rect x="8" y="34" width="344" height="22" rx="5" fill="${hazeFill}" stroke="${hazeStroke}" stroke-width="0.8" stroke-dasharray="3,2" />
      <text x="16" y="47" fill="#e2e8f0" font-size="7.2" font-weight="700">
        10k ft Crest Aerosol Layer: AOD ${astroAtm.aod_550nm} • PM2.5 ${astroAtm.pm25_ug_m3} µg/m³ (${astroAtm.transparency_score}% Transmittance)
      </text>

      <!-- Terrain Silhouette: West Rim Canyon Wall (Blocks Moon Early) -> Valley Floor -> Half Dome Monolith -->
      <path d="M 8 98 L 8 64 L 64 58 L 106 84 L 228 84 L 288 46 L 315 46 L 348 98 Z"
            fill="rgba(15,23,42,0.92)" stroke="#64748b" stroke-width="1.2" />

      <!-- Terrain-Blocked Moon Ray (Blocked at Canyon Wall) -->
      <line x1="14" y1="46" x2="64" y2="58" stroke="#fbbf24" stroke-width="2.0" stroke-dasharray="3,2" />
      <circle cx="14" cy="46" r="3.5" fill="#fde047" />
      <text x="72" y="69" fill="#fde68a" font-size="6.8" font-weight="700">
        3D Moonset ${moonsetStr} (${leadStr})
      </text>

      <!-- Unobstructed Galactic Core / Starlight Beam passing through 250hPa + AOD Column onto Valley/Summit -->
      <line x1="215" y1="6" x2="176" y2="82" stroke="#c084fc" stroke-width="2.2" />
      <line x1="265" y1="6" x2="288" y2="48" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="2,2" />
      <circle cx="176" cy="82" r="3.5" fill="#c084fc" />
      <circle cx="288" cy="48" r="3.5" fill="#38bdf8" />

      <text x="122" y="95" fill="#e9d5ff" font-size="7" font-weight="700">Dark-Sky Tripod</text>
      <text x="272" y="95" fill="#bae6fd" font-size="7" font-weight="700">Summit Crown</text>
    `;
  }

  if (gridEl && astroAtm) {
    const moonsetStr = astroGeo?.terrain_moonset_local || astroGeo?.flat_moonset_local || "N/A";
    const leadMin = astroGeo?.terrain_moonset_lead_minutes;
    const leadTag = leadMin != null && leadMin > 0 ? `-${leadMin}m early` : "3D DEM";
    const gcClear =
      astroGeo && astroGeo.galactic_core_visible
        ? `+${astroGeo.galactic_core_clearance_deg}° clear`
        : "Below S Ridge";

    gridEl.innerHTML = `
      <div class="station-mini-card">
        <div class="station-mini-top">
          <span>250hPa Seeing</span>
          <span class="station-mini-pass">${astroAtm.seeing_score}/100</span>
        </div>
        <div class="station-mini-sub" title="${astroAtm.seeing_grade}">${astroAtm.seeing_grade}</div>
        <div class="station-cloud-pills">
          <div><span>Jet (34k ft):</span> <strong>${astroAtm.jet_stream_250hpa_mph} mph</strong></div>
          <div><span>Crest (10k):</span> <strong>${astroAtm.crest_wind_700hpa_mph} mph</strong></div>
          <div><span>Wind Shear:</span> <strong>${astroAtm.vertical_wind_shear_mph} mph</strong></div>
        </div>
      </div>

      <div class="station-mini-card">
        <div class="station-mini-top">
          <span>Upper Haze</span>
          <span class="station-mini-pass">${astroAtm.transparency_score}/100</span>
        </div>
        <div class="station-mini-sub" title="${astroAtm.haze_grade}">${astroAtm.haze_grade}</div>
        <div class="station-cloud-pills">
          <div><span>AOD 550nm:</span> <strong>${astroAtm.aod_550nm}</strong></div>
          <div><span>PM2.5 / Smoke:</span> <strong>${astroAtm.pm25_ug_m3} µg</strong></div>
          <div><span>Night Cloud:</span> <strong>${astroAtm.night_cloud_high_pct}%H/${astroAtm.night_cloud_low_pct}%L</strong></div>
        </div>
      </div>

      <div class="station-mini-card">
        <div class="station-mini-top">
          <span>3D Horizon</span>
          <span class="station-mini-pass">${leadTag}</span>
        </div>
        <div class="station-mini-sub">${astroGeo?.moon_phase_name || "Lunar Ephemeris"}</div>
        <div class="station-cloud-pills">
          <div><span>3D Moonset:</span> <strong>${moonsetStr}</strong></div>
          <div><span>Flat Horizon:</span> <strong>${astroGeo?.flat_moonset_local || "N/A"}</strong></div>
          <div><span>Milky Way:</span> <strong>${gcClear}</strong></div>
        </div>
      </div>
    `;
  }

  if (astroGeo) {
    const phaseEl = document.getElementById("val-moon-phase");
    if (phaseEl) {
      phaseEl.textContent = `${astroGeo.moon_phase_name} (${Math.round(astroGeo.moon_illumination_pct)}%)`;
    }
    const msEl = document.getElementById("val-terrain-moonset");
    if (msEl) {
      if (astroGeo.terrain_moonset_local) {
        const diff =
          astroGeo.terrain_moonset_lead_minutes != null
            ? ` (-${astroGeo.terrain_moonset_lead_minutes}m vs flat)`
            : "";
        msEl.textContent = `${astroGeo.terrain_moonset_local}${diff}`;
      } else if (astroGeo.terrain_moonrise_local) {
        const diff =
          astroGeo.terrain_moonrise_lag_minutes != null
            ? ` (+${astroGeo.terrain_moonrise_lag_minutes}m vs flat)`
            : "";
        msEl.textContent = `Rises ${astroGeo.terrain_moonrise_local}${diff}`;
      } else {
        msEl.textContent = "Below / Circumpolar";
      }
    }
    const dwEl = document.getElementById("val-dark-window");
    if (dwEl) {
      dwEl.textContent =
        astroGeo.shadowed_dark_sky_window_local ||
        (astroGeo.lunar_alpenglow_window
          ? `Lunar Glow ${astroGeo.lunar_alpenglow_window.window_start_local}–${astroGeo.lunar_alpenglow_window.window_end_local}`
          : "Moonlit Night");
    }
    const gcEl = document.getElementById("val-galactic-core");
    if (gcEl) {
      if (astroGeo.galactic_core_visible && astroGeo.galactic_core_window_local) {
        gcEl.textContent = `${astroGeo.galactic_core_window_local} (+${astroGeo.galactic_core_clearance_deg}° clear)`;
      } else if (astroGeo.lunar_alpenglow_window) {
        gcEl.textContent = `Lunar Glow @ ${astroGeo.lunar_alpenglow_window.peak_time_local}`;
      } else {
        gcEl.textContent = `Below Ridge (${astroGeo.galactic_core_peak_el_deg ?? 14}°)`;
      }
    }
  }
}

function buildTruthCacheKey(lat, lon, dateStr, phase) {
  return `${Number(lat).toFixed(4)}:${Number(lon).toFixed(4)}:${dateStr}:${phase.toLowerCase()}`;
}

let _weatherFetchSeq = 0;

async function fetchWeatherForCorridor(phase = "sunset") {
  const lm = state.shootReport?.target_landmark;
  if (!lm) return;

  const reqSeq = ++_weatherFetchSeq;
  state.weatherLoadState = "loading";
  state.weatherErrorMsg = "";
  _lastArchetypeUiKey = "";
  updateSunRaysAndShader();

  const win = state.shootReport?.golden_hour_windows?.find((w) =>
    w.phase.toLowerCase().includes(phase.toLowerCase())
  );
  const sunAz = win ? win.sun_azimuth_deg : phase === "sunrise" ? 102.5 : 259.1;
  const sunEl = win ? win.sun_elevation_deg : 0.4;

  document.getElementById("tab-corridor-sunset")?.classList.toggle("is-active", phase === "sunset");
  document.getElementById("tab-corridor-sunrise")?.classList.toggle("is-active", phase === "sunrise");

  const isPast = isPastShootDate(state.date);
  const effectiveReplay = isPast ? (state.replayMode || "truth") : "auto";
  const truthKey = buildTruthCacheKey(lm.summit_lat, lm.summit_lon, state.date, phase);
  const baseUrl = `/api/weather-forecast?lat=${lm.summit_lat}&lon=${lm.summit_lon}&date=${encodeURIComponent(state.date)}&phase=${phase}&sun_az=${sunAz}&sun_el=${sunEl}&elev_m=${lm.summit_elevation_m}&engine=${encodeURIComponent(state.weatherEngine)}`;

  const needBgTruth = isPast && effectiveReplay !== "truth" && state.cachedTruthKey !== truthKey;
  let res = null;
  let bgTruthRes = null;
  try {
    [res, bgTruthRes] = await Promise.all([
      fetch(`${baseUrl}&replay_mode=${encodeURIComponent(effectiveReplay)}`),
      needBgTruth ? fetch(`${baseUrl}&replay_mode=truth`) : Promise.resolve(null),
    ]);
  } catch (err) {
    if (reqSeq !== _weatherFetchSeq) return;
    state.weatherReport = null;
    state.weatherLoadState = "error";
    state.weatherErrorMsg = `Network error fetching live weather: ${err?.message || "connection failed"}`;
    _lastArchetypeUiKey = "";
    updateSunRaysAndShader();
    wakeRenderLoop(true);
    fetchWebcamTruthForScenario(phase);
    return;
  }

  if (reqSeq !== _weatherFetchSeq) return;

  if (bgTruthRes && bgTruthRes.ok) {
    try {
      state.cachedTruthReport = await bgTruthRes.json();
      state.cachedTruthKey = truthKey;
    } catch (_) {}
  }

  if (res && res.ok) {
    state.weatherReport = await res.json();
    state.weatherLoadState = "ready";
    state.weatherErrorMsg = "";
    if (isPast && effectiveReplay === "truth") {
      state.cachedTruthReport = state.weatherReport;
      state.cachedTruthKey = truthKey;
    }
    _activeCorridorLutSector = null;
    _lastSyncedFluidMinutes = -999;
    _lastArchetypeUiKey = "";
    _lastChaptersRenderKey = "";
    _lastRibbonRenderKey = "";
    volumetricEngine.setLiveWeatherReport(state.weatherReport);
    renderWeatherCard(state.weatherReport);
    renderWebcamChromaComparison();
    updateSunRaysAndShader();
    wakeRenderLoop(true);
  } else {
    let errDetail = `Weather service returned HTTP ${res ? res.status : "error"}`;
    try {
      const errBody = await res.json();
      if (errBody?.error) errDetail = String(errBody.error);
    } catch (_) {}
    state.weatherReport = null;
    state.weatherLoadState = "error";
    state.weatherErrorMsg = errDetail;
    _lastArchetypeUiKey = "";
    updateSunRaysAndShader();
    wakeRenderLoop(true);
  }
  fetchWebcamTruthForScenario(phase);
}

// ============================================================================
// Phase 2 (v4.2): Mountain Webcam Ground-Truth Verification & Sky Chromaticity
// ============================================================================
let _webcamCanvas = null;
let _webcamCtx = null;
let _activeWebcamReqId = 0;

function computeClientSkyChromaticity(imgEl) {
  if (!imgEl || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
  try {
    if (!_webcamCanvas) {
      _webcamCanvas = document.createElement("canvas");
      _webcamCanvas.width = 160;
      _webcamCanvas.height = 120;
      _webcamCtx = _webcamCanvas.getContext("2d", { willReadFrequently: true });
    }
    _webcamCtx.drawImage(imgEl, 0, 0, 160, 120);
    const y0 = Math.round(120 * 0.04);
    const y1 = Math.round(120 * 0.20);
    const x0 = Math.round(160 * 0.04);
    const x1 = Math.round(160 * 0.96);
    const imgData = _webcamCtx.getImageData(x0, y0, x1 - x0, y1 - y0).data;

    const rbs = [];
    const rgs = [];
    const sats = [];
    const warmSats = [];
    const lums = [];
    let blueCnt = 0;
    let warmCnt = 0;
    let greyCnt = 0;
    let validCnt = 0;
    let rSum = 0;
    let gSum = 0;
    let bSum = 0;

    for (let i = 0; i < imgData.length; i += 4) {
      const r = imgData[i] / 255.0;
      const g = imgData[i + 1] / 255.0;
      const b = imgData[i + 2] / 255.0;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (lum <= 0.085 || lum >= 0.975) continue;
      const cMax = Math.max(r, g, b);
      const cMin = Math.min(r, g, b);
      const sat = (cMax - cMin) / Math.max(cMax, 1e-4);
      const rb = (r + 0.018) / (b + 0.018);
      const rg = (r + 0.018) / (g + 0.018);
      const wFactor = Math.max(0.0, Math.min(1.0, (rb - 0.96) / 0.30));
      rbs.push(rb);
      rgs.push(rg);
      sats.push(sat);
      warmSats.push(sat * wFactor);
      lums.push(lum);
      if (rb < 0.84 && sat > 0.17) blueCnt++;
      if (rb > 1.14 && lum > 0.16) warmCnt++;
      if (rb >= 0.86 && rb <= 1.13 && sat < 0.165) greyCnt++;
      validCnt++;
      rSum += r;
      gSum += g;
      bSum += b;
    }
    if (validCnt < 30) return null;
    rbs.sort((a, b) => a - b);
    rgs.sort((a, b) => a - b);
    sats.sort((a, b) => a - b);
    warmSats.sort((a, b) => a - b);
    const rbP90 = rbs[Math.min(rbs.length - 1, Math.floor(rbs.length * 0.9))];
    const rgP90 = rgs[Math.min(rgs.length - 1, Math.floor(rgs.length * 0.9))];
    const satP85 = sats[Math.min(sats.length - 1, Math.floor(sats.length * 0.85))];
    const warmSatP85 = warmSats[Math.min(warmSats.length - 1, Math.floor(warmSats.length * 0.85))];
    const lumMean = lums.reduce((s, v) => s + v, 0) / validCnt;
    const lumStd = Math.sqrt(lums.reduce((s, v) => s + (v - lumMean) ** 2, 0) / validCnt);
    const blueFrac = blueCnt / validCnt;
    const warmFrac = warmCnt / validCnt;
    const greyFrac = greyCnt / validCnt;

    const warmIdx = Math.max(0.0, Math.min(1.35, (rbP90 - 0.92) * 0.85 + Math.max(0.0, rgP90 - 1.02) * 0.65));
    const estKelvin =
      greyFrac > 0.55 && rbP90 < 1.18
        ? Math.round(5550 + Math.min(750, greyFrac * 700))
        : Math.round(Math.max(2050, Math.min(6300, 5200 - warmIdx * 2450)));

    const warmPts = Math.min(56, Math.max(0, (rbP90 - 0.98) * 52 + Math.max(0, rgP90 - 1.02) * 34 + warmFrac * 22));
    const satPts = Math.min(22, warmSatP85 * 54);
    const clarPts = Math.min(14, blueFrac * 12 + Math.min(6, lumStd * 36));
    const empScore = Math.round(Math.max(12, Math.min(97, 16 + warmPts + satPts + clarPts - greyFrac * 18)));

    return {
      available: true,
      rb_warmth_p90: Number(rbP90.toFixed(2)),
      saturation_p85: Number(satP85.toFixed(2)),
      estimated_color_temp_kelvin: estKelvin,
      empirical_alpenglow_score: empScore,
      horizon_swatch_rgb: [
        Math.round((rSum / validCnt) * 255),
        Math.round((gSum / validCnt) * 255),
        Math.round((bSum / validCnt) * 255),
      ],
    };
  } catch (_) {
    return null;
  }
}

function renderWebcamChromaComparison(overrideChroma = null) {
  const cam =
    state.webcamReport?.cameras?.[state.selectedWebcamIdx] ||
    state.webcamReport?.primary_camera;
  const ch = overrideChroma || cam?.sky_chromaticity || {};
  const w = state.weatherReport;

  const rbEl = document.getElementById("val-wc-rb");
  const kelvEl = document.getElementById("val-wc-kelvin");
  const empEl = document.getElementById("val-wc-emp-score");
  const simEl = document.getElementById("val-wc-sim-score");
  const sbSwatch = document.getElementById("webcam-sidebar-swatch");
  const sbTitle = document.getElementById("webcam-sidebar-title");
  const sbSub = document.getElementById("webcam-sidebar-sub");

  if (!cam) {
    if (sbTitle) sbTitle.textContent = "No Nearby Mountain Webcam Found";
    if (sbSub) sbSub.textContent = "Try selecting a California Coast or Sierra landmark";
    return;
  }

  const swatch = ch.horizon_swatch_rgb;
  if (sbSwatch && Array.isArray(swatch) && swatch.length === 3) {
    sbSwatch.style.background = `rgb(${swatch[0]}, ${swatch[1]}, ${swatch[2]})`;
  }

  const empScore = ch.available && ch.empirical_alpenglow_score > 0 ? ch.empirical_alpenglow_score : null;
  const estK = ch.available && ch.estimated_color_temp_kelvin ? ch.estimated_color_temp_kelvin : null;
  const simScore = w?.alpenglow_score ?? null;
  const simK = w?.color_temperature_kelvin ?? null;

  if (rbEl) {
    rbEl.textContent = ch.available
      ? `${Number(ch.rb_warmth_p90 || 1.0).toFixed(2)}× · Sat ${Math.round((ch.saturation_p85 || 0) * 100)}%`
      : "Loading RGB…";
  }
  if (kelvEl) {
    kelvEl.textContent = `${estK ? `${estK}K` : "--"} / ${simK ? `${simK}K` : "--"}`;
  }
  if (empEl) {
    empEl.textContent = empScore != null ? `${empScore} / 100` : "NIR / Night";
  }
  if (simEl) {
    if (simScore != null && empScore != null) {
      const diff = simScore - empScore;
      const sign = diff > 0 ? `+${diff}` : `${diff}`;
      simEl.textContent = `${simScore} / 100 (${sign})`;
    } else {
      simEl.textContent = simScore != null ? `${simScore} / 100` : "-- / 100";
    }
  }

  if (sbTitle) {
    const tag = cam.source === "alertca" ? "Live HD" : "Archive";
    sbTitle.textContent = `${cam.short_name || cam.camera_id} (${tag} • ${cam.distance_miles} mi)`;
  }
  if (sbSub) {
    if (empScore != null && simScore != null) {
      sbSub.textContent = `Webcam Glow ${empScore}/100 (${estK}K) vs 3D Engine ${simScore}/100`;
    } else {
      sbSub.textContent = `Az ${cam.azimuth_deg}° ${cam.azimuth_cardinal} • ${cam.elev_ft.toLocaleString()} ft ASL`;
    }
  }
}

function renderWebcamTruthUI() {
  const rep = state.webcamReport;
  const cams = rep?.cameras || [];
  const cam = cams[state.selectedWebcamIdx] || rep?.primary_camera;

  const eyebrowEl = document.getElementById("webcam-card-eyebrow");
  const titleEl = document.getElementById("webcam-card-title");
  const tabsEl = document.getElementById("webcam-camera-tabs");
  const imgEl = document.getElementById("webcam-frame-img");
  const tsPill = document.getElementById("webcam-ts-pill");
  const azPill = document.getElementById("webcam-az-pill");
  const chipsEl = document.getElementById("webcam-timeline-chips");
  const snapNoteEl = document.getElementById("webcam-snap-note");

  if (!cam) {
    renderWebcamChromaComparison();
    return;
  }

  if (eyebrowEl) {
    eyebrowEl.textContent =
      cam.source === "alertca"
        ? "ALERTCALIFORNIA LIVE HD • MOUNTAIN GROUND TRUTH"
        : "PHENOCAM ARCHIVE • GOLDEN-HOUR SKY CHROMATICITY";
  }
  if (titleEl) {
    titleEl.textContent = `${cam.short_name || cam.camera_id} • ${cam.elev_ft.toLocaleString()} ft • ${cam.distance_miles} mi`;
  }

  if (tabsEl) {
    if (cams.length > 1) {
      tabsEl.hidden = false;
      tabsEl.innerHTML = cams
        .map((c, idx) => {
          const badge = c.source === "alertca" ? "📡 Live" : "📚 Science";
          return `<button type="button" class="corridor-tab ${idx === state.selectedWebcamIdx ? "is-active" : ""}" data-wc-idx="${idx}">${badge} ${c.short_name || c.camera_id}</button>`;
        })
        .join("");
    } else {
      tabsEl.hidden = true;
      tabsEl.innerHTML = "";
    }
  }

  const frames = cam.timeline_frames || [];
  let fIdx = state.selectedWebcamFrameIdx;
  if (fIdx < 0 || fIdx >= frames.length) {
    fIdx = Math.max(
      0,
      frames.findIndex((f) => f.is_primary)
    );
    state.selectedWebcamFrameIdx = fIdx;
  }
  const activeFrame = frames[fIdx] || cam.primary_frame;

  if (imgEl && activeFrame?.proxy_url) {
    if (imgEl.dataset.activeSrc !== activeFrame.proxy_url) {
      imgEl.dataset.activeSrc = activeFrame.proxy_url;
      imgEl.onload = () => {
        const liveCh = computeClientSkyChromaticity(imgEl);
        renderWebcamChromaComparison(liveCh || cam.sky_chromaticity);
      };
      imgEl.src = activeFrame.proxy_url;
    }
  }

  if (tsPill && activeFrame) {
    const offMin = activeFrame.offset_vs_sunset_min;
    const offStr =
      cam.source === "alertca"
        ? "Live Frame"
        : offMin === 0
          ? "At Sunset"
          : `${offMin > 0 ? "+" : ""}${offMin}m vs Sunset`;
    tsPill.textContent = `${activeFrame.timestamp_local} • ${offStr}`;
  }
  if (azPill) {
    azPill.textContent = `Az ${cam.azimuth_deg}° ${cam.azimuth_cardinal} • FOV ${Math.round(cam.hfov_deg || 62)}°`;
  }

  if (chipsEl) {
    if (frames.length > 1) {
      chipsEl.innerHTML = frames
        .map(
          (f, idx) =>
            `<button type="button" class="webcam-time-chip ${idx === fIdx ? "is-active" : ""}" data-wc-frame="${idx}">${f.timestamp_local} (${f.chip_label || ""})</button>`
        )
        .join("");
    } else {
      chipsEl.innerHTML = "";
    }
  }

  if (snapNoteEl) {
    snapNoteEl.textContent = cam.is_inside_terrain_patch
      ? `Exact GPS vantage inside 1m DEM (${cam.elev_ft.toLocaleString()} ft ASL) — snaps 3D camera to exact webcam coordinates, Az ${cam.azimuth_deg}°, and ${Math.round(cam.hfov_deg || 62)}° HFOV.`
      : `Regional ${cam.provider_label} (${cam.distance_miles} mi away) — snaps 3D camera at active summit/viewpoint to matched Az ${cam.azimuth_deg}° (${cam.azimuth_cardinal}) & ${Math.round(cam.hfov_deg || 62)}° HFOV.`;
  }

  renderWebcamChromaComparison(cam.sky_chromaticity);
}

function toggleWebcamDrawer(forceShow = null) {
  const next = forceShow !== null ? Boolean(forceShow) : !state.showWebcamCard;
  state.showWebcamCard = next;
  if (webcamTruthCard) webcamTruthCard.hidden = !next;
  if (btnToggleWebcamDrawer) {
    btnToggleWebcamDrawer.classList.toggle("is-active", next);
    btnToggleWebcamDrawer.setAttribute("aria-expanded", String(next));
  }
  if (next) {
    inspectorCard.hidden = true;
    renderWebcamTruthUI();
  }
}

async function fetchWebcamTruthForScenario(phase = "sunset", signal = undefined) {
  const lm = state.shootReport?.target_landmark;
  if (!lm) return;
  const reqId = ++_activeWebcamReqId;
  const win = state.shootReport?.golden_hour_windows?.find((w) =>
    w.phase.toLowerCase().includes(phase.toLowerCase())
  );
  const sunAz = win ? win.sun_azimuth_deg : phase === "sunrise" ? 102.5 : 259.1;
  try {
    const res = await fetch(
      `/api/webcam-truth?lat=${lm.summit_lat}&lon=${lm.summit_lon}&date=${encodeURIComponent(state.date)}&phase=${encodeURIComponent(phase)}&elev_m=${lm.summit_elevation_m}&sun_az=${sunAz}`,
      { signal, priority: "low" }
    );
    if (!res.ok || reqId !== _activeWebcamReqId) return;
    state.webcamReport = await res.json();
    state.selectedWebcamIdx = 0;
    state.selectedWebcamFrameIdx = -1;
    renderWebcamTruthUI();
  } catch (err) {
    if (err?.name === "AbortError") return;
    console.warn("Webcam truth fetch skipped:", err);
  }
}

function renderSidebar() {
  const report = state.shootReport;
  if (!report) return;

  const lm = report.target_landmark;
  document.getElementById("summary-title").textContent = lm.name;
  document.getElementById("summary-elevation").textContent = `${Math.round(lm.summit_elevation_ft).toLocaleString()} ft`;
  document.getElementById("summary-subtitle").textContent =
    `${Math.round(lm.vertical_relief_ft).toLocaleString()} ft vertical relief • ${lm.primary_face_aspect_deg}° face aspect • ${report.total_routes_scanned} trails analyzed`;

  // Top 3 Viewpoint & Hike Cards (Progressive Disclosure Accordion)
  const vpContainer = document.getElementById("vp-cards-container");
  vpContainer.innerHTML = "";

  report.top_viewpoints.forEach((vp, idx) => {
    const isSelected = idx === state.selectedVpIndex;
    const card = document.createElement("article");
    card.className = `vp-card ${isSelected ? "is-selected" : ""}`;
    card.dataset.rank = String(vp.viewpoint_rank);
    card.setAttribute("aria-expanded", String(isSelected));

    const primarySched = vp.schedules[0] || {
      phase: "Sunset Golden Hour",
      shooting_window_local: "16:30 – 18:15",
      peak_light_local: "17:18",
      recommended_trailhead_departure_local: "14:40",
      target_viewpoint_arrival_local: "16:10",
      lighting_style: "3/4 Side-Relief Alpenglow",
    };

    const hrs = Math.floor(vp.hike_duration_to_vp_minutes / 60);
    const mins = vp.hike_duration_to_vp_minutes % 60;
    const durationStr = hrs > 0 ? `${hrs}h ${mins}m` : `${mins}m`;

    card.innerHTML = `
      <div class="vp-card-top">
        <h4 class="vp-title">
          <span class="vp-badge">VP${vp.viewpoint_rank}</span>${vp.viewpoint_label}
        </h4>
        <div class="vp-score-cluster">
          <span class="vp-score">${vp.overall_score}</span>
          <span class="vp-chevron" aria-hidden="true">▾</span>
        </div>
      </div>

      <div class="vp-compact-summary">
        ${vp.hike_distance_to_vp_miles} mi hike (${durationStr}) • Depart ${primarySched.recommended_trailhead_departure_local} • ${vp.sightline.distance_to_landmark_miles} mi sightline
      </div>

      <div class="vp-card-details">
        <div class="vp-trail-meta">
          <div><strong>Trailhead:</strong> ${vp.trailhead_name}</div>
          <div><strong>Gain:</strong> +${Math.round(vp.elevation_gain_to_vp_feet).toLocaleString()} ft</div>
          <div><strong>Bearing:</strong> ${vp.sightline.bearing_to_landmark_deg}° (${vp.sightline.compass_direction})</div>
          <div><strong>Optics:</strong> ${vp.sightline.recommended_focal_length_mm}</div>
        </div>

        <div class="vp-schedule-box">
          <div class="vp-schedule-row">
            <span>Depart <strong>${vp.trailhead_name}</strong></span>
            <strong>${primarySched.recommended_trailhead_departure_local}</strong>
          </div>
          <div class="vp-schedule-row">
            <span>Arrive <strong>VP${vp.viewpoint_rank}</strong></span>
            <strong>${primarySched.target_viewpoint_arrival_local}</strong>
          </div>
          <div class="vp-schedule-row">
            <span>Peak (${primarySched.phase.split(" ")[0]})</span>
            <strong>${primarySched.shooting_window_local}</strong>
          </div>
        </div>

        <div class="vp-actions">
          <button type="button" class="vp-btn" data-action="orbit-vp" data-idx="${idx}">
            Focus on Map
          </button>
          <button type="button" class="vp-btn" data-action="tripod-vp" data-idx="${idx}">
            Tripod Lens
          </button>
        </div>
      </div>
    `;

    card.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-action]");
      if (btn) {
        const action = btn.dataset.action;
        if (action === "tripod-vp") {
          selectViewpoint(idx, false);
          setCameraMode(`vp-${idx}`);
        } else {
          selectViewpoint(idx, true);
        }
        return;
      }

      // Clicking card body toggles selection / highlights this viewpoint
      if (state.selectedVpIndex === idx && ! e.target.closest(".vp-card-details")) {
        state.selectedVpIndex = -1;
        highlightSelectedVpCard();
        buildTrailsAndSightlines();
      } else {
        selectViewpoint(idx, true);
      }
    });

    vpContainer.appendChild(card);
  });
}

// ============================================================================
// Load Landmark Shoot Plan, Terrain Patch & Weather Forecast (Non-Blocking)
// ============================================================================
let scenarioLoadSeq = 0;
let _activeScenarioAbortController = null;

async function fetchBinaryOrJsonTerrainPatch(lat, lon, spanM = 28000, gridSize = 700, signal = undefined) {
  try {
    const binRes = await fetch(
      `/api/terrain-patch.bin?lat=${lat}&lon=${lon}&span_m=${spanM}&grid_size=${gridSize}`,
      { signal }
    );
    if (binRes.ok) {
      const buf = await binRes.arrayBuffer();
      const headerLen = new DataView(buf, 0, 4).getUint32(0, true);
      const headerStr = new TextDecoder().decode(new Uint8Array(buf, 4, headerLen));
      const meta = JSON.parse(headerStr);
      meta.elevations = new Float32Array(buf, 4 + headerLen);
      return meta;
    }
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    console.warn("Binary terrain stream fallback to JSON:", err);
  }
  const jsonRes = await fetch(
    `/api/terrain-patch?lat=${lat}&lon=${lon}&span_m=${spanM}&grid_size=${gridSize}`,
    { signal }
  );
  if (!jsonRes.ok) throw new Error(`Terrain API error ${jsonRes.status}`);
  return jsonRes.json();
}

async function loadLandmarkScenario(customCoord = undefined) {
  const reqSeq = ++scenarioLoadSeq;
  if (_activeScenarioAbortController) {
    _activeScenarioAbortController.abort();
  }
  const abortController = new AbortController();
  _activeScenarioAbortController = abortController;
  const { signal } = abortController;

  if (customCoord !== undefined) {
    state.customCoord = customCoord;
  }
  const activeCoord = state.customCoord;

  setGlobalLoadingState({
    visible: true,
    title: `${activeCoord ? activeCoord.name : state.landmark} · ${state.date}`,
    subtitle: "Ray-casting sightlines & solar geometry…",
    steps: { sightlines: "active", terrain: "pending", weather: "pending" },
  });
  inspectorCard.hidden = true;
  hideCloudHoverTooltip(true);
  window.getSelection?.()?.removeAllRanges?.();
  disposeObjectTree(customPinGroup);

  state.replayMode = "truth";
  state.cachedTruthReport = null;
  state.cachedTruthKey = "";
  state.weatherReport = null;
  state.weatherLoadState = "loading";
  state.weatherErrorMsg = "";
  state.trailPhotoTarget = null;
  state.pinnedArchetypeId =
    pendingBootArchetype && ARCHETYPE_VISUAL_PROFILES[pendingBootArchetype]
      ? pendingBootArchetype
      : null;
  pendingBootArchetype = null;
  state.forecastRealization = "p50";
  _lastArchetypeUiKey = "";
  _lastChaptersRenderKey = "";
  _lastRibbonRenderKey = "";
  _lastHybridGodRaysKey = "";

  const label = activeCoord ? activeCoord.name : state.landmark;
  const lmSel = document.getElementById("landmark-select");
  const dtInp = document.getElementById("shoot-date");
  const spotInp = document.getElementById("spot-search-input");
  if (lmSel) {
    const hasOpt = Array.from(lmSel.options).some((o) => o.value === label);
    if (hasOpt) lmSel.value = label;
    else if (!activeCoord) lmSel.value = state.landmark;
  }
  if (spotInp) spotInp.value = label;
  if (dtInp) dtInp.value = state.date;
  try {
    if (activeCoord) {
      localStorage.setItem("pp_custom_coord_v4", JSON.stringify(activeCoord));
    } else {
      localStorage.removeItem("pp_custom_coord_v4");
      localStorage.setItem("pp_landmark_v4", state.landmark);
    }
    localStorage.setItem("pp_date_v4", state.date);
  } catch (_) {}

  // Immediately clear stale previous-location header & hero badge while loading
  const summaryTitleEl = document.getElementById("summary-title");
  const summaryElevEl = document.getElementById("summary-elevation");
  const summarySubEl = document.getElementById("summary-subtitle");
  const modeEl = document.getElementById("archetype-mode-label");
  const leverEl = document.getElementById("ref-tactical-lever");
  if (summaryTitleEl) summaryTitleEl.textContent = label;
  if (summaryElevEl) summaryElevEl.textContent = "…";
  if (summarySubEl) summarySubEl.textContent = `Scanning 1m LiDAR summit, trail sightlines & 3D terrain for ${label}…`;
  if (modeEl) modeEl.textContent = "AUTO · SOLVING LIGHT";
  if (leverEl) leverEl.textContent = "Solving 380 km curved-Earth solar corridor and 4-layer cloud column…";

  setGlobalLoadingState({
    title: `${label} · ${state.date}`,
    subtitle: `1/3 Ray-casting sightlines for ${label}…`,
    steps: { sightlines: "active", terrain: "pending", weather: "pending" },
  });

  try {
    let planUrl;
    if (activeCoord) {
      planUrl = `/api/shoot-coord?lat=${activeCoord.lat}&lon=${activeCoord.lon}&name=${encodeURIComponent(activeCoord.name)}&date=${encodeURIComponent(state.date)}&max_miles=${state.maxMiles}&top_k=3`;
    } else {
      planUrl = `/api/shoot-plan?landmark=${encodeURIComponent(state.landmark)}&date=${encodeURIComponent(state.date)}&max_miles=${state.maxMiles}&top_k=3`;
    }

    const planRes = await fetch(planUrl, { signal });
    if (!planRes.ok) throw new Error(`API error ${planRes.status}`);
    const report = await planRes.json();
    if (reqSeq !== scenarioLoadSeq || signal.aborted) return;
    state.shootReport = report;
    renderSidebar();

    const lm = report.target_landmark;
    const sunsetWin = report.golden_hour_windows?.[0];
    const initAz = sunsetWin ? sunsetWin.sun_azimuth_deg : 259.1;
    const initEl = sunsetWin ? sunsetWin.sun_elevation_deg : 0.4;
    const isPast = isPastShootDate(state.date);
    const initReplay = isPast ? "truth" : "auto";
    const truthKey = buildTruthCacheKey(lm.summit_lat, lm.summit_lon, state.date, "sunset");

    setGlobalLoadingState({
      title: `${lm.name || label} · ${state.date}`,
      subtitle: `2/3 Streaming 3D terrain & live HRRR/ECMWF weather…`,
      steps: { sightlines: "done", terrain: "active", weather: "active" },
    });

    const activeSpanM = state.terrainSpanM || 28000;
    const terrainPatchPromise = fetchBinaryOrJsonTerrainPatch(
      lm.summit_lat,
      lm.summit_lon,
      activeSpanM,
      gridSizeForTerrainSpan(activeSpanM),
      signal
    );

    // Fetch live weather corridor in parallel and hold the global loading screen until ready
    const weatherPromise = fetch(
      `/api/weather-forecast?lat=${lm.summit_lat}&lon=${lm.summit_lon}&date=${encodeURIComponent(state.date)}&phase=sunset&sun_az=${initAz}&sun_el=${initEl}&elev_m=${lm.summit_elevation_m}&engine=${encodeURIComponent(state.weatherEngine)}&replay_mode=${initReplay}`,
      { signal }
    );

    const terrainPatchData = await terrainPatchPromise;
    if (reqSeq !== scenarioLoadSeq || signal.aborted) return;
    state.terrainPatch = terrainPatchData;

    if (pendingBootHour !== null) {
      state.currentMinutes = pendingBootHour * 60;
      pendingBootHour = null;
      timeScrubber.value = String(state.currentMinutes);
      syncSliderValue(timeScrubber);
    } else if (report.golden_hour_windows && report.golden_hour_windows.length > 0) {
      state.currentMinutes = parseHHMMToMinutes(report.golden_hour_windows[0].peak_time_local);
      timeScrubber.value = String(state.currentMinutes);
      syncSliderValue(timeScrubber);
    }

    state.selectedVpIndex = 0;
    buildTerrainMesh();
    buildTrailsAndSightlines();
    renderSidebar();
    setCameraMode(state.cameraMode === "map2d" ? "map2d" : "orbit");
    loadParkExplorer(null, signal);

    setGlobalLoadingState({
      subtitle: `3/3 Solving live HRRR / ECMWF cloud decks & light…`,
      steps: { sightlines: "done", terrain: "done", weather: "active" },
    });

    // Wait for live weather before revealing the 3D scene (bounded by a 25s timeout so UI never hangs)
    try {
      const weatherRes = await Promise.race([
        weatherPromise,
        new Promise((_, reject) =>
          setTimeout(() => reject(new Error("Live weather request timed out")), 25000)
        ),
      ]);
      if (reqSeq !== scenarioLoadSeq || signal.aborted) return;
      if (!weatherRes.ok) throw new Error(`Weather HTTP ${weatherRes.status}`);
      const wDoc = await weatherRes.json();
      if (reqSeq !== scenarioLoadSeq || signal.aborted) return;
      state.weatherReport = wDoc;
      state.weatherLoadState = "ready";
      state.weatherErrorMsg = "";
      _lastArchetypeUiKey = "";
      _lastChaptersRenderKey = "";
      _lastRibbonRenderKey = "";
      if (isPast) {
        state.cachedTruthReport = state.weatherReport;
        state.cachedTruthKey = truthKey;
      }
      _activeCorridorLutSector = null;
      _lastSyncedFluidMinutes = -999;
      try {
        volumetricEngine.setLiveWeatherReport(state.weatherReport);
      } catch (veErr) {
        console.warn("Volumetric weather sync warning:", veErr);
      }
      renderWeatherCard(state.weatherReport);
      renderWebcamChromaComparison();
      setGlobalLoadingState({
        subtitle: "Compositing 3D atmosphere & lighting…",
        steps: { sightlines: "done", terrain: "done", weather: "done" },
      });
    } catch (wErr) {
      if (wErr?.name === "AbortError" || reqSeq !== scenarioLoadSeq || signal.aborted) return;
      console.warn("Weather corridor fetch failed:", wErr);
      state.weatherReport = null;
      state.weatherLoadState = "error";
      state.weatherErrorMsg = String(wErr?.message || "Weather forecast unavailable");
      _lastArchetypeUiKey = "";
      _lastChaptersRenderKey = "";
      _lastRibbonRenderKey = "";
      if (modeEl) modeEl.textContent = "Forecast unavailable";
      if (leverEl) leverEl.textContent = "3D terrain & solar geometry ready; atmospheric corridor forecast temporarily unavailable.";
      setGlobalLoadingState({
        subtitle: "Live weather unavailable — showing terrain & solar geometry",
        steps: { sightlines: "done", terrain: "done", weather: "error" },
      });
    }

    updateSunRaysAndShader();
    updateViewfinderReadout();
    update3DLabelSprites(0.05);
    volumetricEngine.renderPipeline(worldScene, overlayScene, 0.016, state.showAtmosphere);
    loadParkExplorer(null, signal);
    wakeRenderLoop(true);
    fetchWebcamTruthForScenario("sunset", signal);
  } catch (err) {
    if (err?.name === "AbortError") return;
    console.error("Failed to load scenario:", err);
    document.getElementById("summary-subtitle").textContent = `Error loading scenario: ${err.message}`;
    if (modeEl) modeEl.textContent = "LOAD ERROR";
    if (leverEl) leverEl.textContent = `Could not load ${label}: ${err.message}`;
  } finally {
    if (reqSeq === scenarioLoadSeq) {
      setGlobalLoadingState({ visible: false });
    }
  }
}

// Wire Mountain Webcam Split-View Drawer, 3D Azimuth/FOV Snap & Ghost Overlay Controls
btnToggleWebcamDrawer?.addEventListener("click", () => toggleWebcamDrawer());
btnCloseWebcamCard?.addEventListener("click", () => toggleWebcamDrawer(false));
btnSidebarOpenWebcam?.addEventListener("click", () => toggleWebcamDrawer(true));
btnSnapWebcamCamera?.addEventListener("click", () => {
  toggleWebcamDrawer(true);
  setCameraMode("webcam-snap");
});
btnResetWebcamSnap?.addEventListener("click", () => setCameraMode("orbit"));

toggleWebcamGhostEl?.addEventListener("change", (e) => {
  state.webcamGhostEnabled = Boolean(e.target.checked);
  if (state.webcamGhostEnabled && state.cameraMode !== "webcam-snap") {
    setCameraMode("webcam-snap");
  } else {
    syncWebcamGhostOverlay();
  }
});

webcamGhostOpacityEl?.addEventListener("input", (e) => {
  const pct = Math.max(10, Math.min(85, parseInt(e.target.value, 10) || 38));
  state.webcamGhostOpacity = pct / 100.0;
  if (valWebcamGhostOpacityEl) {
    valWebcamGhostOpacityEl.textContent = `${pct}%`;
  }
  if (!state.webcamGhostEnabled && toggleWebcamGhostEl) {
    state.webcamGhostEnabled = true;
    toggleWebcamGhostEl.checked = true;
    if (state.cameraMode !== "webcam-snap") {
      setCameraMode("webcam-snap");
      return;
    }
  }
  syncWebcamGhostOverlay();
});

document.getElementById("webcam-camera-tabs")?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-wc-idx]");
  if (!btn) return;
  state.selectedWebcamIdx = parseInt(btn.dataset.wcIdx, 10) || 0;
  state.selectedWebcamFrameIdx = -1;
  renderWebcamTruthUI();
  if (state.cameraMode === "webcam-snap") {
    setCameraMode("webcam-snap");
  }
});

document.getElementById("webcam-timeline-chips")?.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-wc-frame]");
  if (!btn) return;
  const idx = parseInt(btn.dataset.wcFrame, 10);
  if (Number.isNaN(idx)) return;
  state.selectedWebcamFrameIdx = idx;
  renderWebcamTruthUI();
  const cam =
    state.webcamReport?.cameras?.[state.selectedWebcamIdx] ||
    state.webcamReport?.primary_camera;
  const frame = cam?.timeline_frames?.[idx];
  if (frame?.minutes_local != null && isPastShootDate(state.date)) {
    state.currentMinutes = Math.max(330, Math.min(1410, Number(frame.minutes_local)));
    timeScrubber.value = String(Math.round(state.currentMinutes));
    syncSliderValue(timeScrubber);
    updateSunRaysAndShader();
    wakeRenderLoop(true);
  }
});

// ============================================================================
// Interactive 3D Terrain & Volumetric Cloud Raycaster (Hover Provenance + Click)
// ============================================================================
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let pointerDownPos = { x: 0, y: 0 };
let pointerHoverRafPending = false;
let latestPointerClientX = 0;
let latestPointerClientY = 0;
let latestPointerButtons = 0;
let lastCloudProbeReqMs = 0;
let _lastTooltipHtmlKey = "";

const cloudHoverTooltipEl = document.getElementById("cloud-hover-tooltip");

const FALLBACK_LAYER_META = {
  high: {
    id: "high",
    short_name: "High Ice Cirrus",
    confidence_pct: 74,
    sources: ["Upper-Troposphere Sounding (300–200 hPa)", "GOES-18 ABI L2 Cirrus"],
    hover_disclosure: "Upper-tropospheric ice band altitude & wind shear from NWP/satellite; 3D mares' tails simulated.",
  },
  mid: {
    id: "mid",
    short_name: "Mid Altocumulus / Wave",
    confidence_pct: 68,
    sources: ["Mid-Level Sounding (700–500 hPa)", "64×64 (1.75 km) Spatial Grid"],
    hover_disclosure: "700–500 hPa moisture & Froude wave envelope from NWP sounding; 3D wave structure simulated.",
  },
  low: {
    id: "low",
    short_name: "Low Cumulus / Sc",
    confidence_pct: 66,
    sources: ["Boundary-Layer LCL Sounding", "METAR Ceilometer"],
    hover_disclosure: "LCL condensation base & convective depth from NWP/METAR; individual 1m cumulus billows simulated.",
  },
  fog: {
    id: "fog",
    short_name: "Marine Stratus / Fog",
    confidence_pct: 76,
    sources: ["GOES-18 Marine Stratus L2", "METAR Ceilometer + 925 hPa Inversion"],
    hover_disclosure: "Sub-inversion marine stratus top & inland penetration from GOES/METAR/HRRR; 1m cloud-top eddies simulated.",
  },
};

function hideCloudHoverTooltip(cancelPending = true) {
  if (cloudHoverTooltipEl && !cloudHoverTooltipEl.hidden) {
    cloudHoverTooltipEl.hidden = true;
  }
  _lastTooltipHtmlKey = "";
  setHoveredCloudLayerHighlight(null);
  if (cancelPending) {
    volumetricEngine.cancelCloudProbe();
  }
}

function positionCloudHoverTooltip(clientX, clientY) {
  if (!cloudHoverTooltipEl || !viewportStageEl) return;
  const stageRect = viewportStageEl.getBoundingClientRect();
  const cardW = cloudHoverTooltipEl.offsetWidth || 292;
  const cardH = cloudHoverTooltipEl.offsetHeight || 128;
  const pad = 12;
  let x = clientX - stageRect.left + 16;
  let y = clientY - stageRect.top + 16;
  if (x + cardW + pad > stageRect.width) {
    x = Math.max(pad, clientX - stageRect.left - cardW - 14);
  }
  if (y + cardH + pad > stageRect.height) {
    y = Math.max(pad, clientY - stageRect.top - cardH - 14);
  }
  x = Math.max(pad, x);
  y = Math.max(pad, y);
  cloudHoverTooltipEl.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
}

volumetricEngine.onCloudProbeCallback = (probe, meta) => {
  if (
    !cloudHoverTooltipEl ||
    !state.showAtmosphere ||
    !meta ||
    meta.mode !== "click" ||
    !probe ||
    probe.cloudAlpha < 0.038
  ) {
    hideCloudHoverTooltip(false);
    if (meta?.isOffTrail) {
      const hoverBadgeEl = document.getElementById("trail-hover-badge");
      const hint = "Click a trail to inspect sightline · Click a cloud to inspect layer · Drag to pan";
      cursorCoordsBar.textContent = hint;
      if (hoverBadgeEl) {
        hoverBadgeEl.textContent = hint;
        hoverBadgeEl.hidden = false;
      }
    }
    return;
  }

  const domId = probe.dominantLayer || "low";
  const layersArr = state.activeAtmosphericLayers?.layers;
  const layerMeta =
    (Array.isArray(layersArr) && layersArr.find((l) => l.id === domId)) ||
    FALLBACK_LAYER_META[domId] ||
    FALLBACK_LAYER_META.low;

  const baseConf = typeof layerMeta.confidence_pct === "number" ? layerMeta.confidence_pct : 68;
  const distM = Math.max(0, probe.meanDistM || 0);
  const has64Grid = (state.weatherReport?.mesoscale_cloud_grid?.grid_size || 0) >= 64;
  const fineRadiusM = has64Grid ? 50000 : 25000;
  const distPenalty = distM > fineRadiusM ? Math.min(8, Math.round((distM - fineRadiusM) / 12000)) : 0;
  // Thin parcel wisps are governed more by simulated sub-grid turbulence than dense cloud cores
  const densityAdj = probe.cloudAlpha < 0.14 ? -4 : probe.cloudAlpha > 0.55 ? 2 : 0;
  const confPct = Math.max(18, Math.min(95, Math.round(baseConf - distPenalty + densityAdj)));
  const confTier = confPct >= 74 ? "high" : confPct >= 52 ? "moderate" : "low";

  const altM = Math.max(0, probe.meanAltAslM || 0);
  const altFtRounded = Math.round((altM * 3.28084) / 50) * 50;
  const altKmStr = (altM / 1000).toFixed(1);
  const distKm = distM / 1000;
  const distMi = distKm * 0.621371;
  const distStr = distMi < 10 ? `${distMi.toFixed(1)} mi` : `${Math.round(distMi)} mi`;
  const opacityPct = Math.max(4, Math.min(100, Math.round(probe.cloudAlpha * 100)));

  // Check if ray intersects a secondary overlapping cloud deck (>=22% optical depth share)
  let secondaryOverlapLabel = "";
  if (probe.layerShares) {
    let bestSecId = null;
    let bestSecShare = 0.22;
    for (const [lid, share] of Object.entries(probe.layerShares)) {
      if (lid !== domId && share >= bestSecShare) {
        bestSecShare = share;
        bestSecId = lid;
      }
    }
    if (bestSecId) {
      const secMeta =
        (Array.isArray(layersArr) && layersArr.find((l) => l.id === bestSecId)) ||
        FALLBACK_LAYER_META[bestSecId];
      if (secMeta) {
        secondaryOverlapLabel = `+ ${secMeta.short_name}`;
      }
    }
  }

  const sources = Array.isArray(layerMeta.sources) ? layerMeta.sources.slice(0, 3) : [];
  const disclosure = layerMeta.hover_disclosure || "";
  const htmlKey = `${domId}|${confPct}|${altFtRounded}|${distStr}|${opacityPct}|${secondaryOverlapLabel}|${sources.join(";")}|${disclosure}`;

  if (htmlKey !== _lastTooltipHtmlKey) {
    _lastTooltipHtmlKey = htmlKey;
    const chipsHtml = sources
      .map((s) => `<span class="cht-source-chip">${escapeHtmlText(s)}</span>`)
      .join("");

    cloudHoverTooltipEl.innerHTML = `
      <div class="cht-top-row">
        <div class="cht-title-group">
          <span class="cht-layer-title">${escapeHtmlText(layerMeta.short_name || layerMeta.name)}</span>
          <span class="conf-pill conf-${confTier}">${confPct}% Confidence</span>
        </div>
        <button type="button" class="cht-close-btn" aria-label="Close cloud layer card">&times;</button>
      </div>
      <div class="cht-meta-row">
        <span>${altFtRounded.toLocaleString()} ft ASL (${altKmStr} km)</span>
        <span>•</span>
        <span>${distStr} away</span>
        <span>•</span>
        <span>${opacityPct}% opacity</span>
        ${secondaryOverlapLabel ? `<span>• ${escapeHtmlText(secondaryOverlapLabel)}</span>` : ""}
      </div>
      ${
        chipsHtml
          ? `<div class="cht-divider"></div><div class="cht-sources-row">${chipsHtml}</div>`
          : ""
      }
      ${disclosure ? `<p class="cht-disclosure">${escapeHtmlText(disclosure)}</p>` : ""}
    `;
  }

  cloudHoverTooltipEl.hidden = false;
  positionCloudHoverTooltip(meta.clientX, meta.clientY);
  setHoveredCloudLayerHighlight(domId);
};

cloudHoverTooltipEl?.addEventListener("click", (e) => {
  if (e.target.closest?.(".cht-close-btn")) {
    hideCloudHoverTooltip(true);
  }
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && cloudHoverTooltipEl && !cloudHoverTooltipEl.hidden) {
    hideCloudHoverTooltip(true);
  }
});

function updatePointerNDCFromCoords(clientX, clientY) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
}

function updatePointerNDC(event) {
  updatePointerNDCFromCoords(event.clientX, event.clientY);
}

renderer.domElement.addEventListener(
  "pointerleave",
  () => {
    if (hoveredLabelSprite) {
      hoveredLabelSprite = null;
      wakeRenderLoop(true);
    }
  },
  { passive: true }
);

renderer.domElement.addEventListener(
  "pointermove",
  (e) => {
    if (groundPanState) return;
    if (!terrainMeshRef || !state.terrainPatch) return;
    latestPointerClientX = e.clientX;
    latestPointerClientY = e.clientY;
    latestPointerButtons = e.buttons;
    if (e.buttons !== 0) {
      hideCloudHoverTooltip(true);
      if (hoveredLabelSprite) {
        hoveredLabelSprite = null;
        wakeRenderLoop(true);
      }
    }
    if (pointerHoverRafPending) return;
    pointerHoverRafPending = true;
    requestAnimationFrame(() => {
      pointerHoverRafPending = false;
      if (!terrainMeshRef || !state.terrainPatch) return;
      updatePointerNDCFromCoords(latestPointerClientX, latestPointerClientY);
      raycaster.setFromCamera(pointerNDC, camera);

      // Check if hovering any 3D floating card sprite -> enlarge smoothly for clear reading
      const visibleLabels = latestPointerButtons === 0 ? collectVisibleLabelSprites() : [];
      if (visibleLabels.length > 0) {
        const labelHits = raycaster.intersectObjects(visibleLabels, false);
        if (labelHits.length > 0) {
          const hitSprite = labelHits[0].object;
          if (hoveredLabelSprite !== hitSprite) {
            hoveredLabelSprite = hitSprite;
            wakeRenderLoop(true);
          }
          renderer.domElement.style.cursor = "pointer";
          if (hitSprite.userData?.labelText) {
            cursorCoordsBar.textContent = hitSprite.userData.labelText;
          }
          return;
        }
      }
      if (hoveredLabelSprite) {
        hoveredLabelSprite = null;
        wakeRenderLoop(true);
      }

      // Check if hovering a Glowing Quiet Light Pin first
      if (state.showQuietPins && quietPinMeshes.length > 0) {
        const qHits = raycaster.intersectObjects(quietPinMeshes, false);
        if (qHits.length > 0 && qHits[0].object.userData?.quietVp) {
          const qvp = qHits[0].object.userData.quietVp;
          renderer.domElement.style.cursor = "pointer";
          cursorCoordsBar.textContent = `${qvp.name} • Score ${Math.round(qvp.quiet_light_score)} • ${qvp.access_badge} • Click for Ideal Light`;
          return;
        }
      }

      // Check if hovering a 3D Viewpoint marker
      const vpHits = raycaster.intersectObjects(vpMarkerMeshes, false);
      if (vpHits.length > 0 && vpHits[0].object.userData?.vpIndex !== undefined) {
        const vpIdx = vpHits[0].object.userData.vpIndex;
        const vp = state.shootReport?.top_viewpoints?.[vpIdx];
        if (vp) {
          renderer.domElement.style.cursor = "pointer";
          cursorCoordsBar.textContent = `VP${vp.viewpoint_rank}: ${vp.viewpoint_label} (${vp.hike_distance_to_vp_miles} mi) • Click to highlight`;
          return;
        }
      }

      const terrHit = intersectTerrainHeightfield(raycaster.ray);
      const hoverBadgeEl = document.getElementById("trail-hover-badge");
      if (terrHit) {
        const { lat, lon, elevM } = worldToLatLonElev(terrHit.point);
        const elevFt = Math.round(elevM * 3.28084);
        const trailHit = state.showParkTrails
          ? findNearestRenderedTrailHit(terrHit.point.x, terrHit.point.z, 170)
          : null;
        if (trailHit) {
          const nearTrail = trailHit.trail;
          renderer.domElement.style.cursor = latestPointerButtons !== 0 ? "grabbing" : "pointer";
          const photoEval = evaluateTrailPointPhotoScore(trailHit.x, trailHit.y, trailHit.z);
          let canopyTag = "";
          const decodedCanopy = getDecodedTrailCanopySamples(
            nearTrail,
            state.parkExplorerData?.canopy_ring_meta || null
          );
          const activeTarget = getActiveTrailPhotoTargetWorld();
          if (decodedCanopy && activeTarget) {
            const cState = evaluateTrailVertexCanopyState(
              decodedCanopy,
              trailHit.origIdx ?? 0,
              trailHit.x,
              trailHit.y,
              trailHit.z,
              activeTarget.pos
            );
            canopyTag =
              cState > 0.75
                ? " · Open View"
                : cState > 0.25
                  ? " · Tree Window (±40 ft)"
                  : " · Tree-Screened";
          }
          if (photoEval) {
            const msg = `${photoEval.badge}${canopyTag} · ${nearTrail.name} (${nearTrail.distance_miles} mi) → ${photoEval.subjectName} (${photoEval.detail})`;
            cursorCoordsBar.textContent = msg;
            if (hoverBadgeEl) {
              hoverBadgeEl.textContent = msg;
              hoverBadgeEl.hidden = false;
            }
          } else {
            cursorCoordsBar.textContent = `Trail: ${nearTrail.name} (${nearTrail.distance_miles} mi · ${nearTrail.difficulty}) • ${elevFt.toLocaleString()} ft • Click to inspect`;
            if (hoverBadgeEl) hoverBadgeEl.hidden = true;
          }
        } else {
          renderer.domElement.style.cursor = latestPointerButtons !== 0 ? "grabbing" : "grab";
          cursorCoordsBar.textContent = `${lat.toFixed(4)}, ${lon.toFixed(4)} • ${elevFt.toLocaleString()} ft • Drag: Pan · ⌘+Drag: Rotate · Click trail or cloud to inspect`;
          if (hoverBadgeEl) hoverBadgeEl.hidden = true;
        }
      } else {
        renderer.domElement.style.cursor = latestPointerButtons !== 0 ? "grabbing" : "grab";
        if (hoverBadgeEl) hoverBadgeEl.hidden = true;
        const d = raycaster.ray.direction;
        // Local scene coordinates: +X = East, -Z = North, +Y = Up
        const azDeg = ((Math.atan2(d.x, -d.z) * 180) / Math.PI + 360) % 360;
        const elDeg = (Math.asin(Math.max(-1, Math.min(1, d.y))) * 180) / Math.PI;
        cursorCoordsBar.textContent = `Sky Azimuth ${azDeg.toFixed(1)}° (${compassLabel(azDeg)}) • Elev ${elDeg >= 0 ? "+" : ""}${elDeg.toFixed(1)}° • Click cloud to inspect layer`;
      }
    });
  },
  { passive: true }
);

let tripodRequestSeq = 0;
let groundPanState = null;
const _groundPanHit = new THREE.Vector3();

function endGroundPanDrag() {
  if (!groundPanState) return;
  try {
    if (renderer.domElement.hasPointerCapture?.(groundPanState.pointerId)) {
      renderer.domElement.releasePointerCapture(groundPanState.pointerId);
    }
  } catch (_) {}
  groundPanState = null;
  controls.enabled = true;
  renderer.domElement.style.cursor = "grab";
}

// Capture-phase 1:1 ground-locked drag pan (zero damping lag — cursor stays glued to grabbed terrain point)
renderer.domElement.addEventListener(
  "pointerdown",
  (e) => {
    const inMapView = state.cameraMode === "orbit" || state.cameraMode === "map2d";
    if (
      !inMapView ||
      e.button !== 0 ||
      e.metaKey ||
      e.ctrlKey ||
      e.shiftKey ||
      !terrainMeshRef ||
      !state.terrainPatch
    ) {
      endGroundPanDrag();
      return;
    }

    updatePointerNDCFromCoords(e.clientX, e.clientY);
    raycaster.setFromCamera(pointerNDC, camera);
    const terrHit = intersectTerrainHeightfield(raycaster.ray);
    let anchor = null;
    if (terrHit) {
      anchor = terrHit.point.clone();
    } else {
      const fallbackPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -controls.target.y);
      const pt = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(fallbackPlane, pt)) {
        anchor = pt;
      }
    }
    if (!anchor) return;

    const startRayCam = camera.clone();
    startRayCam.updateMatrixWorld(true);
    startRayCam.updateProjectionMatrix();

    groundPanState = {
      pointerId: e.pointerId,
      anchor,
      plane: new THREE.Plane(new THREE.Vector3(0, 1, 0), -anchor.y),
      startCamPos: camera.position.clone(),
      startTarget: controls.target.clone(),
      startRayCam,
    };
    controls.enabled = false;
    renderer.domElement.style.cursor = "grabbing";
    try {
      renderer.domElement.setPointerCapture?.(e.pointerId);
    } catch (_) {}
  },
  { capture: true }
);

renderer.domElement.addEventListener(
  "pointermove",
  (e) => {
    if (!groundPanState || e.pointerId !== groundPanState.pointerId) return;
    updatePointerNDCFromCoords(e.clientX, e.clientY);
    raycaster.setFromCamera(pointerNDC, groundPanState.startRayCam);
    if (!raycaster.ray.intersectPlane(groundPanState.plane, _groundPanHit)) return;

    // Guard against near-horizon grazing rays projecting far away
    const rawDx = groundPanState.anchor.x - _groundPanHit.x;
    const rawDz = groundPanState.anchor.z - _groundPanHit.z;
    const maxStep = (state.terrainPatch?.span_m || 28000) * 1.15;
    if (!Number.isFinite(rawDx) || !Number.isFinite(rawDz) || Math.hypot(rawDx, rawDz) > maxStep) {
      return;
    }

    const bound = (state.terrainPatch?.span_m || 28000) * 0.62;
    const nextTx = Math.max(-bound, Math.min(bound, groundPanState.startTarget.x + rawDx));
    const nextTz = Math.max(-bound, Math.min(bound, groundPanState.startTarget.z + rawDz));
    const appliedDx = nextTx - groundPanState.startTarget.x;
    const appliedDz = nextTz - groundPanState.startTarget.z;

    controls.target.set(nextTx, groundPanState.startTarget.y, nextTz);
    camera.position.set(
      groundPanState.startCamPos.x + appliedDx,
      groundPanState.startCamPos.y,
      groundPanState.startCamPos.z + appliedDz
    );
    camera.updateMatrixWorld();
    wakeRenderLoop(true);
  },
  { capture: true }
);

window.addEventListener("pointercancel", endGroundPanDrag);
window.addEventListener("blur", endGroundPanDrag);

// Capture-phase cursor-centered map zoom: keeps the 3D terrain point under the mouse locked on screen
const _zoomAnchor = new THREE.Vector3();
const _zoomLookDir = new THREE.Vector3();
const _zoomAlignedTarget = new THREE.Vector3();
const _zoomNextCam = new THREE.Vector3();
const _zoomNextTarget = new THREE.Vector3();
const _zoomToAnchor = new THREE.Vector3();
const _zoomFallbackPlane = new THREE.Plane();
const _zoomPlaneUp = new THREE.Vector3(0, 1, 0);

renderer.domElement.addEventListener(
  "wheel",
  (e) => {
    const inMapView = state.cameraMode === "orbit" || state.cameraMode === "map2d";
    if (!inMapView) return;

    e.preventDefault();
    e.stopImmediatePropagation();

    let dy = e.deltaY;
    if (e.deltaMode === 1) dy *= 16;
    else if (e.deltaMode === 2) dy *= 400;
    if (!Number.isFinite(dy) || dy === 0) return;
    dy = Math.max(-320, Math.min(320, dy));

    // Snappy exponential zoom factor (< 1 zooms in toward cursor, > 1 zooms out from cursor)
    const sensitivity = e.ctrlKey ? 0.015 : 0.0045;
    const requestedScale = Math.max(0.28, Math.min(3.5, Math.exp(dy * sensitivity)));

    if (groundPanState) endGroundPanDrag();

    // 1. Intersect the 3D terrain heightfield directly under the mouse cursor
    updatePointerNDCFromCoords(e.clientX, e.clientY);
    raycaster.setFromCamera(pointerNDC, camera);

    let hasAnchor = false;
    if (terrainMeshRef && state.terrainPatch) {
      const terrHit = intersectTerrainHeightfield(raycaster.ray);
      if (terrHit) {
        _zoomAnchor.copy(terrHit.point);
        hasAnchor = true;
      }
    }
    if (!hasAnchor) {
      _zoomFallbackPlane.set(_zoomPlaneUp, -controls.target.y);
      if (raycaster.ray.intersectPlane(_zoomFallbackPlane, _zoomAnchor)) {
        const distToPlane = _zoomAnchor.distanceTo(camera.position);
        const maxFallback = (state.terrainPatch?.span_m || 28000) * 3.5;
        if (Number.isFinite(distToPlane) && distToPlane > 5 && distToPlane < maxFallback) {
          hasAnchor = true;
        }
      }
    }
    if (!hasAnchor) {
      _zoomAnchor.copy(controls.target);
    }

    // 2. Align OrbitControls target along the current view ray at the cursor anchor's depth
    //    (keeps camera pitch/yaw identical while matching zoom distance limits to the hovered terrain)
    _zoomLookDir.subVectors(controls.target, camera.position);
    const curTargetDist = _zoomLookDir.length();
    if (curTargetDist < 1e-4) return;
    _zoomLookDir.divideScalar(curTargetDist);

    const minDist = Math.max(controls.minDistance || 2.5, 45);
    const maxDist = controls.maxDistance || 95000;
    const anchorForwardDist = _zoomToAnchor
      .subVectors(_zoomAnchor, camera.position)
      .dot(_zoomLookDir);
    const alignedDist =
      Number.isFinite(anchorForwardDist) && anchorForwardDist > 1
        ? Math.max(minDist, Math.min(maxDist, anchorForwardDist))
        : curTargetDist;

    _zoomAlignedTarget.copy(camera.position).addScaledVector(_zoomLookDir, alignedDist);

    // 3. Clamp zoom scale to distance bounds
    const distToAnchor = camera.position.distanceTo(_zoomAnchor);
    const minScale = Math.max(
      minDist / Math.max(alignedDist, 1e-4),
      45 / Math.max(distToAnchor, 1e-4)
    );
    const maxScale = maxDist / Math.max(alignedDist, 1e-4);

    if (minScale > 1.0 && requestedScale < 1.0) return;
    if (maxScale < 1.0 && requestedScale > 1.0) return;

    let scale = requestedScale;
    if (requestedScale < 1.0) {
      scale = Math.max(requestedScale, Math.min(1.0, minScale));
    } else {
      scale = Math.min(requestedScale, Math.max(1.0, maxScale));
    }

    // Apply uniform homothety around _zoomAnchor: _zoomAnchor projects to the exact same screen pixel
    _zoomNextCam.subVectors(camera.position, _zoomAnchor).multiplyScalar(scale).add(_zoomAnchor);
    _zoomNextTarget
      .subVectors(_zoomAlignedTarget, _zoomAnchor)
      .multiplyScalar(scale)
      .add(_zoomAnchor);

    // Keep camera safely above the local terrain surface when zooming in steeply
    if (state.terrainPatch && scale < 1.0) {
      const halfSpan = state.terrainPatch.span_m * 0.495;
      if (Math.abs(_zoomNextCam.x) <= halfSpan && Math.abs(_zoomNextCam.z) <= halfSpan) {
        const groundY = sampleLocalTerrainY(_zoomNextCam.x, -_zoomNextCam.z);
        const minCamY = groundY + 25;
        if (_zoomNextCam.y < minCamY) {
          const denom = camera.position.y - _zoomAnchor.y;
          if (Math.abs(denom) > 1e-3) {
            const safeScale = (minCamY - _zoomAnchor.y) / denom;
            if (safeScale >= 1.0) return;
            scale = Math.max(scale, safeScale);
            _zoomNextCam
              .subVectors(camera.position, _zoomAnchor)
              .multiplyScalar(scale)
              .add(_zoomAnchor);
            _zoomNextTarget
              .subVectors(_zoomAlignedTarget, _zoomAnchor)
              .multiplyScalar(scale)
              .add(_zoomAnchor);
          } else {
            return;
          }
        }
      }
    }

    // Keep target within horizontal map bounds
    const bound = (state.terrainPatch?.span_m || 28000) * 0.72;
    if (Math.abs(_zoomNextTarget.x) > bound || Math.abs(_zoomNextTarget.z) > bound) {
      const clampedTx = Math.max(-bound, Math.min(bound, _zoomNextTarget.x));
      const clampedTz = Math.max(-bound, Math.min(bound, _zoomNextTarget.z));
      const shiftX = clampedTx - _zoomNextTarget.x;
      const shiftZ = clampedTz - _zoomNextTarget.z;
      _zoomNextTarget.x = clampedTx;
      _zoomNextTarget.z = clampedTz;
      _zoomNextCam.x += shiftX;
      _zoomNextCam.z += shiftZ;
    }

    camera.position.copy(_zoomNextCam);
    controls.target.copy(_zoomNextTarget);
    camera.updateMatrixWorld();
    wakeRenderLoop(true);
  },
  { capture: true, passive: false }
);

renderer.domElement.addEventListener("selectstart", (e) => e.preventDefault());

renderer.domElement.addEventListener("pointerdown", (e) => {
  window.getSelection?.()?.removeAllRanges?.();
  pointerDownPos = { x: e.clientX, y: e.clientY };
  latestPointerButtons = e.buttons;
  hideCloudHoverTooltip(true);
  if (hoveredLabelSprite) {
    hoveredLabelSprite = null;
    wakeRenderLoop(true);
  }
});

renderer.domElement.addEventListener("pointerup", async (e) => {
  endGroundPanDrag();
  if (e.button !== 0 || (state.cameraMode !== "orbit" && state.cameraMode !== "map2d")) return;
  const moveDist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
  if (moveDist > 14 || !terrainMeshRef || !state.terrainPatch || !state.shootReport) return;

  updatePointerNDC(e);
  raycaster.setFromCamera(pointerNDC, camera);

  const terrHit = intersectTerrainHeightfield(raycaster.ray);
  const hits = terrHit ? [terrHit] : [];

  // 0. Check if user clicked directly on a Glowing Quiet Light Pin
  if (state.showQuietPins && quietPinMeshes.length > 0) {
    const qHits = raycaster.intersectObjects(quietPinMeshes, false);
    if (
      qHits.length > 0 &&
      qHits[0].object.userData?.quietVp &&
      (hits.length === 0 || qHits[0].distance <= hits[0].distance + 120)
    ) {
      selectQuietViewpointPin(qHits[0].object.userData.quietVp, true);
      return;
    }
  }

  // 1. Check if the user clicked directly on a 3D Viewpoint Marker Pillar (VP1..VP3)
  const vpHits = raycaster.intersectObjects(vpMarkerMeshes, false);
  if (
    vpHits.length > 0 &&
    vpHits[0].object.userData?.vpIndex !== undefined &&
    (hits.length === 0 || vpHits[0].distance <= hits[0].distance + 45)
  ) {
    const vpIdx = vpHits[0].object.userData.vpIndex;
    selectViewpoint(vpIdx, true);
    return;
  }

  // 2. Sky click -> inspect cloud deck on click (not hover!)
  if (hits.length === 0) {
    if (state.showAtmosphere) {
      volumetricEngine.requestCloudProbe(
        raycaster.ray.origin,
        raycaster.ray.direction,
        116000.0,
        { clientX: e.clientX, clientY: e.clientY, mode: "click", isOffTrail: false }
      );
      wakeRenderLoop(true);
    }
    return;
  }

  if (state.clickMode === "target") {
    const { lat, lon } = worldToLatLonElev(hits[0].point);
    state.showViewshed = true;
    document.getElementById("toggle-viewshed").checked = true;
    const customName = `Custom Peak (${lat.toFixed(4)}, ${lon.toFixed(4)})`;
    await loadLandmarkScenario({ lat, lon, name: customName });
    return;
  }

  let clickWorldPt = hits[0].point;
  let clickedTrailName = null;
  if (renderedTrailIndex.length > 0) {
    const trailHit = findNearestRenderedTrailHit(hits[0].point.x, hits[0].point.z, 170);
    if (!trailHit) {
      // Off-trail click: if clicking a cloud/fog layer above terrain, open the pinned cloud card; otherwise show gentle trail hint
      if (state.showAtmosphere) {
        volumetricEngine.requestCloudProbe(
          raycaster.ray.origin,
          raycaster.ray.direction,
          Math.max(15.0, hits[0].distance),
          { clientX: e.clientX, clientY: e.clientY, mode: "click", isOffTrail: true }
        );
        wakeRenderLoop(true);
      } else {
        const hoverBadgeEl = document.getElementById("trail-hover-badge");
        const hint = "Click on a trail to inspect light & sightline · Drag to pan · ⌘+Drag to rotate";
        cursorCoordsBar.textContent = hint;
        if (hoverBadgeEl) {
          hoverBadgeEl.textContent = hint;
          hoverBadgeEl.hidden = false;
        }
      }
      return;
    }
    clickWorldPt = new THREE.Vector3(trailHit.x, trailHit.y, trailHit.z);
    clickedTrailName = trailHit.trail.name;
  }

  const { lat, lon, elevM } = worldToLatLonElev(clickWorldPt);
  state.lastClickedSpot = { lat, lon, elevM, label: clickedTrailName };

  // Unified Instant Spot Light Inspector + Sightline Enrichment (<300ms) from snapped trail point
  state.selectedVpIndex = -1;
  highlightSelectedVpCard();
  buildTrailsAndSightlines();

  const reqId = ++tripodRequestSeq;
  const instantReport = buildInstantClientTripodReport(lat, lon, elevM);
  if (instantReport) {
    state.customTripodReport = instantReport;
    renderCustomTripodPinAndCrossSection(instantReport);
    updateSunRaysAndShader();
  }
  inspectSpotLightAt(lat, lon, reqId, clickedTrailName);

  // Sub-millisecond (<0.3 ms) Rust WASM curved-Earth sightline & 360° DEM horizon refinement
  const lmTarget = state.shootReport.target_landmark;
  const wasmAimLat = instantReport?.target_lat ?? lmTarget.summit_lat ?? lmTarget.upper_face_lat;
  const wasmAimLon = instantReport?.target_lon ?? lmTarget.summit_lon ?? lmTarget.upper_face_lon;
  const wasmAimZ = instantReport?.target_elevation_m ?? lmTarget.summit_elevation_m ?? lmTarget.upper_face_z_m;
  volumetricEngine
    .raycastTripodWasm(lat, lon, wasmAimLat, wasmAimLon, wasmAimZ)
    .then((wasmHit) => {
      if (!wasmHit || reqId !== tripodRequestSeq || !state.customTripodReport?._isComputingBackend) {
        return;
      }
      const d = wasmHit.data;
      if (d && d.length >= 203) {
        const wasmProfile = [];
        for (let s = 0; s <= 64; s++) {
          const base = 8 + s * 3;
          wasmProfile.push([
            Math.round(d[base]),
            Math.round(d[base + 1] * 10) / 10,
            Math.round(d[base + 2] * 10) / 10,
          ]);
        }
        const cur = state.customTripodReport;
        cur.tripod_elevation_m = Math.round(d[0] * 10) / 10;
        cur.tripod_elevation_ft = Math.round(d[0] * 3.28084);
        // Preserve multi-aspect crown visibility if already clear on a facing rim/summit
        if (d[6] > 0.5) {
          cur.sightline.is_visible = true;
        }
        cur.sightline.composition_score = Math.round(d[7] * 10) / 10;
        cur.sightline_profile_m = wasmProfile;
        renderCustomTripodPinAndCrossSection(cur);
      }
    });

  // Enrich asynchronously with backend trailhead routing & 360° keyhole light notches
  try {
    const lm = state.shootReport.target_landmark;
    const url = `/api/tripod-los?tripod_lat=${lat.toFixed(5)}&tripod_lon=${lon.toFixed(5)}&target_lat=${lm.summit_lat}&target_lon=${lm.summit_lon}&target_name=${encodeURIComponent(lm.name)}&date=${encodeURIComponent(state.date)}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Tripod LOS error ${res.status}`);
    const tripodRep = await res.json();
    if (reqId !== tripodRequestSeq) return;
    state.customTripodReport = tripodRep;
    renderCustomTripodPinAndCrossSection(tripodRep);
    updateSunRaysAndShader();
  } catch (err) {
    console.error("Tripod LOS enrichment failed:", err);
  }
});

// ============================================================================
// UI Event Listeners
// ============================================================================
syncSliderValue(timeScrubber);

let scrubberRafPending = false;
let scrubberSettleTimer = 0;

function scheduleScrubberSettleBake() {
  if (scrubberSettleTimer) clearTimeout(scrubberSettleTimer);
  scrubberSettleTimer = setTimeout(() => {
    scrubberSettleTimer = 0;
    isScrubbingTime = false;
    if (terrainShaderMaterial) {
      volumetricEngine.updateTerrainBakeUniforms({
        sunDirENU: terrainShaderMaterial.uniforms.uSunDirENU.value,
        showViewshed: state.showViewshed,
        isScrubbing: false,
      });
    }
    wakeRenderLoop(false);
  }, 95);
}

timeScrubber.addEventListener("input", () => {
  if (state.isPlayingSun) {
    state.isPlayingSun = false;
    const pb = document.getElementById("btn-play-sun");
    if (pb) {
      pb.textContent = "▶";
      pb.classList.remove("is-active");
    }
  }
  isScrubbingTime = true;
  wakeRenderLoop(true);
  state.currentMinutes = parseFloat(timeScrubber.value);
  syncSliderValue(timeScrubber);
  scheduleScrubberSettleBake();
  if (scrubberRafPending) return;
  scrubberRafPending = true;
  requestAnimationFrame(() => {
    scrubberRafPending = false;
    updateSunRaysAndShader();
  });
});

timeScrubber.addEventListener("change", () => {
  state.currentMinutes = parseFloat(timeScrubber.value);
  syncSliderValue(timeScrubber);
  updateSunRaysAndShader();
  scheduleScrubberSettleBake();
});

document.getElementById("query-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  state.date = document.getElementById("shoot-date").value;
  state.maxMiles = parseFloat(document.getElementById("max-miles").value);
  const typedSpot = document.getElementById("spot-search-input")?.value?.trim() || "";
  const activeName = state.customCoord ? state.customCoord.name : state.landmark;
  if (typedSpot && typedSpot.toLowerCase() !== activeName.toLowerCase()) {
    try {
      const qs = new URLSearchParams({ q: typedSpot, limit: "5" });
      const res = await fetch(`/api/search-spots?${qs.toString()}`);
      if (res.ok) {
        const data = await res.json();
        const match = data.results?.[0];
        if (match) {
          const lmSelect = document.getElementById("landmark-select");
          if (match.preset_landmark && lmSelect) {
            lmSelect.value = match.preset_landmark;
            state.landmark = match.preset_landmark;
            loadLandmarkScenario(null);
          } else {
            state.landmark = match.name;
            loadLandmarkScenario({ lat: match.lat, lon: match.lon, name: match.name });
          }
          return;
        }
      }
    } catch (_) {}
  }
  loadLandmarkScenario(state.customCoord);
});

document.getElementById("landmark-select").addEventListener("change", (e) => {
  const sel = e.target;
  const opt = sel.selectedOptions?.[0];
  state.landmark = sel.value;
  const lat = parseFloat(opt?.dataset?.lat || "");
  const lon = parseFloat(opt?.dataset?.lon || "");
  if (Number.isFinite(lat) && Number.isFinite(lon)) {
    loadLandmarkScenario({ lat, lon, name: sel.value });
  } else {
    loadLandmarkScenario(null);
  }
});

document.getElementById("shoot-date").addEventListener("change", (e) => {
  state.date = e.target.value;
  loadLandmarkScenario(state.customCoord);
});

document.getElementById("max-miles").addEventListener("change", (e) => {
  state.maxMiles = parseFloat(e.target.value);
  loadLandmarkScenario(state.customCoord);
});

if (btnOrbitMode) {
  btnOrbitMode.addEventListener("click", () => setCameraMode("orbit"));
}

document.getElementById("viewport-weather-pill")?.addEventListener("click", () => {
  if (weatherDisclosure) {
    weatherDisclosure.open = true;
    weatherDisclosure.scrollIntoView({ behavior: "smooth", block: "nearest" });
    updateSunRaysAndShader();
  }
});

// Toggle 3D sky station billboards when the user opens/closes the Weather Ray-Path or Astro disclosure
weatherDisclosure?.addEventListener("toggle", () => {
  updateSunRaysAndShader();
});

document.getElementById("astro-disclosure")?.addEventListener("toggle", () => {
  updateSunRaysAndShader();
});

// Click Mode Switcher (Inspect Point vs. Set Target)
const btnClickTripod = document.getElementById("btn-click-tripod");
const btnClickTarget = document.getElementById("btn-click-target");

btnClickTripod.addEventListener("click", () => {
  state.clickMode = "tripod";
  btnClickTripod.classList.add("is-active-emerald");
  btnClickTarget.classList.remove("is-active");
});

btnClickTarget.addEventListener("click", () => {
  state.clickMode = "target";
  btnClickTarget.classList.add("is-active");
  btnClickTripod.classList.remove("is-active-emerald");
});

// Surface Style Switcher (Granite Relief, USGS Satellite, Topo Contours) — remembers Orbit & Viewfinder separately
const surfBtns = [
  document.getElementById("btn-surf-granite"),
  document.getElementById("btn-surf-aerial"),
  document.getElementById("btn-surf-topo"),
];

surfBtns.forEach((btn, idx) => {
  btn?.classList.toggle("is-active", idx === state.surfaceStyle);
  btn?.addEventListener("click", () => {
    if (isViewfinderCameraMode()) {
      state.viewfinderSurfaceStyle = idx;
    } else {
      state.orbitSurfaceStyle = idx;
    }
    applyActiveCameraSurfaceStyle();
    updateSunRaysAndShader();
    wakeRenderLoop(true);
  });
});

document.getElementById("btn-vf-canopy-band")?.addEventListener("click", () => {
  state.showViewfinderCanopyBand = !state.showViewfinderCanopyBand;
  viewfinderCanopyGroup.visible =
    isViewfinderCameraMode() && state.showViewfinderCanopyBand && viewfinderCanopyGroup.children.length > 0;
  applyActiveCameraSurfaceStyle();
  wakeRenderLoop(true);
});

document.getElementById("btn-vf-surface-toggle")?.addEventListener("click", () => {
  state.viewfinderSurfaceStyle = state.viewfinderSurfaceStyle === 0 ? 1 : 0;
  applyActiveCameraSurfaceStyle();
  updateSunRaysAndShader();
  wakeRenderLoop(true);
});

document.getElementById("toggle-viewshed").addEventListener("change", (e) => {
  state.showViewshed = e.target.checked;
  updateSunRaysAndShader();
});

document.getElementById("toggle-sun-beams").addEventListener("change", (e) => {
  state.showSunBeams = e.target.checked;
  updateSunRaysAndShader();
});

document.getElementById("toggle-light-field")?.addEventListener("change", (e) => {
  state.showLightField = e.target.checked;
  updateSunRaysAndShader();
});

function syncFluidLabButtons() {
  const chk = document.getElementById("toggle-atmosphere");
  if (chk) chk.checked = state.showAtmosphere;
  const pill = document.getElementById("viewport-gpu-pill");
  if (pill) {
    pill.setAttribute("aria-pressed", String(state.showAtmosphere));
    pill.classList.toggle("is-fluid-active", state.showAtmosphere);
    if (!state.showAtmosphere) {
      pill.textContent = "3D Clouds: Off";
    } else if (!volumetricEngine.evolveFluid) {
      pill.textContent = "3D Clouds · Live";
    }
  }
  const badge = document.getElementById("fluid-perf-badge");
  if (badge && !state.showAtmosphere) {
    badge.textContent = "2D Sky Mode";
  }
  const evolveBtn = document.getElementById("btn-toggle-fluid-evolve");
  if (evolveBtn) {
    evolveBtn.classList.toggle("is-active", volumetricEngine.evolveFluid);
    evolveBtn.textContent = volumetricEngine.evolveFluid ? "⏸ Pause" : "▶ Resume";
  }
}

function setFluidLabEnabled(enabled) {
  state.showAtmosphere = Boolean(enabled);
  if (!state.showAtmosphere) {
    volumetricEngine.evolveFluid = false;
    hideCloudHoverTooltip(true);
  }
  syncFluidLabButtons();
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

function setFogSliceBand(band) {
  const valid = ["p10", "p50", "p90", "off"].includes(band) ? band : "p50";
  state.fogSliceBand = valid;
  document.querySelectorAll("[data-fog-band]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.fogBand === valid);
  });
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

let terrainSpanReloadSeq = 0;

function syncTerrainSpanButtons() {
  document.querySelectorAll("[data-terrain-span]").forEach((btn) => {
    btn.classList.toggle("is-active", Number(btn.dataset.terrainSpan) === state.terrainSpanM);
  });
}

async function setTerrainSpanM(spanM) {
  const validSpan = [12000, 28000, 48000].includes(Number(spanM)) ? Number(spanM) : 28000;
  if (validSpan === state.terrainSpanM && state.terrainPatch?.span_m === validSpan) return;
  state.terrainSpanM = validSpan;
  try {
    localStorage.setItem("pp_terrain_span_m", String(validSpan));
  } catch (_) {}
  syncTerrainSpanButtons();

  const lm = state.shootReport?.target_landmark;
  if (!lm) return;
  const reqId = ++terrainSpanReloadSeq;
  setGlobalLoadingState({
    visible: true,
    title: `${lm.name || state.landmark} · ${(validSpan / 1000).toFixed(0)} km`,
    subtitle: `Expanding 3D terrain to ${(validSpan / 1000).toFixed(0)} × ${(validSpan / 1000).toFixed(0)} km…`,
    steps: { sightlines: "done", terrain: "active", weather: state.weatherReport ? "done" : "pending" },
  });
  try {
    const patch = await fetchBinaryOrJsonTerrainPatch(
      lm.summit_lat,
      lm.summit_lon,
      validSpan,
      gridSizeForTerrainSpan(validSpan)
    );
    if (reqId !== terrainSpanReloadSeq) return;
    state.terrainPatch = patch;
    buildTerrainMesh();
    buildTrailsAndSightlines();
    if (state.customTripodReport && !inspectorCard.hidden) {
      renderCustomTripodPinAndCrossSection(state.customTripodReport);
    }
    setCameraMode(state.cameraMode);
    updateSunRaysAndShader();
    update3DLabelSprites(0.05);
    volumetricEngine.renderPipeline(worldScene, overlayScene, 0.016, state.showAtmosphere);
    wakeRenderLoop(true);
  } catch (err) {
    console.error("Failed to reload terrain span:", err);
  } finally {
    if (reqId === terrainSpanReloadSeq) {
      setGlobalLoadingState({ visible: false });
    }
  }
}

syncTerrainSpanButtons();

document.querySelectorAll("[data-terrain-span]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setTerrainSpanM(Number(btn.dataset.terrainSpan));
  });
});

document.getElementById("toggle-atmosphere")?.addEventListener("change", (e) => {
  setFluidLabEnabled(e.target.checked);
});

document.querySelectorAll("[data-fog-band]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setFogSliceBand(btn.dataset.fogBand);
  });
});

document.querySelectorAll("#vf-lens-bar [data-focal-mm]").forEach((btn) => {
  btn.addEventListener("click", () => {
    applyViewfinderFocalLength(Number(btn.dataset.focalMm), true);
  });
});

document.querySelectorAll("#vf-vp-switcher [data-vf-vp]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const idx = Number(btn.dataset.vfVp);
    if (state.shootReport?.top_viewpoints?.[idx]) {
      setCameraMode(`vp-${idx}`);
    }
  });
});

document.getElementById("btn-enter-vp-vf")?.addEventListener("click", () => {
  const idx = state.selectedVpIndex >= 0 ? state.selectedVpIndex : 0;
  if (state.shootReport?.top_viewpoints?.[idx]) {
    setCameraMode(`vp-${idx}`);
  } else if (state.customTripodReport) {
    setCameraMode("custom-tripod");
  }
});

document.getElementById("toggle-sightlines").addEventListener("change", (e) => {
  state.showSightlines = e.target.checked;
  trailsGroup.visible = state.showSightlines && state.cameraMode === "orbit";
});

document.getElementById("toggle-alpenglow-zone").addEventListener("change", (e) => {
  state.highlightLandingZone = e.target.checked;
  updateSunRaysAndShader();
});

document.getElementById("btn-enter-custom-vf").addEventListener("click", () => {
  if (state.customTripodReport) {
    setCameraMode("custom-tripod");
  }
});

document.getElementById("btn-close-inspector").addEventListener("click", () => {
  inspectorCard.hidden = true;
  disposeObjectTree(customPinGroup);
  disposeObjectTree(recommendedTrailGroup);
  state.selectedRecTrailId = null;
  document.querySelectorAll("#recommended-trails-list .rec-trail-card.is-active").forEach((el) => {
    el.classList.remove("is-active");
  });
  if (state.selectedVpIndex === -1) {
    state.selectedVpIndex = 0;
    highlightSelectedVpCard();
    buildTrailsAndSightlines();
  }
});

// ============================================================================
// One-Click Offline Backcountry Field Card Generator (Self-Contained HTML/Print)
// ============================================================================
function escapeFieldCardHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function buildOfflineFieldCardHtml() {
  const sr = state.shootReport;
  const wr = state.weatherReport;
  const lm = sr?.target_landmark || { name: state.landmark, summit_elevation_ft: 0, vertical_relief_ft: 0, summit_lat: 0, summit_lon: 0 };
  const cal = wr?.calibrated_probabilities || {};
  const inv = wr?.inversion_model || {};
  const mirror = wr?.lake_mirror_reflection || null;
  const astro = sr?.astro_night_summary || {};
  const { focalMm, hfovDeg, vfovDeg } = focalLengthToFov(state.focalLengthMm);

  const p10 = Math.round(cal.transmittance_p10_pct ?? wr?.transmittance_p10_pct ?? 0);
  const p50 = Math.round(cal.transmittance_p50_pct ?? wr?.transmittance_p50_pct ?? wr?.ray_transmittance_pct ?? 0);
  const p90 = Math.round(cal.transmittance_p90_pct ?? wr?.transmittance_p90_pct ?? p50);
  const fogP50 = Math.round(inv.fog_top_p50_ft ?? inv.fog_top_ft ?? 0);
  const fogP10 = Math.round(inv.fog_top_p10_ft ?? Math.max(0, fogP50 - 320));
  const fogP90 = Math.round(inv.fog_top_p90_ft ?? (fogP50 + 320));
  const fogVerdict = inv.breakout_verdict || (lm.summit_elevation_ft > fogP50 ? "Above Fog Sea" : "Check Fog Lid");
  const activeArchId = state.activeArchetypeId || wr?.light_archetypes?.dominant_id || "filtered_gold";
  const activeArchMeta = getArchetypeMeta(activeArchId);
  const activeArchProb =
    state.activeArchetypeDist?.probabilities?.[activeArchId] ??
    wr?.light_archetypes?.probabilities?.[activeArchId] ??
    "--";
  const activeArchRef = activeArchMeta.field_reference || {};

  const vps = sr?.top_viewpoints || [];
  const vpRowsHtml = vps.length
    ? vps
        .map((vp) => {
          const sched = vp.schedules?.[0] || {};
          const hrs = Math.floor((vp.hike_duration_to_vp_minutes || 0) / 60);
          const mins = (vp.hike_duration_to_vp_minutes || 0) % 60;
          const dur = hrs > 0 ? `${hrs}h ${mins}m` : `${mins}m`;
          return `
            <tr>
              <td><strong>VP${escapeFieldCardHtml(vp.viewpoint_rank)}</strong> ${escapeFieldCardHtml(vp.viewpoint_label)}</td>
              <td>${escapeFieldCardHtml(vp.trailhead_name)}<br><small>${vp.hike_distance_to_vp_miles} mi · +${Math.round(vp.elevation_gain_to_vp_feet || 0).toLocaleString()} ft · ${dur}</small></td>
              <td>${vp.sightline?.bearing_to_landmark_deg ?? "--"}° ${escapeFieldCardHtml(vp.sightline?.compass_direction || "")}<br><small>${vp.sightline?.distance_to_landmark_miles ?? "--"} mi · ${escapeFieldCardHtml(vp.sightline?.recommended_focal_length_mm || "")}</small></td>
              <td>Depart <strong>${escapeFieldCardHtml(sched.recommended_trailhead_departure_local || "--:--")}</strong><br>Peak <strong>${escapeFieldCardHtml(sched.peak_light_local || "--:--")}</strong> (${escapeFieldCardHtml(sched.shooting_window_local || "--")})</td>
            </tr>`;
        })
        .join("")
    : `<tr><td colspan="4">No viewpoint trails loaded yet.</td></tr>`;

  const customTripodSection = state.customTripodReport
    ? `<section class="card">
         <h2>Active Custom Tripod Sightline</h2>
         <p><strong>GPS:</strong> ${state.customTripodReport.tripod_lat.toFixed(5)}, ${state.customTripodReport.tripod_lon.toFixed(5)} · <strong>Elev:</strong> ${Math.round(state.customTripodReport.tripod_elevation_ft).toLocaleString()} ft ASL · <strong>Bearing:</strong> ${state.customTripodReport.sightline?.bearing_to_landmark_deg}° ${escapeFieldCardHtml(state.customTripodReport.sightline?.compass_direction)} · <strong>Distance:</strong> ${state.customTripodReport.sightline?.distance_to_landmark_miles} mi · <strong>Lens:</strong> ${escapeFieldCardHtml(state.customTripodReport.sightline?.recommended_focal_length_mm)}</p>
       </section>`
    : "";

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>LightFinder Field Card — ${escapeFieldCardHtml(lm.name)} (${escapeFieldCardHtml(state.date)})</title>
<style>
  :root { color-scheme: dark light; }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 24px; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0b101b; color: #e2e8f0; line-height: 1.45; }
  .sheet { max-width: 860px; margin: 0 auto; display: grid; gap: 16px; }
  header { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; border-bottom: 1px solid #263248; padding-bottom: 14px; }
  h1 { margin: 0; font-size: 1.45rem; color: #f8fafc; }
  .meta { font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }
  .badge { padding: 6px 12px; border-radius: 999px; background: #1e293b; border: 1px solid #f59e0b; color: #fde68a; font-weight: 700; font-size: 0.85rem; white-space: nowrap; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
  .card { background: #121a2b; border: 1px solid #233047; border-radius: 10px; padding: 14px; }
  h2 { margin: 0 0 8px; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; }
  .big { font-size: 1.25rem; font-weight: 800; color: #f8fafc; font-variant-numeric: tabular-nums; }
  .sub { font-size: 0.82rem; color: #cbd5e1; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #233047; vertical-align: top; }
  th { color: #94a3b8; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; }
  footer { font-size: 0.75rem; color: #64748b; display: flex; justify-content: space-between; border-top: 1px solid #233047; padding-top: 10px; }
  @media print {
    body { background: #ffffff; color: #0f172a; padding: 0; }
    .card { background: #ffffff; border-color: #cbd5e1; }
    h1, .big { color: #0f172a; }
    .badge { background: #fef3c7; color: #92400e; }
    th, td { border-color: #cbd5e1; }
  }
</style>
</head>
<body>
  <div class="sheet">
    <header>
      <div>
        <h1>${escapeFieldCardHtml(lm.name)} — Backcountry Field Card</h1>
        <div class="meta">Date: <strong>${escapeFieldCardHtml(state.date)}</strong> · Phase: <strong>${escapeFieldCardHtml(wr?.phase || "Sunset")}</strong> · GPS: ${Number(lm.summit_lat || 0).toFixed(5)}, ${Number(lm.summit_lon || 0).toFixed(5)} · Summit: ${Math.round(lm.summit_elevation_ft || 0).toLocaleString()} ft ASL</div>
      </div>
      <div class="badge">${escapeFieldCardHtml(activeArchMeta.name)} ${activeArchProb}% · ${focalMm}mm FF</div>
    </header>

    <div class="grid">
      <section class="card">
        <h2>Active Light Archetype</h2>
        <div class="big">${escapeFieldCardHtml(activeArchMeta.name)} <small style="font-weight:600;color:#94a3b8;">(${activeArchProb}%)</small></div>
        <div class="sub">${escapeFieldCardHtml(activeArchRef.shadow_edge || "")} · ${escapeFieldCardHtml(activeArchRef.color_cast || "")} · Lever: ${escapeFieldCardHtml(activeArchRef.tactical_lever || "")}</div>
      </section>
      <section class="card">
        <h2>Calibrated Corridor (380 km)</h2>
        <div class="big">P50 ${p50}% <small style="font-weight:600;color:#94a3b8;">(P10 ${p10}% – P90 ${p90}%)</small></div>
        <div class="sub">${escapeFieldCardHtml(wr?.verdict || "Evaluating")} · ${wr?.color_temperature_kelvin ?? 2400} K · Gate: ${escapeFieldCardHtml(wr?.corridor_raycast?.dominant_blocker_label || "Clear")}</div>
      </section>
      <section class="card">
        <h2>Probabilistic Fog-Sea Lid</h2>
        <div class="big">${fogP50.toLocaleString()} ft <small style="font-weight:600;color:#94a3b8;">(${fogP10.toLocaleString()}–${fogP90.toLocaleString()} ft)</small></div>
        <div class="sub">${escapeFieldCardHtml(fogVerdict)} · Cloud-Sea ${inv.cloud_sea_score ?? "--"}/100 · Under-Deck ${inv.under_deck_score ?? "--"}/100</div>
      </section>
      <section class="card">
        <h2>Active Lens &amp; Astro Setup</h2>
        <div class="big">${focalMm}mm Full-Frame</div>
        <div class="sub">FOV ${Math.round(hfovDeg)}° H × ${Math.round(vfovDeg)}° V · Dark Sky ${escapeFieldCardHtml(astro.dark_sky_window_local || "Check Night Tab")}${mirror ? ` · Mirror ${Math.round(mirror.mirror_index || 0)}/100` : ""}</div>
      </section>
    </div>

    ${customTripodSection}

    <section class="card">
      <h2>Top Viewpoints &amp; Trailhead Schedule</h2>
      <table>
        <thead>
          <tr><th>Viewpoint</th><th>Trailhead &amp; Hike</th><th>Bearing &amp; Optics</th><th>Timing</th></tr>
        </thead>
        <tbody>${vpRowsHtml}</tbody>
      </table>
    </section>

    <section class="card">
      <h2>Atmospheric Briefing</h2>
      <p style="margin:0;font-size:0.86rem;">${escapeFieldCardHtml(wr?.recommendation || "No forecast recommendation loaded.")}</p>
    </section>

    <footer>
      <span>Generated offline by LightFinder 3D (7-Archetype Corridor + Raycast Engine)</span>
      <span>Snapshot: ${new Date().toISOString().slice(0, 16).replace("T", " ")} UTC · Ready for Airplane Mode / Print</span>
    </footer>
  </div>
</body>
</html>`;
}

function exportOfflineFieldCard() {
  const html = buildOfflineFieldCardHtml();
  const slug = String(state.landmark || "shoot")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_|_$/g, "");
  const filename = `LightFinder_FieldCard_${slug}_${state.date || "today"}.html`;
  const blob = new Blob([html], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

document.getElementById("btn-export-field-card")?.addEventListener("click", exportOfflineFieldCard);
document.getElementById("btn-vf-export-field-card")?.addEventListener("click", exportOfflineFieldCard);

const btnDawnAstro = document.getElementById("btn-jump-dawn-astro");
const btnSunrise = document.getElementById("btn-jump-sunrise");
const btnSunset = document.getElementById("btn-jump-sunset");
const btnBlueHour = document.getElementById("btn-jump-bluehour");
const btnNight = document.getElementById("btn-jump-night");
const timePresetBtns = [btnDawnAstro, btnSunrise, btnSunset, btnBlueHour, btnNight].filter(Boolean);

function markActiveTimePreset(activeBtn) {
  timePresetBtns.forEach((b) => b.classList.toggle("is-active", b === activeBtn));
}

btnDawnAstro?.addEventListener("click", () => {
  markActiveTimePreset(btnDawnAstro);
  const mins = 2 * 60; // 02:00 pre-dawn Milky Way / Astro
  state.currentMinutes = mins;
  timeScrubber.value = String(mins);
  syncSliderValue(timeScrubber);
  const astroDetails = document.getElementById("astro-disclosure");
  if (astroDetails) astroDetails.open = true;
  updateSunRaysAndShader();
});

btnSunrise.addEventListener("click", () => {
  markActiveTimePreset(btnSunrise);
  const sunriseWin = state.shootReport?.golden_hour_windows?.find((w) =>
    w.phase.toLowerCase().includes("sunrise")
  );
  const mins = sunriseWin ? parseHHMMToMinutes(sunriseWin.peak_time_local) : 6 * 60 + 21;
  state.currentMinutes = mins;
  timeScrubber.value = String(mins);
  syncSliderValue(timeScrubber);
  fetchWeatherForCorridor("sunrise");
  updateSunRaysAndShader();
  recomputeAndRenderRecommendedTrails();
});

btnSunset.addEventListener("click", () => {
  markActiveTimePreset(btnSunset);
  const sunsetWin = state.shootReport?.golden_hour_windows?.find((w) =>
    w.phase.toLowerCase().includes("sunset")
  );
  const mins = sunsetWin ? parseHHMMToMinutes(sunsetWin.peak_time_local) : 17 * 60 + 18;
  state.currentMinutes = mins;
  timeScrubber.value = String(mins);
  syncSliderValue(timeScrubber);
  fetchWeatherForCorridor("sunset");
  updateSunRaysAndShader();
  recomputeAndRenderRecommendedTrails();
});

btnBlueHour?.addEventListener("click", () => {
  markActiveTimePreset(btnBlueHour);
  const duskCh = getDayLightChapters().find((c) => c.id === "dusk_blue");
  if (duskCh) {
    jumpToLightChapter("dusk_blue");
    return;
  }
  const sunsetWin = state.shootReport?.golden_hour_windows?.find((w) =>
    w.phase.toLowerCase().includes("sunset")
  );
  const sunsetMins = sunsetWin ? parseHHMMToMinutes(sunsetWin.peak_time_local) : 17 * 60 + 18;
  const mins = Math.min(1435, sunsetMins + 28);
  state.pinnedArchetypeId = null;
  state.currentMinutes = mins;
  timeScrubber.value = String(mins);
  syncSliderValue(timeScrubber);
  updateSunRaysAndShader();
});

btnNight?.addEventListener("click", () => {
  markActiveTimePreset(btnNight);
  const astro = state.shootReport?.astro_night_summary;
  const peakStr =
    astro?.galactic_core_peak_local ||
    astro?.lunar_alpenglow_window?.peak_time_local ||
    astro?.terrain_moonset_local ||
    "21:45";
  const mins = parseHHMMToMinutes(peakStr);
  state.currentMinutes = Math.max(0, Math.min(1440, mins));
  timeScrubber.value = String(Math.round(state.currentMinutes));
  syncSliderValue(timeScrubber);
  const astroDetails = document.getElementById("astro-disclosure");
  if (astroDetails) astroDetails.open = true;
  updateSunRaysAndShader();
});

document.getElementById("tab-corridor-sunset")?.addEventListener("click", () => {
  btnSunset.click();
});

document.getElementById("tab-corridor-sunrise")?.addEventListener("click", () => {
  btnSunrise.click();
});

function selectWeatherPredictionEngine(engineId) {
  if (!engineId) return;
  state.weatherEngine = engineId;
  document.querySelectorAll("#ai-engine-selector-bar [data-weather-engine]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.weatherEngine === engineId);
  });
  const isSunriseActive = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  fetchWeatherForCorridor(isSunriseActive ? "sunrise" : "sunset");
}

document.getElementById("ai-engine-selector-bar")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-weather-engine]");
  if (btn) {
    selectWeatherPredictionEngine(btn.dataset.weatherEngine);
  }
});

document.getElementById("ai-models-comparison-grid")?.addEventListener("click", (e) => {
  const card = e.target.closest("[data-select-engine]");
  if (card) {
    selectWeatherPredictionEngine(card.dataset.selectEngine);
  }
});

function selectHistoricalReplayMode(mode) {
  if (!mode || !isPastShootDate(state.date)) return;
  state.replayMode = mode;
  document.querySelectorAll("#historical-replay-btns [data-replay-mode]").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.replayMode === mode);
  });
  hideCloudHoverTooltip(true);
  const isSunriseActive = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  fetchWeatherForCorridor(isSunriseActive ? "sunrise" : "sunset");
}

document.getElementById("historical-replay-btns")?.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-replay-mode]");
  if (btn) {
    selectHistoricalReplayMode(btn.dataset.replayMode);
  }
});

function applyQuickScenario(landmark, date) {
  document.getElementById("scenarios-popover")?.hidePopover?.();
  hideCloudHoverTooltip(true);
  state.landmark = landmark;
  state.date = date;
  const lmSel = document.getElementById("landmark-select");
  const dtInp = document.getElementById("shoot-date");
  if (lmSel) lmSel.value = landmark;
  if (dtInp) dtInp.value = date;
  volumetricEngine.setPreset("live");
  loadLandmarkScenario();
}

document.getElementById("btn-yesterday-pedro")?.addEventListener("click", () => {
  applyQuickScenario("Pedro Point Headlands", yesterdayIso);
});

document.getElementById("btn-vp-yesterday-pedro")?.addEventListener("click", () => {
  applyQuickScenario("Pedro Point Headlands", yesterdayIso);
});

document.getElementById("btn-live-today-sf")?.addEventListener("click", () => {
  applyQuickScenario("Montara Mountain", todayIso);
});

document.getElementById("btn-vp-today-sf")?.addEventListener("click", () => {
  applyQuickScenario("Montara Mountain", todayIso);
});

document.getElementById("btn-hist-fog-sea")?.addEventListener("click", () => {
  applyQuickScenario("Montara Mountain", "2025-06-05");
});

document.getElementById("btn-vp-fog-sea")?.addEventListener("click", () => {
  applyQuickScenario("Montara Mountain", "2025-06-05");
});

document.getElementById("btn-hist-clear-slot")?.addEventListener("click", () => {
  applyQuickScenario("Pedro Point Headlands", "2025-05-16");
});

document.getElementById("btn-vp-clear-slot")?.addEventListener("click", () => {
  applyQuickScenario("Pedro Point Headlands", "2025-05-16");
});

document.getElementById("btn-vp-halfdome-alpenglow")?.addEventListener("click", () => {
  applyQuickScenario("Half Dome", "2025-05-25");
});

document.getElementById("btn-vp-clouds-rest-wave")?.addEventListener("click", () => {
  applyQuickScenario("Clouds Rest", "2025-06-07");
});

const playBtn = document.getElementById("btn-play-sun");
playBtn?.addEventListener("click", () => {
  state.isPlayingSun = !state.isPlayingSun;
  playBtn.textContent = state.isPlayingSun ? "⏸" : "▶";
  playBtn.classList.toggle("is-active", state.isPlayingSun);
});

function applyTheme(theme, persist = true) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  const metaScheme = document.querySelector('meta[name="color-scheme"]');
  if (metaScheme) metaScheme.setAttribute("content", next);
  if (persist) {
    try {
      localStorage.setItem("lightfinder-theme", next);
    } catch (_) {}
  }
  const iconEl = document.getElementById("theme-toggle-icon");
  const labelEl = document.getElementById("theme-toggle-label");
  const btn = document.getElementById("theme-toggle");
  if (iconEl) iconEl.textContent = next === "dark" ? "☀️" : "🌙";
  if (labelEl) labelEl.textContent = next === "dark" ? "Light" : "Dark";
  btn?.setAttribute("aria-pressed", String(next === "light"));

  document.querySelectorAll("[data-set-theme]").forEach((b) => {
    const active = b.dataset.setTheme === next;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-pressed", String(active));
  });
}

applyTheme(document.documentElement.getAttribute("data-theme") || "dark", false);

document.getElementById("theme-toggle")?.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
});

document.querySelectorAll("[data-set-theme]").forEach((btn) => {
  btn.addEventListener("click", () => {
    applyTheme(btn.dataset.setTheme);
  });
});

window.addEventListener("storage", (e) => {
  if (e.key === "lightfinder-theme" && (e.newValue === "light" || e.newValue === "dark")) {
    applyTheme(e.newValue, false);
  }
});

// Escape key closes Atmospheric Lab Drawer first, or exits Viewfinder back to 3D Orbit
window.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  const labDrawer = document.getElementById("lab-drawer");
  if (labDrawer && !labDrawer.hidden) {
    labDrawer.hidden = true;
    viewportStageEl?.classList.remove("is-lab-open");
    document.getElementById("btn-open-lab")?.setAttribute("aria-expanded", "false");
    document.getElementById("btn-open-lab")?.classList.remove("is-active");
    updateSunRaysAndShader();
    return;
  }
  if (state.cameraMode !== "orbit") {
    const anyPopoverOpen = document.querySelector("[popover]:popover-open");
    if (!anyPopoverOpen) {
      setCameraMode("orbit");
    }
  }
});

// Annual Keyhole Light-Notch Alignment Finder Popover
document.getElementById("btn-open-calendar").addEventListener("click", async () => {
  const listEl = document.getElementById("calendar-alignments-list");
  const vpNameEl = document.getElementById("calendar-vp-name");
  const activeIdx = state.selectedVpIndex >= 0 ? state.selectedVpIndex : 0;
  const vp = state.shootReport?.top_viewpoints?.[activeIdx];
  const lm = state.shootReport?.target_landmark;
  const lat = vp ? vp.viewpoint_lat : lm?.summit_lat || 37.74554;
  const lon = vp ? vp.viewpoint_lon : lm?.summit_lon || -119.53315;
  const label = vp ? `VP${vp.viewpoint_rank} (${vp.viewpoint_label})` : lm?.name || "Half Dome";
  vpNameEl.textContent = label;
  listEl.innerHTML = `<div class="calendar-empty">Scanning 365-day solar ephemeris against 1m LiDAR + SRTM horizon profile from ${label}…</div>`;

  try {
    const year = parseInt(state.date.split("-")[0], 10) || 2026;
    const res = await fetch(`/api/annual-calendar?lat=${lat}&lon=${lon}&year=${year}`);
    if (!res.ok) throw new Error(`Status ${res.status}`);
    const data = await res.json();
    const notches = data.notches || [];

    const rows = [];
    for (const n of notches.slice(0, 6)) {
      for (const al of (n.alignments || []).slice(0, 2)) {
        rows.push({ notch: n, alignment: al });
      }
    }

    if (rows.length === 0) {
      listEl.innerHTML = `<div class="calendar-empty">No narrow V-notches within the solar azimuth band at this vantage point; open alpine horizon all year.</div>`;
      return;
    }

    listEl.innerHTML = "";
    rows.slice(0, 8).forEach(({ notch, alignment }) => {
      const row = document.createElement("div");
      row.className = "calendar-notch-row";
      row.innerHTML = `
        <div class="calendar-notch-meta">
          <div class="calendar-notch-title">
            ${alignment.date} @ ${alignment.peak_local_solar_time} (${alignment.phase}) — Keyhole Az ${notch.azimuth_deg.toFixed(1)}°
          </div>
          <div class="calendar-notch-sub">
            Notch Prominence: ${(notch.prominence_deg ?? 0).toFixed(2)}° • Width (FWHM): ${(notch.angular_width_fwhm_deg ?? notch.fwhm_deg ?? 0).toFixed(2)}° • Ridge Dist: ${((notch.notch_distance_m ?? notch.distance_m ?? 0) / 1000).toFixed(2)} km • Score ${(notch.notch_quality_score ?? notch.quality_score ?? 0).toFixed(1)}
          </div>
        </div>
        <button type="button" class="calendar-load-btn">Load Date &amp; Sun</button>
      `;
      row.querySelector("button").addEventListener("click", async () => {
        state.date = alignment.date;
        document.getElementById("shoot-date").value = alignment.date;
        document.getElementById("annual-calendar-popover")?.hidePopover?.();
        await loadLandmarkScenario();
        const mins = parseHHMMToMinutes(alignment.peak_local_solar_time);
        state.currentMinutes = mins;
        timeScrubber.value = String(mins);
        syncSliderValue(timeScrubber);
        updateSunRaysAndShader();
      });
      listEl.appendChild(row);
    });
  } catch (err) {
    listEl.innerHTML = `<div class="calendar-empty">Error loading annual alignments: ${err.message}</div>`;
  }
});

// ============================================================================
// Unified 4-Layer Physical Atmosphere Controls & Fine-Tuning Drawer (WebGL2)
// ============================================================================
const fluidDisclosure = document.getElementById("fluid-physics-disclosure");
const btnToggleFluidEvolve = document.getElementById("btn-toggle-fluid-evolve");
const btnResetFluidTuning = document.getElementById("btn-reset-fluid-tuning");
const sliderFluidSpeed = document.getElementById("slider-fluid-speed");
const sliderMicroDetail = document.getElementById("slider-micro-detail");
const sliderCloudDensity = document.getElementById("slider-cloud-density");
const sliderCirrusDensity = document.getElementById("slider-cirrus-density");
const fluidPerfBadge = document.getElementById("fluid-perf-badge");
const fluidSummarySub = document.getElementById("fluid-summary-sub");
const viewportGpuPill = document.getElementById("viewport-gpu-pill");

[sliderFluidSpeed, sliderMicroDetail, sliderCloudDensity, sliderCirrusDensity].forEach((inp) => {
  if (inp) syncSliderValue(inp);
});

viewportGpuPill?.addEventListener("click", () => {
  setFluidLabEnabled(!state.showAtmosphere);
  if (state.showAtmosphere && fluidDisclosure) {
    fluidDisclosure.open = true;
  }
});

document.querySelectorAll("[data-fluid-quality]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.dataset.fluidQuality;
    volumetricEngine.setQualityMode(q);
    document.querySelectorAll("[data-fluid-quality]").forEach((b) => {
      b.classList.toggle("is-active", b === btn);
    });
  });
});

btnToggleFluidEvolve?.addEventListener("click", () => {
  volumetricEngine.evolveFluid = !volumetricEngine.evolveFluid;
  btnToggleFluidEvolve.classList.toggle("is-active", volumetricEngine.evolveFluid);
  btnToggleFluidEvolve.textContent = volumetricEngine.evolveFluid
    ? "⏸ Pause"
    : "▶ Resume";
});

btnResetFluidTuning?.addEventListener("click", () => {
  if (sliderFluidSpeed) {
    sliderFluidSpeed.value = "1.0";
    syncSliderValue(sliderFluidSpeed);
    const out = document.getElementById("out-fluid-speed");
    if (out) out.textContent = "1.0×";
  }
  if (sliderMicroDetail) {
    sliderMicroDetail.value = "100";
    syncSliderValue(sliderMicroDetail);
    const out = document.getElementById("out-micro-detail");
    if (out) out.textContent = "100%";
  }
  if (sliderCloudDensity) {
    sliderCloudDensity.value = "100";
    syncSliderValue(sliderCloudDensity);
    const out = document.getElementById("out-cloud-density");
    if (out) out.textContent = "100%";
  }
  if (sliderCirrusDensity) {
    sliderCirrusDensity.value = "105";
    syncSliderValue(sliderCirrusDensity);
    const out = document.getElementById("out-cirrus-density");
    if (out) out.textContent = "105%";
  }
  volumetricEngine.evolutionSpeed = 1.0;
  volumetricEngine.setUserTuning({
    cloudDensityGain: 1.0,
    cirrusDensityGain: 1.05,
    microDetailGain: 1.0,
    godRayGain: 1.0,
  });
  wakeRenderLoop(true);
});

sliderFluidSpeed?.addEventListener("input", () => {
  syncSliderValue(sliderFluidSpeed);
  const v = parseFloat(sliderFluidSpeed.value);
  volumetricEngine.evolutionSpeed = v;
  const out = document.getElementById("out-fluid-speed");
  if (out) out.textContent = `${v.toFixed(1)}×`;
});

sliderMicroDetail?.addEventListener("input", () => {
  syncSliderValue(sliderMicroDetail);
  const pct = parseFloat(sliderMicroDetail.value);
  volumetricEngine.setUserTuning({ microDetailGain: pct / 100.0 });
  const out = document.getElementById("out-micro-detail");
  if (out) out.textContent = `${Math.round(pct)}%`;
});

sliderCloudDensity?.addEventListener("input", () => {
  syncSliderValue(sliderCloudDensity);
  const pct = parseFloat(sliderCloudDensity.value);
  volumetricEngine.setUserTuning({ cloudDensityGain: pct / 100.0 });
  const out = document.getElementById("out-cloud-density");
  if (out) out.textContent = `${Math.round(pct)}%`;
});

sliderCirrusDensity?.addEventListener("input", () => {
  syncSliderValue(sliderCirrusDensity);
  const pct = parseFloat(sliderCirrusDensity.value);
  volumetricEngine.setUserTuning({ cirrusDensityGain: pct / 100.0 });
  const out = document.getElementById("out-cirrus-density");
  if (out) out.textContent = `${Math.round(pct)}%`;
});

let rollingFps = 60;

volumetricEngine.onTelemetryCallback = (tel) => {
  const lclEl = document.getElementById("val-fluid-lcl");
  const cirBaseEl = document.getElementById("val-fluid-cirrus-base");
  const updraftEl = document.getElementById("val-fluid-updraft");
  const frShearEl = document.getElementById("val-fluid-froude-shear");
  const lowMidEl = document.getElementById("val-fluid-low-mid");
  const cirCovEl = document.getElementById("val-fluid-cirrus-cov");

  const lclFt = Math.round((tel.lclAltitudeM || 0) * 3.28084);
  const frzFt = Math.round((tel.freezingLevelM || 0) * 3.28084);
  const cirKm = ((tel.glaciationCirrusBaseM || 8400) / 1000).toFixed(1);
  const topKm = ((tel.zTopM || 12200) / 1000).toFixed(1);

  if (lclEl) lclEl.textContent = `${lclFt.toLocaleString()} / ${frzFt.toLocaleString()} ft`;
  if (cirBaseEl) cirBaseEl.textContent = `${cirKm}–${topKm} km`;
  if (updraftEl) {
    updraftEl.textContent = `+${(tel.maxUpdraftMs || 0).toFixed(1)}m/s · ${(tel.maxLiquidGKg || 0).toFixed(2)}g/kg`;
  }
  if (frShearEl) {
    frShearEl.textContent = `Fr ${(tel.froudeNumber || 0).toFixed(2)} · ${(tel.jetShearMsKm || 0).toFixed(1)}/km`;
  }
  const lowPct = Math.round(tel.lowCloudCoverage || 0);
  const midPct = Math.round(tel.midCloudCoverage || 0);
  const highPct = Math.round(tel.highCirrusCoverage || 0);
  if (lowMidEl) {
    lowMidEl.textContent = `${lowPct}% / ${midPct}%`;
  }
  if (cirCovEl) {
    cirCovEl.textContent = `${highPct}% · ${(tel.maxIceGKg || 0).toFixed(2)} g/kg`;
  }

  const stepStr = (tel.stepMs || 0.28).toFixed(2);
  const solverTag = tel.gpuFluidActive ? "GPU 128×128×48 Fluid" : "WASM Fluid (Worker)";
  if (!isRenderLoopSleeping && state.showAtmosphere) {
    if (fluidPerfBadge) {
      fluidPerfBadge.textContent = `${Math.round(rollingFps)} FPS`;
      fluidPerfBadge.title = `${solverTag} Step: ${stepStr} ms`;
    }
    if (viewportGpuPill) {
      viewportGpuPill.textContent = `Fluid Lab: ${Math.round(rollingFps)} FPS`;
    }
  }
  if (fluidSummarySub) {
    const overallConf = state.activeAtmosphericLayers?.overall_confidence_pct;
    const confTag = typeof overallConf === "number" ? `${Math.round(overallConf)}% Conf` : "Hover clouds";
    fluidSummarySub.textContent = state.showAtmosphere
      ? `0–${topKm} km Column • Low ${lowPct}% / High ${highPct}% • ${confTag}`
      : `Fast Terrain Mode Active • Low ${lowPct}% / High ${highPct}% • ${confTag}`;
  }
};

window.addEventListener("resize", () => {
  const w = container.clientWidth;
  const h = Math.max(container.clientHeight, 1);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  volumetricEngine.resize();
  wakeRenderLoop(true);
});

// ============================================================================
// Adaptive 3-Tier GPU Render Loop:
//   Tier 1 (Active):       60 FPS while orbiting, scrubbing, or animating sun
//   Tier 2 (Gentle Drift): 20 FPS low-power cloud evolution when hands-off (<8s)
//   Tier 3 (Idle Sleep):    0 FPS (0W GPU) after 8s idle or when hidden; <16ms wake!
// ============================================================================
let lastRenderedFrameMs = performance.now();
let lastUserActivityMs = performance.now();
let camSettledAtMs = performance.now();
let fpsAccumFrames = 0;
let fpsAccumMs = 0;
let activeAnimRafId = 0;
let stageIntersecting = true;
let isRenderLoopSleeping = false;
const _lastCamPos = camera.position.clone();
const _lastCamQuat = camera.quaternion.clone();

const ACTIVE_BOOST_WINDOW_MS = 950;
const CAM_SETTLE_TAIL_MS = 340;
const GENTLE_DRIFT_WINDOW_MS = 8000;
const GENTLE_DRIFT_MIN_INTERVAL_MS = 47.5; // ~20 FPS

function shouldRunRenderLoop() {
  return !document.hidden && stageIntersecting;
}

function ensureRenderLoopRunning() {
  if (activeAnimRafId === 0 && shouldRunRenderLoop()) {
    isRenderLoopSleeping = false;
    lastRenderedFrameMs = performance.now() - 16.7;
    activeAnimRafId = requestAnimationFrame(animate);
  }
}

function wakeRenderLoop(markFullActive = true) {
  const now = performance.now();
  if (markFullActive) {
    lastUserActivityMs = now;
    camSettledAtMs = now;
  } else {
    // Programmatic/hover wake: ensure at least a crisp convergence burst without pinning 60 FPS indefinitely
    camSettledAtMs = Math.max(camSettledAtMs, now);
    if (now - lastUserActivityMs >= GENTLE_DRIFT_WINDOW_MS) {
      lastUserActivityMs = now - (ACTIVE_BOOST_WINDOW_MS + 50);
    }
  }
  ensureRenderLoopRunning();
}

// Instant (<16ms) wakeup on any pointer, wheel, touch, keyboard, or UI control interaction
controls.addEventListener("start", () => wakeRenderLoop(true));
controls.addEventListener("change", () => {
  camSettledAtMs = performance.now();
  ensureRenderLoopRunning();
});

["pointerdown", "wheel", "touchstart", "keydown", "input", "change", "click"].forEach((evt) => {
  window.addEventListener(evt, () => wakeRenderLoop(true), { passive: true });
});

container?.addEventListener(
  "pointermove",
  (e) => {
    if (e.buttons !== 0) {
      wakeRenderLoop(true);
    } else if (isRenderLoopSleeping) {
      wakeRenderLoop(false);
    }
  },
  { passive: true }
);

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    if (activeAnimRafId !== 0) {
      cancelAnimationFrame(activeAnimRafId);
      activeAnimRafId = 0;
    }
  } else {
    wakeRenderLoop(true);
  }
});

if (typeof IntersectionObserver !== "undefined" && container) {
  const stageObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        stageIntersecting = entry.isIntersecting;
      }
      if (!stageIntersecting && activeAnimRafId !== 0) {
        cancelAnimationFrame(activeAnimRafId);
        activeAnimRafId = 0;
      } else if (stageIntersecting) {
        wakeRenderLoop(false);
      }
    },
    { threshold: 0.01 }
  );
  stageObserver.observe(container);
}

function animate(nowMs = performance.now()) {
  if (!shouldRunRenderLoop()) {
    activeAnimRafId = 0;
    return;
  }

  const idleElapsedMs = nowMs - lastUserActivityMs;
  const camSettleElapsedMs = nowMs - camSettledAtMs;
  const isHighRateActive =
    state.isPlayingSun ||
    isScrubbingTime ||
    volumetricEngine.hasPendingCloudProbe() ||
    idleElapsedMs < ACTIVE_BOOST_WINDOW_MS ||
    camSettleElapsedMs < CAM_SETTLE_TAIL_MS;

  const canGentleDrift =
    volumetricEngine.evolveFluid &&
    state.showAtmosphere &&
    idleElapsedMs < GENTLE_DRIFT_WINDOW_MS;

  // Tier 3: Deep 0-FPS Idle Sleep after 8s hands-off (0 GPU watts, instant <16ms wake on input!)
  if (!isHighRateActive && !canGentleDrift) {
    activeAnimRafId = 0;
    isRenderLoopSleeping = true;
    rollingFps = 0;
    fpsAccumFrames = 0;
    fpsAccumMs = 0;
    if (fluidPerfBadge) {
      fluidPerfBadge.textContent = state.showAtmosphere ? "Idle (0W)" : "Fast Mode";
    }
    if (viewportGpuPill) {
      viewportGpuPill.textContent = state.showAtmosphere ? "Fluid Lab: Idle" : "Fluid Lab: Off";
    }
    return;
  }

  activeAnimRafId = requestAnimationFrame(animate);

  // Tier 2: Gentle 20 FPS Cloud Drift when camera is stationary & hands-off (saves ~65% GPU power)
  const sinceLastRenderMs = nowMs - lastRenderedFrameMs;
  if (!isHighRateActive && sinceLastRenderMs < GENTLE_DRIFT_MIN_INTERVAL_MS) {
    return;
  }

  isRenderLoopSleeping = false;
  const dtMs = Math.min(100, Math.max(0.5, sinceLastRenderMs));
  lastRenderedFrameMs = nowMs;
  const dtRealS = dtMs * 0.001;

  fpsAccumFrames += 1;
  fpsAccumMs += dtMs;
  if (fpsAccumMs >= 450) {
    rollingFps = (fpsAccumFrames * 1000) / fpsAccumMs;
    fpsAccumFrames = 0;
    fpsAccumMs = 0;
    const stepStr = (volumetricEngine.telemetry.stepMs || 0.28).toFixed(2);
    const solverTag = volumetricEngine.telemetry.gpuFluidActive
      ? "GPU 128×128×48 Fluid"
      : "WASM Fluid (Worker)";
    const tierSuffix = isHighRateActive ? "" : " (Eco)";
    if (fluidPerfBadge) {
      fluidPerfBadge.textContent = state.showAtmosphere
        ? `${Math.round(rollingFps)} FPS${tierSuffix}`
        : `Fast ${Math.round(rollingFps)} FPS`;
      fluidPerfBadge.title = state.showAtmosphere
        ? `${solverTag} Step: ${stepStr} ms`
        : "Lightweight Raycasted 3D Terrain & Fog-Sea Mode";
    }
    if (viewportGpuPill) {
      viewportGpuPill.textContent = state.showAtmosphere
        ? `Fluid Lab: ${Math.round(rollingFps)} FPS`
        : "Fluid Lab: Off";
    }
  }

  const nowSec = nowMs * 0.001;
  if (terrainShaderMaterial?.uniforms?.uCloudTime) {
    terrainShaderMaterial.uniforms.uCloudTime.value = nowSec;
  }
  if (skyDomeMat?.uniforms?.uCloudTime) {
    skyDomeMat.uniforms.uCloudTime.value = nowSec;
  }
  if (fogSeaSliceMat?.uniforms?.uCloudTime) {
    fogSeaSliceMat.uniforms.uCloudTime.value = nowSec;
  }
  for (let i = 0; i < activeGodRayMaterials.length; i++) {
    activeGodRayMaterials[i].uniforms.uCloudTime.value = nowSec;
  }
  for (let i = 0; i < activeHybridGodRayMaterials.length; i++) {
    activeHybridGodRayMaterials[i].uniforms.uCloudTime.value = nowSec;
  }

  if (state.isPlayingSun) {
    state.currentMinutes += 0.8;
    if (state.currentMinutes >= 1440) {
      state.currentMinutes = 0;
    }
    timeScrubber.value = String(Math.round(state.currentMinutes));
    syncSliderValue(timeScrubber);
    updateSunRaysAndShader();
  }

  controls.update();
  if (
    camera.position.distanceToSquared(_lastCamPos) > 1e-4 ||
    1.0 - Math.abs(camera.quaternion.dot(_lastCamQuat)) > 1e-6
  ) {
    _lastCamPos.copy(camera.position);
    _lastCamQuat.copy(camera.quaternion);
    camSettledAtMs = nowMs;
    const compassRose = document.getElementById("viewport-compass-rose");
    if (compassRose) {
      const lookX = controls.target.x - camera.position.x;
      const lookZ = controls.target.z - camera.position.z;
      if (Math.hypot(lookX, lookZ) > 0.01) {
        const headingDeg = (Math.atan2(lookX, -lookZ) * 180) / Math.PI;
        compassRose.style.transform = `rotate(${(-headingDeg).toFixed(1)}deg)`;
      }
    }
  }

  update3DLabelSprites(dtRealS);
  volumetricEngine.renderPipeline(worldScene, overlayScene, dtRealS, state.showAtmosphere);
}

// ============================================================================
// Proposal A UI Orchestrator: Floating Sheet, Regional Hunt, GPX Upload & Lab Drawer
// ============================================================================
(function initProposalAInterface() {
  // 1. Collapsible Floating Left Sheet
  const sheetEl = document.getElementById("planner-sheet");
  const toggleSheetBtn = document.getElementById("btn-toggle-sheet");
  toggleSheetBtn?.addEventListener("click", () => {
    const collapsed = sheetEl.classList.toggle("is-collapsed");
    viewportStageEl?.classList.toggle("is-sheet-collapsed", collapsed);
    toggleSheetBtn.setAttribute("aria-expanded", String(!collapsed));
  });

  // Live North Compass reset button
  document.getElementById("viewport-compass-btn")?.addEventListener("click", () => {
    if (state.cameraMode === "viewfinder") return;
    const offset = camera.position.clone().sub(controls.target);
    const horizDist = Math.max(200, Math.hypot(offset.x, offset.z));
    camera.position.set(controls.target.x, controls.target.y + offset.y, controls.target.z + horizDist);
    controls.update();
    wakeRenderLoop(true);
  });

  // 2. Floating Sheet 4-Tab Switcher (Brief | Viewpoints | Hunt | Trail & Pin)
  const SHEET_TAB_IDS = ["brief", "viewpoints", "hunt", "trail"];
  let huntLoadedOnce = false;
  if (viewportStageEl) viewportStageEl.dataset.sheetTab = "brief";

  const sheetTabButtons = Array.from(document.querySelectorAll("[data-sheet-tab]"));
  function activateSheetTab(target, focusTab = false) {
    if (!SHEET_TAB_IDS.includes(target)) return;
    sheetTabButtons.forEach((b) => {
      const active = b.dataset.sheetTab === target;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-selected", String(active));
      b.tabIndex = active ? 0 : -1;
      if (active && focusTab) b.focus();
    });
    SHEET_TAB_IDS.forEach((id) => {
      const panel = document.getElementById(`panel-${id}`);
      if (panel) {
        panel.hidden = id !== target;
        panel.classList.toggle("is-active", id === target);
      }
    });
    if (viewportStageEl) viewportStageEl.dataset.sheetTab = target;
    const scrollEl = document.getElementById("sheet-panels-scroll");
    if (scrollEl) scrollEl.scrollTop = 0;
    if (target === "hunt" && !huntLoadedOnce) {
      huntLoadedOnce = true;
      runRegionalLightHuntUI();
    }
  }

  sheetTabButtons.forEach((btn, idx) => {
    btn.tabIndex = btn.getAttribute("aria-selected") === "true" ? 0 : -1;
    btn.addEventListener("click", () => activateSheetTab(btn.dataset.sheetTab));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        activateSheetTab(sheetTabButtons[(idx + 1) % sheetTabButtons.length].dataset.sheetTab, true);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        activateSheetTab(sheetTabButtons[(idx - 1 + sheetTabButtons.length) % sheetTabButtons.length].dataset.sheetTab, true);
      } else if (e.key === "Home") {
        e.preventDefault();
        activateSheetTab(sheetTabButtons[0].dataset.sheetTab, true);
      } else if (e.key === "End") {
        e.preventDefault();
        activateSheetTab(sheetTabButtons[sheetTabButtons.length - 1].dataset.sheetTab, true);
      }
    });
  });

  // 3. Slide-Over Atmospheric Lab Drawer (Closed by Default)
  const labDrawer = document.getElementById("lab-drawer");
  const btnOpenLab = document.getElementById("btn-open-lab");
  const btnCloseLab = document.getElementById("btn-close-lab");

  function setLabDrawerOpen(open) {
    if (!labDrawer) return;
    labDrawer.hidden = !open;
    viewportStageEl?.classList.toggle("is-lab-open", Boolean(open));
    btnOpenLab?.setAttribute("aria-expanded", String(open));
    btnOpenLab?.classList.toggle("is-active", open);
    updateSunRaysAndShader();
  }

  btnOpenLab?.addEventListener("click", () => setLabDrawerOpen(labDrawer?.hidden));
  btnCloseLab?.addEventListener("click", () => setLabDrawerOpen(false));

  document.querySelectorAll("[data-lab-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.labTab;
      document.querySelectorAll("[data-lab-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      ["physics", "fluid", "verify"].forEach((id) => {
        const panel = document.getElementById(`lab-panel-${id}`);
        if (panel) {
          panel.hidden = id !== target;
          panel.classList.toggle("is-active", id === target);
        }
      });
    });
  });

  // 4. Bottom Dock Fog-Sea Band Quick Cycle (P50 -> P90 -> P10 -> Off)
  const fogCycleOrder = ["p50", "p90", "p10", "off"];
  document.getElementById("btn-cycle-fog-band")?.addEventListener("click", () => {
    const curIdx = fogCycleOrder.indexOf(state.fogSliceBand || "p50");
    const nextBand = fogCycleOrder[(curIdx + 1) % fogCycleOrder.length];
    setFogSliceBand(nextBand);
  });

  // 5. Regional "Where Tonight?" Light Hunter (/api/regional-hunt)
  async function runRegionalLightHuntUI() {
    const resultsEl = document.getElementById("regional-hunt-results");
    const regionSel = document.getElementById("hunt-region-select");
    if (!resultsEl || !regionSel) return;
    const region = regionSel.value || "bay_area";
    const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
    const phase = isSunrise ? "sunrise" : "sunset";
    resultsEl.innerHTML = `<p class="empty-hint">Scanning ${region.replace("_", " ")} peaks &amp; corridors for ${phase}…</p>`;
    try {
      const qs = new URLSearchParams({ region, date: state.date, phase, max_spots: "6" });
      const res = await fetch(`/api/regional-hunt?${qs.toString()}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const rows = data.all_ranked || [];
      if (!rows.length) {
        resultsEl.innerHTML = `<p class="empty-hint">No spots ranked in this region.</p>`;
        return;
      }
      resultsEl.innerHTML = "";
      rows.forEach((spot) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "hunt-card";
        const vLower = String(spot.verdict || "gamble").toLowerCase();
        const p50 = Math.round(spot.metrics?.calibrated_p50_pct ?? 0);
        card.innerHTML = `
          <div class="hunt-card-head">
            <strong>${escapeFieldCardHtml(spot.name)}</strong>
            <span class="hunt-pill is-${vLower}">${escapeFieldCardHtml(spot.verdict)} · ${p50}%</span>
          </div>
          <div class="hunt-card-reason">${escapeFieldCardHtml(String(spot.causal_attribution || spot.primary_phenomenon || "").replace(/`([^`]+)`/g, "$1"))}</div>
        `;
        card.addEventListener("click", () => {
          // If landmark is in selector, jump directly; otherwise load custom coordinate target
          const lmSelect = document.getElementById("landmark-select");
          const matchingOpt = lmSelect
            ? Array.from(lmSelect.options).find((o) =>
                spot.name.toLowerCase().includes(o.value.toLowerCase()) ||
                o.value.toLowerCase().includes(spot.name.toLowerCase().split(",")[0])
              )
            : null;
          if (matchingOpt) {
            lmSelect.value = matchingOpt.value;
            state.landmark = matchingOpt.value;
            loadLandmarkScenario();
          } else {
            state.landmark = spot.name;
            loadLandmarkScenario({ lat: spot.lat, lon: spot.lon, name: spot.name });
          }
        });
        resultsEl.appendChild(card);
      });
    } catch (err) {
      resultsEl.innerHTML = `<p class="empty-hint">Regional hunt unavailable: ${escapeFieldCardHtml(err.message)}</p>`;
    }
  }

  document.getElementById("btn-run-regional-hunt")?.addEventListener("click", runRegionalLightHuntUI);
  document.getElementById("hunt-region-select")?.addEventListener("change", runRegionalLightHuntUI);

  // 6. Custom GPX / GeoJSON Trail Upload (/api/trail-upload)
  const gpxInput = document.getElementById("gpx-file-input");
  const gpxOut = document.getElementById("gpx-upload-results");
  gpxInput?.addEventListener("change", async () => {
    const file = gpxInput.files?.[0];
    if (!file || !gpxOut) return;
    gpxOut.hidden = false;
    gpxOut.innerHTML = `<span class="muted-note">Analyzing ${escapeFieldCardHtml(file.name)}…</span>`;
    try {
      const text = await file.text();
      const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
      const phase = isSunrise ? "sunrise" : "sunset";
      const qs = new URLSearchParams({ date: state.date, phase, include_weather: "true" });
      const res = await fetch(`/api/trail-upload?${qs.toString()}`, {
        method: "POST",
        headers: { "Content-Type": file.name.endsWith(".gpx") ? "application/gpx+xml" : "application/geo+json" },
        body: text,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const doc = await res.json();
      const nudgesHtml = (doc.nudges || [])
        .slice(0, 3)
        .map((n) => `<div><strong>${escapeFieldCardHtml(n.category || "Nudge")}:</strong> ${escapeFieldCardHtml(n.message || "")}</div>`)
        .join("");
      gpxOut.innerHTML = `
        <strong>${escapeFieldCardHtml(doc.trail_name || file.name)}</strong>
        <div class="muted-note">${doc.total_distance_miles} mi · +${Math.round(doc.elevation_gain_ft || 0).toLocaleString()} ft · Est ${doc.tobler_ascent_minutes} min</div>
        ${nudgesHtml || '<div class="muted-note">Route analyzed — ready for field card export.</div>'}
      `;
    } catch (err) {
      gpxOut.innerHTML = `<span class="muted-note">Upload error: ${escapeFieldCardHtml(err.message)}</span>`;
    }
  });
  // 7. Nationwide US Spot & GPS Search Combobox (/api/search-spots)
  const searchInput = document.getElementById("spot-search-input");
  const searchDropdown = document.getElementById("spot-search-results");
  let searchDebounce = 0;
  let searchResults = [];
  let searchLastQuery = "";
  let searchActiveIdx = -1;

  function hideSearchDropdown() {
    if (searchDropdown) searchDropdown.hidden = true;
    searchActiveIdx = -1;
  }

  function selectSearchSpot(spot) {
    if (!spot) return;
    clearTimeout(searchDebounce);
    hideSearchDropdown();
    if (searchInput) {
      searchInput.value = spot.name;
      searchInput.blur();
    }
    const lmSelect = document.getElementById("landmark-select");
    if (spot.preset_landmark && lmSelect) {
      lmSelect.value = spot.preset_landmark;
      state.landmark = spot.preset_landmark;
      loadLandmarkScenario(null);
    } else {
      state.landmark = spot.name;
      loadLandmarkScenario({ lat: spot.lat, lon: spot.lon, name: spot.name });
    }
  }

  function renderSearchDropdown(items, queryStr = "") {
    searchResults = items || [];
    searchLastQuery = queryStr;
    searchActiveIdx = -1;
    if (!searchDropdown) return;
    if (!searchResults.length) {
      searchDropdown.innerHTML = `<div class="muted-note" style="padding:8px 10px;">No matching US peak or GPS found.</div>`;
      searchDropdown.hidden = false;
      return;
    }
    searchDropdown.innerHTML = "";
    searchResults.forEach((spot, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "spot-result-item";
      btn.setAttribute("role", "option");
      const tag = spot.source === "gps" ? "GPS" : spot.source === "geocoder" ? "US Map" : spot.state || "Peak";
      btn.innerHTML = `
        <span class="spot-result-name">
          <span>${escapeFieldCardHtml(spot.name)}</span>
          <span class="spot-result-tag">${escapeFieldCardHtml(tag)}</span>
        </span>
        <span class="spot-result-sub">${escapeFieldCardHtml(spot.subtitle || "")}</span>
      `;
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        selectSearchSpot(spot);
      });
      btn.addEventListener("click", (e) => {
        if (!searchDropdown.hidden) {
          e.preventDefault();
          selectSearchSpot(spot);
        }
      });
      btn.addEventListener("mouseenter", () => {
        searchActiveIdx = idx;
      });
      searchDropdown.appendChild(btn);
    });
    searchDropdown.hidden = false;
  }

  async function fetchSpotSuggestions(query) {
    try {
      const qs = new URLSearchParams({ q: query, limit: "10" });
      const res = await fetch(`/api/search-spots?${qs.toString()}`);
      if (!res.ok || document.activeElement !== searchInput) return;
      const data = await res.json();
      if (document.activeElement !== searchInput) return;
      renderSearchDropdown(data.results || [], query);
    } catch (_) {
      // Ignore transient network errors while typing
    }
  }

  searchInput?.addEventListener("focus", () => {
    searchInput.select();
    fetchSpotSuggestions("");
  });

  searchInput?.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    const q = searchInput.value.trim();
    searchDebounce = setTimeout(() => fetchSpotSuggestions(q), 120);
  });

  searchInput?.addEventListener("keydown", async (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Escape") {
      hideSearchDropdown();
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      clearTimeout(searchDebounce);
      const q = searchInput.value.trim();
      if (
        !searchDropdown?.hidden &&
        searchResults.length > 0 &&
        (searchActiveIdx >= 0 || searchLastQuery.toLowerCase() === q.toLowerCase())
      ) {
        selectSearchSpot(searchResults[Math.max(0, searchActiveIdx)]);
        return;
      }
      if (q) {
        try {
          const qs = new URLSearchParams({ q, limit: "5" });
          const res = await fetch(`/api/search-spots?${qs.toString()}`);
          if (res.ok) {
            const data = await res.json();
            if (data.results?.length) {
              selectSearchSpot(data.results[0]);
            }
          }
        } catch (_) {}
      }
      return;
    }
    if (!searchDropdown || searchDropdown.hidden) return;
    const items = searchDropdown.querySelectorAll(".spot-result-item");
    if (e.key === "ArrowDown") {
      e.preventDefault();
      searchActiveIdx = Math.min(items.length - 1, searchActiveIdx + 1);
      items.forEach((el, i) => el.classList.toggle("is-highlighted", i === searchActiveIdx));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      searchActiveIdx = Math.max(0, searchActiveIdx - 1);
      items.forEach((el, i) => el.classList.toggle("is-highlighted", i === searchActiveIdx));
    }
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest("#spot-search-wrap")) {
      hideSearchDropdown();
    }
  });

  // Sync search input value whenever a landmark finishes loading
  const origSummaryEl = document.getElementById("summary-title");
  if (origSummaryEl && searchInput && typeof MutationObserver !== "undefined") {
    new MutationObserver(() => {
      if (document.activeElement !== searchInput && origSummaryEl.textContent) {
        searchInput.value = origSummaryEl.textContent.trim();
      }
    }).observe(origSummaryEl, { childList: true, characterData: true, subtree: true });
  }

  // 8. LightFinder 7-Archetype "Alert Me" Watchlist Popover (/api/watchlists)
  const alertPopover = document.getElementById("alert-popover");
  const alertTitle = document.getElementById("alert-popover-title");
  const alertForm = document.getElementById("alert-create-form");
  const alertStatus = document.getElementById("alert-form-status");
  const alertSavedList = document.getElementById("alert-saved-list");
  const alertArchPicker = document.getElementById("alert-archetype-picker");
  const alertArchHint = document.getElementById("alert-archetype-hint");
  const alertMinSelect = document.getElementById("alert-min-p50");
  const alertPhaseSelect = document.getElementById("alert-phase-select");

  function getSelectedAlertArchetypes() {
    if (!alertArchPicker) return [];
    return Array.from(alertArchPicker.querySelectorAll(".alert-arch-chip.is-selected"))
      .map((btn) => btn.dataset.alertArch)
      .filter((id) => Boolean(id && LIGHT_ARCHETYPE_META[id]));
  }

  function setSelectedAlertArchetypes(ids) {
    if (!alertArchPicker) return;
    const wanted = new Set((ids || []).filter((id) => Boolean(LIGHT_ARCHETYPE_META[id])));
    alertArchPicker.querySelectorAll(".alert-arch-chip").forEach((btn) => {
      const sel = wanted.has(btn.dataset.alertArch);
      btn.classList.toggle("is-selected", sel);
      btn.setAttribute("aria-pressed", sel ? "true" : "false");
    });
    updateAlertArchetypeHint();
  }

  function updateAlertArchetypeHint() {
    if (!alertArchHint) return;
    const selected = getSelectedAlertArchetypes();
    const minPct = Number(alertMinSelect?.value || 50);
    if (!selected.length) {
      alertArchHint.textContent = `Any light · P50 beam ≥ ${minPct}%`;
      return;
    }
    if (selected.length === 1) {
      const meta = LIGHT_ARCHETYPE_META[selected[0]];
      alertArchHint.textContent = `${meta?.name || selected[0]} ≥ ${minPct}%`;
      return;
    }
    alertArchHint.textContent = `${selected.length} combined ≥ ${minPct}%`;
  }

  alertArchPicker?.addEventListener("click", (e) => {
    const chip = e.target.closest(".alert-arch-chip");
    if (!chip) return;
    const nextSel = !chip.classList.contains("is-selected");
    chip.classList.toggle("is-selected", nextSel);
    chip.setAttribute("aria-pressed", nextSel ? "true" : "false");
    updateAlertArchetypeHint();
  });

  alertMinSelect?.addEventListener("change", updateAlertArchetypeHint);

  function formatAlertPhaseLabel(phase) {
    const p = String(phase || "sunset").toLowerCase();
    if (p === "any") return "24h Scan";
    if (p === "both") return "Rise & Set";
    if (p === "sunrise") return "Sunrise";
    return "Sunset";
  }

  async function refreshSavedWatchlists() {
    if (!alertSavedList) return;
    try {
      const res = await fetch("/api/watchlists");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const rules = data.watchlists || [];
      if (!rules.length) {
        alertSavedList.innerHTML = `<span class="muted-note">No saved alerts yet. Pick your Light Archetype(s) above and save to get notified.</span>`;
        return;
      }
      alertSavedList.innerHTML = "";
      rules.forEach((r) => {
        const row = document.createElement("div");
        row.className = "alert-saved-row";
        const dest = r.notify_email || (r.notify_webhook_url ? "Webhook" : "In-App");
        const archIds = Array.isArray(r.target_archetypes) ? r.target_archetypes : [];
        const hasArch = archIds.length > 0;
        const threshold = hasArch
          ? Math.round(Number(r.min_archetype_prob_pct || 50))
          : Math.round(Number(r.min_calibrated_p50_pct || 50));
        const tagsHtml = hasArch
          ? archIds
              .map((aid) => {
                const meta = LIGHT_ARCHETYPE_META[aid];
                const col = meta?.accent_hex || "#f59e0b";
                const lbl = meta?.name || aid;
                return `<span class="alert-saved-tag"><span class="alert-arch-dot" style="--arch-chip-col:${escapeFieldCardHtml(col)};"></span>${escapeFieldCardHtml(lbl)}</span>`;
              })
              .join("")
          : `<span class="alert-saved-tag">P50 Beam</span>`;
        const thresholdLabel = hasArch ? `≥${threshold}% odds` : `≥${threshold}% P50`;

        row.innerHTML = `
          <div class="alert-saved-top">
            <div class="alert-saved-meta">
              <strong>${escapeFieldCardHtml(r.name)}</strong>
              <div class="alert-saved-tags">${tagsHtml}</div>
              <span>${escapeFieldCardHtml(formatAlertPhaseLabel(r.phase))} · ${escapeFieldCardHtml(thresholdLabel)} · ${escapeFieldCardHtml(dest)}</span>
            </div>
            <div class="alert-saved-actions">
              <button type="button" class="alert-check-btn" data-eval-rule="${escapeFieldCardHtml(r.id)}" title="Check today's odds">Check</button>
              <button type="button" class="icon-btn icon-btn-xs" data-del-rule="${escapeFieldCardHtml(r.id)}" title="Delete alert">✕</button>
            </div>
          </div>
          <div class="alert-eval-pill" data-eval-out hidden></div>
        `;
        row.querySelector("[data-del-rule]")?.addEventListener("click", async () => {
          await fetch(`/api/watchlists/${encodeURIComponent(r.id)}`, { method: "DELETE" });
          refreshSavedWatchlists();
        });
        row.querySelector("[data-eval-rule]")?.addEventListener("click", async (evClick) => {
          const btn = evClick.currentTarget;
          const outEl = row.querySelector("[data-eval-out]");
          if (!outEl) return;
          btn.disabled = true;
          btn.textContent = "…";
          outEl.hidden = false;
          outEl.className = "alert-eval-pill";
          outEl.textContent = "Evaluating live 3D corridor…";
          try {
            const qs = new URLSearchParams({ rule_id: r.id, date: state.date });
            const eRes = await fetch(`/api/alerts/evaluate?${qs.toString()}`);
            if (!eRes.ok) throw new Error(`HTTP ${eRes.status}`);
            const eData = await eRes.json();
            const first = (eData.evaluations || [])[0];
            if (!first) {
              outEl.textContent = "No evaluation returned for this rule.";
            } else {
              const dec = String(first.decision || "SUPPRESS").toUpperCase();
              outEl.className = `alert-eval-pill is-${dec.toLowerCase()}`;
              const bestTime = first.best_time_local ? ` @ ${first.best_time_local}` : "";
              const archInfo =
                first.matched_archetype_name && first.combined_target_prob_pct != null
                  ? `${Math.round(Number(first.combined_target_prob_pct))}% ${first.matched_archetype_name}${bestTime}`
                  : first.primary_phenomenon || "";
              const detail = first.reason || first.headline || "";
              outEl.textContent = `${dec}${archInfo ? ` · ${archInfo}` : ""} — ${detail}`;
            }
          } catch (err) {
            outEl.textContent = `Check failed: ${err.message}`;
          } finally {
            btn.disabled = false;
            btn.textContent = "Check";
          }
        });
        alertSavedList.appendChild(row);
      });
    } catch (err) {
      alertSavedList.innerHTML = `<span class="muted-note">Could not load alerts: ${escapeFieldCardHtml(err.message)}</span>`;
    }
  }

  document.getElementById("btn-open-alert-popover")?.addEventListener("click", () => {
    const lmName = state.shootReport?.target_landmark?.name || state.landmark;
    if (alertTitle) alertTitle.textContent = `Alert for ${lmName}`;
    if (alertStatus) alertStatus.hidden = true;
    const activeArch = state.pinnedArchetypeId || state.activeArchetypeId || "filtered_gold";
    setSelectedAlertArchetypes([activeArch]);
    if (alertPhaseSelect) {
      const hrNow = Math.floor((state.currentMinutes || 0) / 60);
      const isMidday = hrNow >= 10 && hrNow <= 15;
      const isAllDayArch = ["giant_softbox", "high_thin_veil", "harsh_sun", "atmospheric_diffusion", "clearing_storm"].includes(activeArch);
      if (isMidday && isAllDayArch) {
        alertPhaseSelect.value = "any";
      } else {
        const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
        alertPhaseSelect.value = isSunrise ? "sunrise" : "sunset";
      }
    }
    refreshSavedWatchlists();
  });

  alertForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const lm = state.shootReport?.target_landmark;
    const spotName = lm?.name || state.landmark;
    const selectedArchs = getSelectedAlertArchetypes();
    const minOdds = Number(alertMinSelect?.value || 50);
    const payload = {
      name: spotName,
      lat: lm?.summit_lat ?? 37.5945,
      lon: lm?.summit_lon ?? -122.5028,
      elev_m: lm?.summit_elevation_m ?? null,
      phase: alertPhaseSelect?.value || "sunset",
      target_archetypes: selectedArchs,
      min_archetype_prob_pct: selectedArchs.length ? minOdds : 0,
      min_calibrated_p50_pct: minOdds,
      notify_email: document.getElementById("alert-email-input")?.value?.trim() || null,
      notify_webhook_url: document.getElementById("alert-webhook-input")?.value?.trim() || null,
    };
    if (alertStatus) {
      alertStatus.hidden = false;
      alertStatus.textContent = "Saving alert…";
    }
    try {
      const res = await fetch("/api/watchlists", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errDoc = await res.json().catch(() => ({}));
        throw new Error(errDoc.detail || `HTTP ${res.status}`);
      }
      const archSummary = selectedArchs.length
        ? selectedArchs.map((a) => LIGHT_ARCHETYPE_META[a]?.name || a).join(" + ")
        : "P50 Light";
      if (alertStatus) alertStatus.textContent = `Saved alert for ${spotName} (${archSummary} ≥${minOdds}%).`;
      refreshSavedWatchlists();
    } catch (err) {
      if (alertStatus) alertStatus.textContent = `Error: ${err.message}`;
    }
  });

  // 9. Shareable Deep-Link Copy (#btn-share-shoot)
  document.getElementById("btn-share-shoot")?.addEventListener("click", async () => {
    const lm = state.shootReport?.target_landmark;
    const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
    const qs = new URLSearchParams({
      name: lm?.name || state.landmark,
      date: state.date,
      phase: isSunrise ? "sunrise" : "sunset",
      mm: String(state.focalLengthMm || 35),
    });
    if (lm?.summit_lat != null && lm?.summit_lon != null) {
      qs.set("lat", Number(lm.summit_lat).toFixed(5));
      qs.set("lon", Number(lm.summit_lon).toFixed(5));
    }
    const shareUrl = `${window.location.origin}/?${qs.toString()}`;
    window.history.replaceState({}, "", `/?${qs.toString()}`);
    const lbl = document.getElementById("share-btn-label");
    try {
      await navigator.clipboard.writeText(shareUrl);
      if (lbl) lbl.textContent = "Link Copied";
    } catch (_) {
      if (lbl) lbl.textContent = "URL Ready";
    }
    setTimeout(() => {
      if (lbl) lbl.textContent = "Share";
    }, 1800);
  });

  // 10. 1-Tap Post-Shoot Light + Crowd Ground-Truth Feedback (/api/field-reports)
  document.querySelectorAll("[data-report-crowd]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const level = btn.dataset.reportCrowd;
      state.selectedCrowdReport = state.selectedCrowdReport === level ? null : level;
      document.querySelectorAll("[data-report-crowd]").forEach((b) => {
        const active = b.dataset.reportCrowd === state.selectedCrowdReport;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
    });
  });

  document.querySelectorAll("[data-report-outcome]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const outcome = btn.dataset.reportOutcome;
      const lm = state.shootReport?.target_landmark;
      const wr = state.weatherReport;
      const cal = wr?.calibrated_probabilities || {};
      const inv = wr?.inversion_model || {};
      const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
      const statusEl = document.getElementById("feedback-status-label");
      document.querySelectorAll("[data-report-outcome]").forEach((b) => b.classList.toggle("is-active", b === btn));
      if (statusEl) statusEl.textContent = "Logging…";
      try {
        const res = await fetch("/api/field-reports", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            spot_name: lm?.name || state.landmark,
            lat: lm?.summit_lat ?? 37.5945,
            lon: lm?.summit_lon ?? -122.5028,
            date: state.date,
            phase: isSunrise ? "sunrise" : "sunset",
            outcome,
            crowd_level: state.selectedCrowdReport,
            predicted_p50_pct: cal.transmittance_p50_pct ?? wr?.ray_transmittance_pct ?? null,
            predicted_alpenglow_score: wr?.alpenglow_score ?? null,
            predicted_fog_top_ft: inv.fog_top_p50_ft ?? inv.fog_top_ft ?? null,
          }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const crowdSuffix = state.selectedCrowdReport ? ` · ${state.selectedCrowdReport}` : "";
        if (statusEl) statusEl.textContent = `Logged (${outcome}${crowdSuffix}) · Thanks`;
      } catch (_) {
        if (statusEl) statusEl.textContent = "Did it happen?";
      }
    });
  });
})();

// ============================================================================
// Map-First Quiet Light Explorer: Draped Trails, Glowing Pins & Spot Light Card
// ============================================================================
let _parkExplorerSeq = 0;

function getActiveWeatherQueryParams() {
  const wr = state.weatherReport;
  if (!wr) return "";
  const inv = wr.inversion_model || {};
  const fogFt = inv.fog_top_p50_ft ?? inv.fog_top_ft ?? wr.fog_top_p50_ft;
  const fogPct = wr.valley_inversion_fog_pct ?? 0;
  const lowPct = wr.cloud_low_pct ?? 0;
  const highPct = wr.cloud_high_pct ?? 0;
  const odds = wr.calibrated_probabilities?.transmittance_p50_pct ?? wr.alpenglow_score ?? 58;
  const archMeta = LIGHT_ARCHETYPE_META[state.activeArchetypeId];
  const parts = [];
  if (Number.isFinite(Number(fogFt))) parts.push(`fog_lid_ft=${encodeURIComponent(Number(fogFt).toFixed(0))}`);
  parts.push(`fog_pct=${encodeURIComponent(Number(fogPct).toFixed(1))}`);
  parts.push(`low_pct=${encodeURIComponent(Number(lowPct).toFixed(1))}`);
  parts.push(`high_pct=${encodeURIComponent(Number(highPct).toFixed(1))}`);
  parts.push(`light_odds_pct=${encodeURIComponent(Number(odds).toFixed(1))}`);
  if (archMeta?.name) parts.push(`archetype_label=${encodeURIComponent(archMeta.name)}`);
  return parts.length ? `&${parts.join("&")}` : "";
}

function syncActiveParkPill(parkId) {
  state.parkId = parkId || null;
}

function updateQuietPinGlowForTime(minutesLocal) {
  if (!quietPinEntries.length) return;
  const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  for (const entry of quietPinEntries) {
    const vp = entry.vp;
    const winSr = vp.sunrise_window_min || [360, 430];
    const winSs = vp.sunset_window_min || [1010, 1085];
    const distToWin = (win) => {
      if (minutesLocal >= win[0] && minutesLocal <= win[1]) return 0;
      return Math.min(Math.abs(minutesLocal - win[0]), Math.abs(minutesLocal - win[1]));
    };
    const dMin = Math.min(distToWin(winSr), distToWin(winSs));
    const phaseBias = isSunrise ? distToWin(winSr) : distToWin(winSs);
    const activeGlow = Math.max(0.18, 1.0 - Math.min(dMin, phaseBias * 1.15) / 70.0);
    const isSelected = state.selectedQuietPinId === vp.id;
    const isFogged = vp.fog_status === "in_fog";
    const scaleBase = isSelected ? 1.42 : 0.85 + activeGlow * 0.55;
    entry.haloMesh.scale.set(scaleBase, scaleBase, 1);
    entry.haloMesh.material.opacity = isFogged ? 0.16 : Math.min(0.92, 0.25 + activeGlow * 0.65);
    entry.beaconMesh.scale.setScalar(isSelected ? 1.32 : 0.85 + activeGlow * 0.35);
    if (entry.beaconMesh.material?.emissiveIntensity !== undefined) {
      entry.beaconMesh.material.emissiveIntensity = isFogged ? 0.15 : 0.35 + activeGlow * 1.1;
    }
  }
}

function findNearestRenderedTrailHit(wx, wz, maxDistM = 170) {
  let best = null;
  let bestD2 = maxDistM * maxDistM;
  for (const item of renderedTrailIndex) {
    if (
      wx < item.minX - maxDistM ||
      wx > item.maxX + maxDistM ||
      wz < item.minZ - maxDistM ||
      wz > item.maxZ + maxDistM
    ) {
      continue;
    }
    const pts = item.pts;
    for (let i = 1; i < pts.length; i++) {
      const ax = pts[i - 1].x;
      const ay = pts[i - 1].y;
      const az = pts[i - 1].z;
      const bx = pts[i].x - ax;
      const by = pts[i].y - ay;
      const bz = pts[i].z - az;
      const len2 = bx * bx + bz * bz;
      let t = 0;
      if (len2 > 1e-4) {
        t = Math.max(0, Math.min(1, ((wx - ax) * bx + (wz - az) * bz) / len2));
      }
      const px = ax + t * bx;
      const pz = az + t * bz;
      const dx = wx - px;
      const dz = wz - pz;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        const idx0 = pts[i - 1].origIdx ?? i - 1;
        const idx1 = pts[i].origIdx ?? i;
        best = {
          trail: item.trail,
          x: px,
          y: ay + t * by,
          z: pz,
          origIdx: idx0 + (idx1 - idx0) * t,
          distM: Math.sqrt(d2),
        };
      }
    }
  }
  return best;
}

function decodeCanopyRingBase64(b64, minDeg = -25.0, stepDeg = 0.5) {
  if (!b64) return null;
  const bin = atob(b64);
  const out = new Float32Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = minDeg + bin.charCodeAt(i) * stepDeg;
  }
  return out;
}

function getDecodedTrailCanopySamples(trail, ringMeta) {
  if (!trail || !Array.isArray(trail.canopy_samples) || trail.canopy_samples.length === 0) {
    return null;
  }
  if (trail._decodedCanopy) return trail._decodedCanopy;
  const minDeg = ringMeta?.min_deg ?? -25.0;
  const stepDeg = ringMeta?.step_deg ?? 0.5;
  const decoded = trail.canopy_samples.map((s) => ({
    i: Number(s.i ?? 0),
    oh: Number(s.oh ?? 0),
    dn: Number(s.dn ?? 55),
    rc: decodeCanopyRingBase64(s.rc, minDeg, stepDeg),
    rb: decodeCanopyRingBase64(s.rb, minDeg, stepDeg),
  }));
  decoded.sort((a, b) => a.i - b.i);
  trail._decodedCanopy = decoded;
  return decoded;
}

function interpCanopyRingDeg(ring, azDeg) {
  if (!ring || ring.length === 0) return -25.0;
  const n = ring.length;
  const pos = ((((azDeg % 360) + 360) % 360) / 360) * n;
  const i0 = Math.floor(pos) % n;
  const i1 = (i0 + 1) % n;
  const f = pos - Math.floor(pos);
  return ring[i0] * (1 - f) + ring[i1] * f;
}

function evaluateTrailVertexCanopyState(decodedSamples, origIdx, wx, wy, wz, targetPos) {
  if (!decodedSamples || decodedSamples.length === 0 || !targetPos) return 1.0;
  // Binary search nearest pre-baked trail canopy sample by original coordinate index
  let lo = 0;
  let hi = decodedSamples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (decodedSamples[mid].i < origIdx) lo = mid + 1;
    else hi = mid;
  }
  let s = decodedSamples[lo];
  if (lo > 0 && Math.abs(decodedSamples[lo - 1].i - origIdx) < Math.abs(s.i - origIdx)) {
    s = decodedSamples[lo - 1];
  }
  if (!s.rc || !s.rb) return 1.0;

  // Bearing & elevation angle from trail eye (wy + 1.8m) to target summit (with Earth curvature drop)
  const de = targetPos.x - wx;
  const dn = -(targetPos.z - wz); // Three.js -Z is North
  const distM = Math.max(1.0, Math.hypot(de, dn));
  const azDeg = ((Math.atan2(de, dn) * 180) / Math.PI + 360) % 360;
  const curvDrop = (distM * distM) / 14698000.0;
  const targetElDeg = (Math.atan2((targetPos.y - curvDrop) - (wy + 1.8), distM) * 180) / Math.PI;

  const elC = interpCanopyRingDeg(s.rc, azDeg);
  const elB = interpCanopyRingDeg(s.rb, azDeg);
  const clrC = targetElDeg - elC;
  const clrB = targetElDeg - elB;

  // 3-state encoding matching planner/canopy.py:
  // 1.0 = Open, 0.5 = Partial / Windowed (scout ±40 ft), 0.0 = Foliage-Occluded
  if (elC <= -15.0 || (clrC >= 0.8 && (s.oh < 8.0 || clrC >= 4.0))) {
    return 1.0;
  }
  if (clrB >= -2.5 || clrC >= -4.5 || (s.dn < 38.0 && clrC >= -12.0)) {
    return 0.5;
  }
  return 0.0;
}

function appendTerrainRibbon(
  outPositions,
  outCenters,
  outDiffs,
  pts,
  halfWidth,
  yOffset,
  diffCode,
  outCanopy = null,
  outTrailDist = null,
  canopyStates = null
) {
  if (pts.length < 2) return;
  let prevLx = 0, prevLy = 0, prevLz = 0;
  let prevRx = 0, prevRy = 0, prevRz = 0;
  let prevCx = 0, prevCy = 0, prevCz = 0;
  let prevCanopy = 1.0;
  let prevDist = 0.0;
  let cumDist = 0.0;
  let hasPrev = false;

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (i > 0) {
      cumDist += Math.hypot(p.x - pts[i - 1].x, p.z - pts[i - 1].z);
    }
    const curCanopy = canopyStates ? canopyStates[i] : 1.0;
    let tx = 0;
    let tz = 0;
    if (i === 0) {
      tx = pts[1].x - p.x;
      tz = pts[1].z - p.z;
    } else if (i === pts.length - 1) {
      tx = p.x - pts[i - 1].x;
      tz = p.z - pts[i - 1].z;
    } else {
      tx = pts[i + 1].x - pts[i - 1].x;
      tz = pts[i + 1].z - pts[i - 1].z;
      if (Math.hypot(tx, tz) < 0.25) {
        tx = pts[i + 1].x - p.x;
        tz = pts[i + 1].z - p.z;
      }
    }
    const len = Math.hypot(tx, tz);
    if (len < 1e-3) continue;
    // Perpendicular right vector in XZ plane — sample LEFT and RIGHT edge terrain height INDEPENDENTLY
    // so steep granite walls never float or overhang on the downhill edge!
    const nx = (-tz / len) * halfWidth;
    const nz = (tx / len) * halfWidth;
    const lx = p.x - nx;
    const lz = p.z - nz;
    const rx = p.x + nx;
    const rz = p.z + nz;
    const ly = sampleRenderedTerrainMeshY(lx, lz) + yOffset;
    const ry = sampleRenderedTerrainMeshY(rx, rz) + yOffset;

    if (hasPrev) {
      outPositions.push(
        prevLx, prevLy, prevLz,
        prevRx, prevRy, prevRz,
        rx, ry, rz,
        prevLx, prevLy, prevLz,
        rx, ry, rz,
        lx, ly, lz
      );
      outCenters.push(
        prevCx, prevCy, prevCz,
        prevCx, prevCy, prevCz,
        p.x, p.y, p.z,
        prevCx, prevCy, prevCz,
        p.x, p.y, p.z,
        p.x, p.y, p.z
      );
      outDiffs.push(diffCode, diffCode, diffCode, diffCode, diffCode, diffCode);
      if (outCanopy) {
        outCanopy.push(prevCanopy, prevCanopy, curCanopy, prevCanopy, curCanopy, curCanopy);
      }
      if (outTrailDist) {
        outTrailDist.push(prevDist, prevDist, cumDist, prevDist, cumDist, cumDist);
      }
    }
    prevLx = lx;
    prevLy = ly;
    prevLz = lz;
    prevRx = rx;
    prevRy = ry;
    prevRz = rz;
    prevCx = p.x;
    prevCy = p.y;
    prevCz = p.z;
    prevCanopy = curCanopy;
    prevDist = cumDist;
    hasPrev = true;
  }
}

const TRAIL_PHOTO_SCORE_VERTEX_SHADER = /* glsl */ `
  attribute vec3 aCenter;
  attribute float aDiffCode;
  attribute float aCanopyState;   // 1.0 = Open, 0.5 = Partial/Windowed, 0.0 = Foliage-Occluded
  attribute float aTrailDist;     // Cumulative meters along trail ribbon (drives crisp dash on Partial)

  uniform sampler2D uHeightTex;
  uniform float uGridSize;
  uniform float uSpanM;
  uniform float uMinZ;
  uniform vec3 uTargetWorld;
  uniform vec3 uCrownRim[8];
  uniform vec3 uSunDirWorld;
  uniform float uSunElDeg;
  uniform float uFogTopM;
  uniform float uFogStrength;
  uniform float uTrailColorMode;  // 0.0 = Live Photo Light & LOS Score, 1.0 = Difficulty
  uniform float uTrailLightFilter; // 0.0 = All, 1.0 = Alpenglow (Front), 2.0 = Split (Side), 3.0 = Backlit/Sunstar
  uniform float uIsCasing;        // 0.0 = colored core stripe, 1.0 = dark contrast casing

  varying vec4 vColor;
  varying float vPartialMask;
  varying float vTrailDist;

  float sampleTrailDemY(vec2 xz, out bool inside) {
    float halfSpan = uSpanM * 0.5;
    vec2 uv = vec2((xz.x + halfSpan) / uSpanM, (-xz.y + halfSpan) / uSpanM);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
      inside = false;
      return 0.0;
    }
    inside = true;
    float n = max(uGridSize, 240.0);
    vec2 tcUv = uv * ((n - 1.0) / n) + vec2(0.5 / n);
    return texture2D(uHeightTex, tcUv).r - uMinZ;
  }

  float evalTrailLosToPoint(vec3 eyePos, vec3 aimPt, float selfClearFrac) {
    float dM = length(aimPt.xz - eyePos.xz);
    if (dM < 120.0 || dM > 22000.0) return 0.0;
    float maxObs = -999.0;
    float tStart = 0.06;
    float tEnd = max(tStart + 0.05, 1.0 - selfClearFrac);
    for (int i = 0; i < 18; i++) {
      float t = mix(tStart, tEnd, float(i) / 17.0);
      vec3 sp = mix(eyePos, aimPt, t);
      bool inside = false;
      float ty = sampleTrailDemY(sp.xz, inside);
      if (inside) {
        float curv = (dM * t * dM * (1.0 - t)) / 14698000.0;
        maxObs = max(maxObs, ty - (sp.y - curv));
      }
    }
    return 1.0 - smoothstep(3.0, 16.0, maxObs);
  }

  void main() {
    vTrailDist = aTrailDist;
    vPartialMask = 0.0;

    if (uTrailColorMode > 0.5) {
      // Classic Difficulty Mode (Easy / Moderate / Hard)
      if (uIsCasing > 0.5) {
        vColor = vec4(0.035, 0.058, 0.114, 0.84);
      } else {
        vec3 dCol = aDiffCode < 0.5
          ? vec3(0.204, 0.827, 0.600)
          : (aDiffCode > 1.5 ? vec3(0.984, 0.573, 0.235) : vec3(0.220, 0.741, 0.973));
        vColor = vec4(dCol, 0.94);
      }
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      return;
    }

    // 1. Multi-Aspect 3D Crown Line-of-Sight: test BOTH the summit AND the camera-facing rim crest
    //    so monoliths like Half Dome can be photographed from all 360° without self-occlusion!
    vec3 eyePos = aCenter + vec3(0.0, 2.4, 0.0);
    vec3 summitPt = uTargetWorld + vec3(0.0, 8.0, 0.0);
    vec2 deltaXZ = summitPt.xz - eyePos.xz;
    float distM = length(deltaXZ);

    vec2 dirToCam = normalize(eyePos.xz - uTargetWorld.xz + vec2(1e-5, 0.0));
    vec3 facingRim = uCrownRim[0];
    float bestFacingDot = -2.0;
    for (int k = 0; k < 8; k++) {
      vec2 rimOff = uCrownRim[k].xz - uTargetWorld.xz;
      float rimLen = length(rimOff);
      float dFace = rimLen > 1.0 ? dot(rimOff / rimLen, dirToCam) : -1.0;
      if (dFace > bestFacingDot) {
        bestFacingDot = dFace;
        facingRim = uCrownRim[k];
      }
    }
    vec3 rimPt = facingRim + vec3(0.0, 8.0, 0.0);

    float losClear = 0.0;
    if (distM >= 160.0 && distM <= 22000.0) {
      float summitSelfClear = clamp(200.0 / max(distM, 1.0), 0.06, 0.20);
      float rimSelfClear = clamp(120.0 / max(distM, 1.0), 0.05, 0.14);
      float losSummit = evalTrailLosToPoint(eyePos, summitPt, summitSelfClear);
      float losRim = evalTrailLosToPoint(eyePos, rimPt, rimSelfClear);
      losClear = max(losSummit, losRim);
    }

    // 2. Check if direct sunlight reaches the landmark crown at this scrubbed time of day
    float targetSunLit = 0.0;
    if (uSunElDeg > -1.2 && losClear > 0.05) {
      vec3 sDir = normalize(uSunDirWorld);
      float maxSunMarch = min(uSpanM * 0.42, 9600.0);
      float sunObs = -999.0;
      vec3 sunProbe = summitPt + vec3(0.0, 6.0, 0.0);
      for (int j = 1; j <= 14; j++) {
        float md = (float(j) / 14.0) * maxSunMarch;
        vec3 mp = sunProbe + sDir * md;
        bool inS = false;
        float gy = sampleTrailDemY(mp.xz, inS);
        if (!inS) break;
        float curvS = (md * md) / 14698000.0;
        sunObs = max(sunObs, gy - (mp.y - curvS));
      }
      targetSunLit = (1.0 - smoothstep(2.0, 18.0, sunObs)) * smoothstep(-1.2, 0.4, uSunElDeg);
    }

    // 3. Camera-to-Sun Lighting Style (Front Alpenglow vs. Split Chiaroscuro vs. Backlit Sun-Behind-Rock)
    vec2 camFromSubj = normalize(eyePos.xz - summitPt.xz + vec2(1e-5, 0.0));
    vec2 sunHoriz = normalize(uSunDirWorld.xz + vec2(1e-5, 0.0));
    float cosLight = dot(camFromSubj, sunHoriz);

    // Three distinct lighting geometries around the monolith:
    // - Front Alpenglow (0..44 deg off sun): rock face bathed in warm direct light
    // - Split / Chiaroscuro (44..125 deg): half alpenglow, half deep shadow
    // - Backlit Rim & Sun-Behind-Summit Corridor (125..180 deg): silhouette & grazing sunstar
    float wFront = smoothstep(0.42, 0.72, cosLight);
    float wBack  = smoothstep(-0.32, -0.60, cosLight);
    float wSplit = clamp(1.0 - wFront - wBack, 0.0, 1.0);

    // Exact 3D angular alignment with the sun behind the rock crest (narrow shadow-cone corridor!)
    vec3 camToSummit = normalize(summitPt - eyePos + vec3(0.0, 1e-4, 0.0));
    vec3 sunDirN = normalize(uSunDirWorld + vec3(0.0, 1e-4, 0.0));
    float align3D = dot(camToSummit, sunDirN);
    float sunCone = smoothstep(0.955, 0.992, align3D);

    float goldenWindow = smoothstep(-2.0, 0.6, uSunElDeg) * (1.0 - smoothstep(11.5, 24.0, uSunElDeg));
    float daySunWindow = smoothstep(0.0, 4.0, uSunElDeg);
    float blueHourWindow = smoothstep(-6.5, -2.5, uSunElDeg) * (1.0 - smoothstep(-1.6, 1.0, uSunElDeg));
    float distFit = smoothstep(160.0, 480.0, distM) * (1.0 - smoothstep(10500.0, 21000.0, distM));

    // 4. Fog-Lid Immersion vs. Above-Fog Sea Bonus
    float zAsl = aCenter.y + uMinZ;
    float fogActive = smoothstep(0.16, 0.35, uFogStrength);
    float inFog = fogActive * smoothstep(uFogTopM + 20.0, uFogTopM - 35.0, zAsl);

    // Strict LOS gate: no-LOS trail sections are ALWAYS rendered dull matte grey (never highlighted)
    float hasLos = smoothstep(0.18, 0.48, losClear) * (1.0 - inFog) * distFit;

    // 3-State Canopy Openness weights (Open = 1.0, Partial/Windowed = 0.5, Foliage-Occluded = 0.0)
    float isCanopyOpen     = smoothstep(0.68, 0.88, aCanopyState);
    float isCanopyOccluded = 1.0 - smoothstep(0.12, 0.32, aCanopyState);
    float isCanopyPartial  = clamp(1.0 - isCanopyOpen - isCanopyOccluded, 0.0, 1.0);

    // Optional lighting-style filter (0 = All, 1 = Alpenglow, 2 = Split, 3 = Backlit/Sunstar)
    float filterMatch = 1.0;
    if (uTrailLightFilter > 0.5 && uTrailLightFilter < 1.5) {
      filterMatch = smoothstep(0.25, 0.65, wFront);
    } else if (uTrailLightFilter >= 1.5 && uTrailLightFilter < 2.5) {
      filterMatch = smoothstep(0.25, 0.65, wSplit);
    } else if (uTrailLightFilter >= 2.5) {
      filterMatch = smoothstep(0.20, 0.60, max(wBack, sunCone));
    }

    // Distinct photographers' color encoding for visible trail segments
    vec3 frontCol = vec3(1.00, 0.42, 0.22); // Alpenglow Coral-Orange (full lit face)
    vec3 splitCol = vec3(0.99, 0.79, 0.20); // Chiaroscuro Amber-Gold (half light / half shadow)
    vec3 backCol  = mix(vec3(0.84, 0.40, 0.99), vec3(1.00, 0.54, 0.84), sunCone); // Backlit Violet -> Rose-Gold Sunstar
    vec3 styleCol = frontCol * wFront + splitCol * wSplit + backCol * wBack;

    // Blend intensity by time-of-day sunlight on the rock (peak vibrancy in golden hour; softer in midday; cool blue in twilight)
    float warmSunStrength = clamp(
      max(goldenWindow * (0.55 + 0.45 * targetSunLit), daySunWindow * (0.38 + 0.32 * targetSunLit)),
      0.0,
      1.0
    );
    vec3 neutralClearCol = mix(vec3(0.24, 0.78, 0.62), vec3(0.24, 0.74, 0.98), blueHourWindow);
    vec3 activeStyleCol = mix(neutralClearCol, styleCol, warmSunStrength);

    // Highlight strength: 0 = blocked/filtered, 1 = open visible trail; muted forest-green for canopy-occluded
    float visMatch = hasLos * filterMatch;
    float openHighlight = visMatch * (isCanopyOpen + isCanopyPartial * 0.76);
    float treeBlockedMask = hasLos * isCanopyOccluded;
    vPartialMask = visMatch * isCanopyPartial * (1.0 - uIsCasing);

    if (uIsCasing > 0.5) {
      float casingAlpha = mix(0.14, 0.88, openHighlight);
      casingAlpha = max(casingAlpha, treeBlockedMask * 0.30);
      vec3 casingCol = mix(vec3(0.08, 0.09, 0.11), vec3(0.05, 0.04, 0.07), openHighlight);
      casingCol = mix(casingCol, vec3(0.04, 0.10, 0.06), treeBlockedMask * 0.8);
      vColor = vec4(casingCol, casingAlpha);
    } else {
      vec3 dullGrey    = vec3(0.42, 0.44, 0.48); // Terrain-blocked (No LOS)
      vec3 fogGrey     = vec3(0.46, 0.50, 0.56);
      vec3 forestGreen = vec3(0.20, 0.42, 0.28); // Distinct muted forest-green for Foliage-Occluded
      vec3 baseOff     = mix(dullGrey, fogGrey, inFog * losClear);
      baseOff          = mix(baseOff, forestGreen, treeBlockedMask);

      // Slightly mute partial/windowed segments so pure Open segments shine brightest
      vec3 partialMuted = mix(activeStyleCol, vec3(0.76, 0.78, 0.72), 0.22);
      vec3 litCol       = mix(activeStyleCol, partialMuted, isCanopyPartial);
      vec3 col          = mix(baseOff, litCol, openHighlight);
      // Extra pop inside the exact Sun-Behind-Summit shadow cone during golden hour (only when Open)
      col = mix(col, vec3(1.00, 0.72, 0.90), visMatch * isCanopyOpen * sunCone * goldenWindow * 0.35);

      float alpha = mix(0.32, 0.98, openHighlight);
      alpha = max(alpha, treeBlockedMask * 0.66);
      vColor = vec4(col, alpha);
    }

    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const TRAIL_PHOTO_SCORE_FRAGMENT_SHADER = /* glsl */ `
  varying vec4 vColor;
  varying float vPartialMask;
  varying float vTrailDist;
  void main() {
    float alpha = vColor.a;
    if (vPartialMask > 0.25) {
      // Crisp periodic dash (~38 m on / ~22 m soft-dimmed) signaling "Partial Tree Window — scout ±40 ft"
      float dashCycle = fract(vTrailDist / 60.0);
      float dashOn = smoothstep(0.0, 0.06, dashCycle) * (1.0 - smoothstep(0.62, 0.68, dashCycle));
      alpha *= mix(1.0, 0.34 + 0.66 * dashOn, vPartialMask);
    }
    if (alpha < 0.05) discard;
    gl_FragColor = vec4(vColor.rgb, alpha);
  }
`;

let parkTrailCoreMat = null;
let parkTrailCasingMat = null;
let parkTrailCanopyBindings = [];
let lastParkTrailCanopyTargetKey = "";

function getActiveTrailPhotoTargetWorld() {
  if (state.trailPhotoTarget && state.terrainPatch) {
    const t = state.trailPhotoTarget;
    const p = latLonElevToWorld(t.lat, t.lon, t.elevM || 0);
    p.y = sampleLocalTerrainY(p.x, -p.z);
    const pseudoLm = {
      summit_lat: t.lat,
      summit_lon: t.lon,
      summit_elevation_m: (state.terrainPatch.min_elevation_m ?? 0) + p.y,
    };
    const crown = getLandmark3DCrownCandidates(pseudoLm);
    return {
      pos: p,
      rimWorlds: crown ? crown.rimWorlds : Array.from({ length: 8 }, () => p.clone()),
      name: t.name || "Selected Subject",
    };
  }
  const lm = state.shootReport?.target_landmark;
  if (lm && state.terrainPatch) {
    const crown = getLandmark3DCrownCandidates(lm);
    if (crown) {
      return {
        pos: crown.summit.world,
        rimWorlds: crown.rimWorlds,
        name: lm.name || state.landmark,
      };
    }
    const p = latLonElevToWorld(
      lm.summit_lat ?? lm.upper_face_lat,
      lm.summit_lon ?? lm.upper_face_lon,
      lm.summit_elevation_m ?? lm.upper_face_z_m
    );
    return {
      pos: p,
      rimWorlds: Array.from({ length: 8 }, () => p.clone()),
      name: lm.name || state.landmark,
    };
  }
  return null;
}

function ensureParkTrailMaterials() {
  if (parkTrailCoreMat && parkTrailCasingMat) return;
  const makeUniforms = (isCasing) => ({
    uHeightTex: { value: terrainShaderMaterial?.uniforms?.uHeightTex?.value || dummyWhiteTex },
    uGridSize: { value: state.terrainPatch?.grid_size || 700 },
    uSpanM: { value: state.terrainPatch?.span_m || 28000 },
    uMinZ: { value: state.terrainPatch?.min_elevation_m || 0 },
    uTargetWorld: { value: new THREE.Vector3(0, 400, 0) },
    uCrownRim: { value: Array.from({ length: 8 }, () => new THREE.Vector3(0, 400, 0)) },
    uSunDirWorld: { value: new THREE.Vector3(-0.85, 0.15, 0.2).normalize() },
    uSunElDeg: { value: 5.0 },
    uFogTopM: { value: 0.0 },
    uFogStrength: { value: 0.0 },
    uTrailColorMode: { value: state.trailColorMode === "difficulty" ? 1.0 : 0.0 },
    uTrailLightFilter: { value: 0.0 },
    uIsCasing: { value: isCasing ? 1.0 : 0.0 },
  });

  parkTrailCasingMat = new THREE.ShaderMaterial({
    vertexShader: TRAIL_PHOTO_SCORE_VERTEX_SHADER,
    fragmentShader: TRAIL_PHOTO_SCORE_FRAGMENT_SHADER,
    uniforms: makeUniforms(true),
    transparent: true,
    side: THREE.DoubleSide,
    depthTest: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });

  parkTrailCoreMat = new THREE.ShaderMaterial({
    vertexShader: TRAIL_PHOTO_SCORE_VERTEX_SHADER,
    fragmentShader: TRAIL_PHOTO_SCORE_FRAGMENT_SHADER,
    uniforms: makeUniforms(false),
    transparent: true,
    side: THREE.DoubleSide,
    depthTest: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -3,
    polygonOffsetUnits: -3,
  });
}

function refreshParkTrailCanopyStates(targetInfo) {
  if (!targetInfo || !parkTrailCanopyBindings.length) return;
  const tKey = `${targetInfo.pos.x.toFixed(1)}:${targetInfo.pos.y.toFixed(1)}:${targetInfo.pos.z.toFixed(1)}`;
  if (tKey === lastParkTrailCanopyTargetKey) return;
  lastParkTrailCanopyTargetKey = tKey;

  const ringMeta = state.parkExplorerData?.canopy_ring_meta || null;
  for (const binding of parkTrailCanopyBindings) {
    const attr = binding.geo.getAttribute("aCanopyState");
    if (!attr) continue;
    const arr = attr.array;
    let cursor = 0;
    for (const seg of binding.segments) {
      const decoded = getDecodedTrailCanopySamples(seg.trail, ringMeta);
      const pts = seg.pts;
      let prevC = decoded
        ? evaluateTrailVertexCanopyState(decoded, pts[0].origIdx ?? 0, pts[0].x, pts[0].y, pts[0].z, targetInfo.pos)
        : 1.0;
      let hasPrev = false;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        const curC = decoded
          ? evaluateTrailVertexCanopyState(decoded, p.origIdx ?? i, p.x, p.y, p.z, targetInfo.pos)
          : 1.0;
        let tx = 0, tz = 0;
        if (i === 0) {
          tx = pts[1].x - p.x; tz = pts[1].z - p.z;
        } else if (i === pts.length - 1) {
          tx = p.x - pts[i - 1].x; tz = p.z - pts[i - 1].z;
        } else {
          tx = pts[i + 1].x - pts[i - 1].x; tz = pts[i + 1].z - pts[i - 1].z;
          if (Math.hypot(tx, tz) < 0.25) { tx = pts[i + 1].x - p.x; tz = pts[i + 1].z - p.z; }
        }
        if (Math.hypot(tx, tz) < 1e-3) continue;
        if (hasPrev && cursor + 6 <= arr.length) {
          arr[cursor++] = prevC;
          arr[cursor++] = prevC;
          arr[cursor++] = curC;
          arr[cursor++] = prevC;
          arr[cursor++] = curC;
          arr[cursor++] = curC;
        }
        prevC = curC;
        hasPrev = true;
      }
    }
    attr.needsUpdate = true;
  }
}

function updateParkTrailShaderUniforms(sunDirWorld = null, elevationDeg = null) {
  const legendEl = document.getElementById("trail-score-legend");
  const subjEl = document.getElementById("tsl-subject-label");
  const inMapView = state.cameraMode === "orbit" || state.cameraMode === "map2d";
  const targetInfo = getActiveTrailPhotoTargetWorld();

  if (legendEl) {
    legendEl.hidden = !(state.showParkTrails && state.trailColorMode === "photo" && inMapView && targetInfo);
  }
  if (subjEl && targetInfo) {
    subjEl.textContent = `Trails → ${targetInfo.name}`;
  }
  if (!parkTrailCoreMat || !parkTrailCasingMat || !state.terrainPatch) return;

  if (targetInfo) {
    refreshParkTrailCanopyStates(targetInfo);
  }

  const tu = terrainShaderMaterial?.uniforms;
  const mats = [parkTrailCasingMat, parkTrailCoreMat];
  for (const m of mats) {
    const u = m.uniforms;
    if (tu?.uHeightTex?.value) u.uHeightTex.value = tu.uHeightTex.value;
    u.uGridSize.value = state.terrainPatch.grid_size || 700;
    u.uSpanM.value = state.terrainPatch.span_m || 28000;
    u.uMinZ.value = state.terrainPatch.min_elevation_m || 0;
    if (targetInfo) {
      u.uTargetWorld.value.copy(targetInfo.pos);
      if (u.uCrownRim?.value && targetInfo.rimWorlds) {
        for (let k = 0; k < 8; k++) {
          u.uCrownRim.value[k].copy(targetInfo.rimWorlds[k] || targetInfo.pos);
        }
      }
    }
    if (sunDirWorld) u.uSunDirWorld.value.copy(sunDirWorld);
    if (elevationDeg !== null && Number.isFinite(elevationDeg)) u.uSunElDeg.value = elevationDeg;
    u.uFogTopM.value = tu?.uFogTopM?.value ?? 0.0;
    u.uFogStrength.value = tu?.uFogStrength?.value ?? 0.0;
    u.uTrailColorMode.value = state.trailColorMode === "difficulty" ? 1.0 : 0.0;
    u.uTrailLightFilter.value =
      state.trailLightFilter === "alpenglow"
        ? 1.0
        : state.trailLightFilter === "split"
          ? 2.0
          : state.trailLightFilter === "backlit"
            ? 3.0
            : 0.0;
  }

  // Keep the active Spot Inspector's rock-light phase badge synced live while scrubbing time
  if (state.customTripodReport && inspectorCard && !inspectorCard.hidden) {
    const wv = state.customTripodReport.whole_subject_vis;
    const isClear = wv
      ? Boolean(wv.isVisible)
      : Boolean(state.customTripodReport.sightline?.is_visible) &&
        (state.customTripodReport.max_obstruction_above_ray_ft ?? 999) <= 15;
    updateInspectorRockLightBadge(state.customTripodReport, isClear);
  }
}

function computeSubjectRockLightFromPoint(wx, wy, wz, visibleFacets = null, sunOverride = null) {
  const targetInfo = getActiveTrailPhotoTargetWorld();
  if (!targetInfo || !state.terrainPatch || (!parkTrailCoreMat && !sunOverride)) return null;
  const u = parkTrailCoreMat?.uniforms;
  const sunDir = sunOverride?.sunDir || u.uSunDirWorld.value;
  const elDeg = sunOverride?.elDeg !== undefined ? sunOverride.elDeg : u.uSunElDeg.value;
  const tx = targetInfo.pos.x;
  const ty = targetInfo.pos.y;
  const tz = targetInfo.pos.z;
  const eyeY = wy + 2.4;

  const dx = tx - wx;
  const dz = tz - wz;
  const distM = Math.max(10, Math.hypot(dx, dz));
  const sHorizLen = Math.max(1e-5, Math.hypot(sunDir.x, sunDir.z));
  const camFromSubjX = (wx - tx) / distM;
  const camFromSubjZ = (wz - tz) / distM;
  const sunHX = sunDir.x / sHorizLen;
  const sunHZ = sunDir.z / sHorizLen;
  const cosAngle = Math.max(-1, Math.min(1, camFromSubjX * sunHX + camFromSubjZ * sunHZ));
  const angleDeg = Math.round((Math.acos(cosAngle) * 180) / Math.PI);

  // Exact angular alignment of the sun behind the target crest (backlit shadow-cone / sunstar geometry)
  const toSubjX = dx / distM;
  const toSubjZ = dz / distM;
  const cosBehind = Math.max(-1, Math.min(1, toSubjX * sunHX + toSubjZ * sunHZ));
  const azBehindDeg = (Math.acos(cosBehind) * 180) / Math.PI;
  const crestElDeg = (Math.atan2(ty + 6 - eyeY, distM) * 180) / Math.PI;
  const elAboveCrestDeg = elDeg - crestElDeg;
  const isSunBehindCorridor =
    azBehindDeg <= 15 && elAboveCrestDeg >= -3.5 && elAboveCrestDeg <= 12.0 && elDeg >= -1.8 && elDeg <= 18.0;

  if (elDeg < -6.5) {
    return {
      kind: "night",
      litPct: 0,
      shadowPct: 100,
      angleDeg,
      azBehindDeg,
      elAboveCrestDeg,
      isSunBehindCorridor: false,
      label: "Night / Astro Silhouette",
      detail: "Sun below twilight horizon — starlight & lunar relief",
    };
  }
  if (elDeg < -1.5) {
    return {
      kind: "bluehour",
      litPct: 0,
      shadowPct: 100,
      angleDeg,
      azBehindDeg,
      elAboveCrestDeg,
      isSunBehindCorridor: false,
      label: "Blue Hour Twilight",
      detail: "Soft cool ambient light across granite",
    };
  }

  // Sample 17 3D DEM facets on the target massif (summit + 2 concentric rings) to measure
  // true visible lit% vs. shadow% on the rock facets facing the photographer's tripod.
  const sunLen = Math.max(1e-5, Math.hypot(sunDir.x, sunDir.y, sunDir.z));
  const sxDir = sunDir.x / sunLen;
  const syDir = sunDir.y / sunLen;
  const szDir = sunDir.z / sunLen;
  const eps = 24;
  const maxMarch = Math.min((state.terrainPatch.span_m || 28000) * 0.35, 6500);

  let facingWeight = 0;
  let litWeight = 0;

  const probeFacet = (fx, fz, weight) => {
    const fy = sampleLocalTerrainY(fx, -fz);
    const hL = sampleLocalTerrainY(fx - eps, -fz);
    const hR = sampleLocalTerrainY(fx + eps, -fz);
    const hD = sampleLocalTerrainY(fx, -(fz + eps));
    const hU = sampleLocalTerrainY(fx, -(fz - eps));
    let nx = hL - hR;
    let ny = 2 * eps;
    let nz = hU - hD;
    const nLen = Math.max(1e-5, Math.hypot(nx, ny, nz));
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;

    const vx = wx - fx;
    const vy = eyeY - fy;
    const vz = wz - fz;
    const vLen = Math.max(1e-5, Math.hypot(vx, vy, vz));
    const camDot = (nx * vx + ny * vy + nz * vz) / vLen;
    if (camDot <= 0.03) return;

    const w = weight * (0.35 + 0.65 * camDot);
    facingWeight += w;

    const ndotl = nx * sxDir + ny * syDir + nz * szDir;
    if (ndotl <= 0.04) return;

    // Quick 8-step DEM shadow test from this rock facet toward the sun
    let blocked = false;
    for (let step = 1; step <= 8; step++) {
      const md = (step / 8) * maxMarch;
      const mx = fx + sxDir * md;
      const mz = fz + szDir * md;
      const my = fy + 4 + syDir * md - (md * md) / 14698000.0;
      const gy = sampleLocalTerrainY(mx, -mz);
      if (gy > my + 6.0) {
        blocked = true;
        break;
      }
    }
    if (!blocked) {
      litWeight += w * Math.min(1.0, ndotl * 2.2);
    }
  };

  if (Array.isArray(visibleFacets) && visibleFacets.length > 0) {
    // Evaluate lighting strictly on the rock facets that are actually visible from the tripod!
    for (const f of visibleFacets) {
      probeFacet(f.world.x, f.world.z, f.isSummit ? 1.4 : 1.0);
    }
  } else {
    probeFacet(tx, tz, 1.4);
    for (let oct = 0; oct < 8; oct++) {
      const ang = (oct * Math.PI) / 4;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      probeFacet(tx + sa * 110, tz - ca * 110, 1.0);
      probeFacet(tx + sa * 240, tz - ca * 240, 0.85);
    }
  }

  // Blend DEM facet lighting with analytic spherical rock lighting so gentle DEM ridges never read degenerate
  const analyticLit = Math.max(0, Math.min(1, (cosAngle + 1) * 0.5));
  const rawLitRatio = facingWeight > 0.05 ? litWeight / facingWeight : analyticLit;
  const blendedLit = Math.max(0, Math.min(1, rawLitRatio * 0.68 + analyticLit * 0.32));
  const litPct = Math.round(blendedLit * 100);
  const shadowPct = 100 - litPct;
  const isGolden = elDeg >= -1.5 && elDeg <= 14.5;

  if (angleDeg >= 125 || isSunBehindCorridor || litPct <= 22) {
    const sign = elAboveCrestDeg >= 0 ? "+" : "";
    const detail = isSunBehindCorridor
      ? `Sun ${sign}${elAboveCrestDeg.toFixed(1)}° off crest · Sun sets right behind rock (${litPct}% lit / ${shadowPct}% shadow)`
      : `${litPct}% lit / ${shadowPct}% shadow · Backlit rim & dramatic dark silhouette`;
    return {
      kind: "backlit",
      litPct,
      shadowPct,
      angleDeg,
      azBehindDeg,
      elAboveCrestDeg,
      isSunBehindCorridor,
      label: isSunBehindCorridor ? "Backlit Sunstar / Rim" : "Backlit Silhouette",
      detail,
    };
  }
  if (angleDeg <= 44 || litPct >= 72) {
    return {
      kind: "alpenglow",
      litPct,
      shadowPct,
      angleDeg,
      azBehindDeg,
      elAboveCrestDeg,
      isSunBehindCorridor: false,
      label: isGolden ? "Full Alpenglow" : "Front-Lit Rock",
      detail: `${litPct}% lit / ${shadowPct}% shadow · Direct warm light across the visible face`,
    };
  }
  return {
    kind: "split",
    litPct,
    shadowPct,
    angleDeg,
    azBehindDeg,
    elAboveCrestDeg,
    isSunBehindCorridor: false,
    label: isGolden ? "Split Chiaroscuro" : "Side-Relief Split",
    detail: `${litPct}% lit / ${shadowPct}% shadow · Half glowing granite, half deep shadow`,
  };
}

function renderRockLightPhaseSvg(rockLight) {
  if (!rockLight) return "";
  if (rockLight.kind === "alpenglow") {
    return `<svg class="rock-phase-svg" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9" fill="#ff6b35" stroke="#fde68a" stroke-width="1.5"/>
      <circle cx="9.5" cy="9.5" r="3.2" fill="#fed7aa" opacity="0.55"/>
    </svg>`;
  }
  if (rockLight.kind === "split") {
    return `<svg class="rock-phase-svg" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9" fill="#1e293b" stroke="#fbbf24" stroke-width="1.4"/>
      <path d="M12 3 A9 9 0 0 0 12 21 Z" fill="#fbbf24"/>
      <line x1="12" y1="3.5" x2="12" y2="20.5" stroke="#fef3c7" stroke-width="1"/>
    </svg>`;
  }
  if (rockLight.kind === "backlit") {
    return `<svg class="rock-phase-svg" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9" fill="#0f172a" stroke="#e879f9" stroke-width="2"/>
      ${rockLight.isSunBehindCorridor ? '<circle cx="12" cy="3.5" r="2.6" fill="#fde047"/>' : ""}
    </svg>`;
  }
  return `<svg class="rock-phase-svg" viewBox="0 0 24 24" aria-hidden="true">
    <circle cx="12" cy="12" r="9" fill="#1e3a5f" stroke="#38bdf8" stroke-width="1.5"/>
  </svg>`;
}

function updateInspectorRockLightBadge(report, isClear) {
  const row = document.getElementById("inspector-rock-light");
  if (!row) return;
  if (!report || !isClear || !state.terrainPatch) {
    row.hidden = true;
    return;
  }
  const tpWorld = latLonElevToWorld(
    report.tripod_lat,
    report.tripod_lon,
    report.tripod_elevation_m || 0
  );
  const rockLight = computeSubjectRockLightFromPoint(
    tpWorld.x,
    tpWorld.y,
    tpWorld.z,
    report.whole_subject_vis?.visibleFacets || null
  );
  if (!rockLight) {
    row.hidden = true;
    return;
  }
  row.hidden = false;
  row.dataset.lightKind = rockLight.kind;
  row.innerHTML = `
    ${renderRockLightPhaseSvg(rockLight)}
    <div class="rock-light-copy">
      <strong>${escapeHtml(rockLight.label)} · ${rockLight.litPct}% lit / ${rockLight.shadowPct}% shadow</strong>
      <span>${escapeHtml(rockLight.detail)}</span>
    </div>
  `;
}

function evaluateTrailPointPhotoScore(wx, wy, wz) {
  const targetInfo = getActiveTrailPhotoTargetWorld();
  if (!targetInfo || !state.terrainPatch || !parkTrailCoreMat) return null;
  const u = parkTrailCoreMat.uniforms;
  const tx = targetInfo.pos.x;
  const tz = targetInfo.pos.z;
  const eyeY = wy + 2.4;
  const dx = tx - wx;
  const dz = tz - wz;
  const distM = Math.hypot(dx, dz);
  const distMi = (distM / 1609.344).toFixed(1);
  if (distM < 160) {
    return { badge: "● At Subject", subjectName: targetInfo.name, detail: `${Math.round(distM)} m away` };
  }

  // Multi-aspect 3D crown LOS check (summit + facing rim crest) matching the GPU trail shader
  const evalLos = (aimPt, selfClearM) => {
    const adx = aimPt.x - wx;
    const adz = aimPt.z - wz;
    const adM = Math.max(10, Math.hypot(adx, adz));
    const aty = aimPt.y + 8.0;
    const tStart = 0.06;
    const tEnd = Math.max(tStart + 0.05, 1.0 - Math.min(0.22, selfClearM / adM));
    let mObs = -999;
    for (let i = 0; i < 18; i++) {
      const t = tStart + (tEnd - tStart) * (i / 17);
      const sx = wx + adx * t;
      const sz = wz + adz * t;
      const sy = eyeY + (aty - eyeY) * t - (adM * t * adM * (1 - t)) / 14698000.0;
      const gy = sampleLocalTerrainY(sx, -sz);
      mObs = Math.max(mObs, gy - sy);
    }
    return mObs;
  };

  let bestObs = evalLos(targetInfo.pos, 200);
  if (targetInfo.rimWorlds) {
    const cLen0 = Math.max(1e-5, distM);
    const toCamX = (wx - tx) / cLen0;
    const toCamZ = (wz - tz) / cLen0;
    let facingRim = targetInfo.rimWorlds[0];
    let bestDot = -2;
    for (const rim of targetInfo.rimWorlds) {
      const rx = rim.x - tx;
      const rz = rim.z - tz;
      const rl = Math.hypot(rx, rz);
      const d = rl > 1 ? (rx / rl) * toCamX + (rz / rl) * toCamZ : -1;
      if (d > bestDot) {
        bestDot = d;
        facingRim = rim;
      }
    }
    if (facingRim) {
      bestObs = Math.min(bestObs, evalLos(facingRim, 120));
    }
  }
  if (bestObs > 8.0) {
    return {
      badge: "○ No Line of Sight",
      subjectName: targetInfo.name,
      detail: `blocked by ridge (+${Math.round(bestObs * 3.28084)} ft) · ${distMi} mi`,
    };
  }

  const zAsl = wy + (state.terrainPatch.min_elevation_m || 0);
  if (u.uFogStrength.value > 0.2 && zAsl < u.uFogTopM.value - 20.0) {
    return {
      badge: "☁ In Fog Lid",
      subjectName: targetInfo.name,
      detail: `below ${Math.round(u.uFogTopM.value * 3.28084).toLocaleString()} ft fog deck · ${distMi} mi`,
    };
  }

  const rockLight = computeSubjectRockLightFromPoint(wx, wy, wz);
  if (!rockLight) {
    return { badge: "● Clear Photo View", subjectName: targetInfo.name, detail: `${distMi} mi` };
  }
  if (rockLight.kind === "backlit") {
    const badge = rockLight.isSunBehindCorridor ? "✦ BACKLIT SUNSTAR" : "◐ BACKLIT RIM";
    return {
      badge,
      subjectName: targetInfo.name,
      detail: `${rockLight.detail} · ${distMi} mi`,
    };
  }
  if (rockLight.kind === "alpenglow") {
    return {
      badge: "☀ FULL ALPENGLOW",
      subjectName: targetInfo.name,
      detail: `${rockLight.litPct}% lit / ${rockLight.shadowPct}% shadow · ${distMi} mi`,
    };
  }
  if (rockLight.kind === "split") {
    return {
      badge: "◑ SPLIT LIGHT",
      subjectName: targetInfo.name,
      detail: `${rockLight.litPct}% lit / ${rockLight.shadowPct}% shadow · ${distMi} mi`,
    };
  }
  return {
    badge: `● ${rockLight.label}`,
    subjectName: targetInfo.name,
    detail: `${rockLight.detail} · ${distMi} mi`,
  };
}

function buildParkTrailsAndQuietPins() {
  disposeObjectTree(parkTrailsGroup);
  disposeObjectTree(quietPinsGroup);
  disposeObjectTree(recommendedTrailGroup);
  state.selectedRecTrailId = null;
  quietPinMeshes = [];
  quietPinEntries = [];
  renderedTrailIndex = [];
  parkTrailCanopyBindings = [];
  lastParkTrailCanopyTargetKey = "";

  const data = state.parkExplorerData;
  const patch = state.terrainPatch;
  if (!data || !patch) return;

  ensureParkTrailMaterials();

  // 1. Drape real OSM / recreation.db trails at sub-meter (< 1 m) surface precision (2 GPU draw calls!)
  const trails = data.trails || [];
  const spanM = patch.span_m || 28000;
  const halfSpan = spanM * 0.492;
  const casingHalfW = Math.max(5.5, Math.min(11.0, spanM * 0.00030));
  const coreHalfW = Math.max(3.5, Math.min(7.2, spanM * 0.00019));
  const maxStepM = Math.max(8.0, Math.min(16.0, spanM / Math.max(1, (state.terrainMeshSegs || 767) * 2.5)));
  const ringMeta = data.canopy_ring_meta || null;
  const activeTarget = getActiveTrailPhotoTargetWorld();

  const casingPos = [];
  const casingCtr = [];
  const casingDiff = [];
  const casingCanopy = [];
  const casingDist = [];
  const corePos = [];
  const coreCtr = [];
  const coreDiff = [];
  const coreCanopy = [];
  const coreDist = [];
  const ribbonSegments = [];
  const labelCandidates = [];

  for (const trail of trails) {
    const coords = trail.coords || [];
    if (coords.length < 2) continue;

    // Convert to world XZ & preserve original coordinate index for pre-baked canopy horizon lookup
    const rawPts = [];
    for (let ci = 0; ci < coords.length; ci++) {
      const c = coords[ci];
      const wPos = latLonElevToWorld(c[0], c[1], 0);
      if (Math.abs(wPos.x) > halfSpan || Math.abs(wPos.z) > halfSpan) continue;
      rawPts.push({ x: wPos.x, y: wPos.y, z: wPos.z, origIdx: ci });
    }
    if (rawPts.length < 2) continue;

    const densePts = densifyPolylineOnTerrain(rawPts, maxStepM, 48);
    if (densePts.length < 2) continue;

    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const dp of densePts) {
      if (dp.x < minX) minX = dp.x;
      if (dp.x > maxX) maxX = dp.x;
      if (dp.z < minZ) minZ = dp.z;
      if (dp.z > maxZ) maxZ = dp.z;
    }

    renderedTrailIndex.push({ trail, pts: densePts, minX, maxX, minZ, maxZ });
    ribbonSegments.push({ trail, pts: densePts });

    const decodedCanopy = getDecodedTrailCanopySamples(trail, ringMeta);
    const canopyStates =
      decodedCanopy && activeTarget
        ? densePts.map((dp, idx) =>
            evaluateTrailVertexCanopyState(decodedCanopy, dp.origIdx ?? idx, dp.x, dp.y, dp.z, activeTarget.pos)
          )
        : null;

    const diff = String(trail.difficulty || "Moderate").toLowerCase();
    const diffCode = diff.includes("easy") ? 0.0 : diff.includes("hard") ? 2.0 : 1.0;
    // Sub-meter lift (0.45 m casing / 0.75 m core) paired with polygonOffset guarantees zero floating & zero z-fighting
    appendTerrainRibbon(casingPos, casingCtr, casingDiff, densePts, casingHalfW, 0.45, diffCode, casingCanopy, casingDist, canopyStates);
    appendTerrainRibbon(corePos, coreCtr, coreDiff, densePts, coreHalfW, 0.75, diffCode, coreCanopy, coreDist, canopyStates);

    const nm = String(trail.name || "").trim();
    if (
      nm &&
      !nm.toLowerCase().includes("connector") &&
      !nm.startsWith("Mapped ") &&
      (trail.distance_miles || 0) >= 0.35
    ) {
      const mid = densePts[Math.floor(densePts.length / 2)];
      labelCandidates.push({
        trail,
        name: nm,
        mid,
        distFromCenter: Math.hypot(mid.x, mid.z),
        miles: Number(trail.distance_miles || 0),
        diff,
      });
    }
  }

  const addScoredRibbon = (posArr, ctrArr, diffArr, canopyArr, distArr, mat, renderOrder) => {
    if (posArr.length < 9) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(posArr, 3));
    geo.setAttribute("aCenter", new THREE.Float32BufferAttribute(ctrArr, 3));
    geo.setAttribute("aDiffCode", new THREE.Float32BufferAttribute(diffArr, 1));
    geo.setAttribute("aCanopyState", new THREE.Float32BufferAttribute(canopyArr, 1));
    geo.setAttribute("aTrailDist", new THREE.Float32BufferAttribute(distArr, 1));
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    mesh.renderOrder = renderOrder;
    parkTrailsGroup.add(mesh);
    parkTrailCanopyBindings.push({ geo, segments: ribbonSegments });
  };

  addScoredRibbon(casingPos, casingCtr, casingDiff, casingCanopy, casingDist, parkTrailCasingMat, 1);
  addScoredRibbon(corePos, coreCtr, coreDiff, coreCanopy, coreDist, parkTrailCoreMat, 2);
  if (activeTarget) {
    lastParkTrailCanopyTargetKey = `${activeTarget.pos.x.toFixed(1)}:${activeTarget.pos.y.toFixed(1)}:${activeTarget.pos.z.toFixed(1)}`;
  }

  // Place clean, non-overlapping trail name badges for the most prominent named trails in view
  labelCandidates.sort((a, b) => (a.distFromCenter * 0.0004 - a.miles) - (b.distFromCenter * 0.0004 - b.miles));
  const placedLabels = [];
  const minLabelDist = Math.max(1150, spanM * 0.055);
  for (const cand of labelCandidates) {
    if (placedLabels.length >= 14) break;
    const tooClose = placedLabels.some(
      (p) => Math.hypot(p.x - cand.mid.x, p.z - cand.mid.z) < minLabelDist || p.name === cand.name
    );
    if (tooClose) continue;
    placedLabels.push({ x: cand.mid.x, z: cand.mid.z, name: cand.name });
    const borderCol = cand.diff.includes("easy")
      ? "#34d399"
      : cand.diff.includes("hard")
        ? "#fb923c"
        : "#38bdf8";
    const shortLabel = cand.name.length > 28 ? `${cand.name.slice(0, 26)}…` : cand.name;
    const sprite = makeTextSprite(shortLabel, "rgba(10, 17, 32, 0.9)", borderCol, "#f1f5f9", {
      restPxHeight: 22,
      hoverPxHeight: 46,
    });
    sprite.position.set(cand.mid.x, cand.mid.y + 88, cand.mid.z);
    parkTrailsGroup.add(sprite);
  }

  parkTrailsGroup.visible = state.showParkTrails && (state.cameraMode === "orbit" || state.cameraMode === "map2d");
  updateParkTrailShaderUniforms();

  // 2. Render dynamic Glowing Ideal-Light Pins for safe, reachable viewpoints
  const viewpoints = data.viewpoints || [];
  for (const vp of viewpoints) {
    const wPos = latLonElevToWorld(vp.lat, vp.lon, vp.elev_m || 0);
    if (Math.abs(wPos.x) > halfSpan || Math.abs(wPos.z) > halfSpan) continue;
    const groundY = sampleLocalTerrainY(wPos.x, -wPos.z);
    const isQuiet = vp.crowd_tier === "quiet_gem";
    const isFogged = vp.fog_status === "in_fog";
    const pinColor = isFogged ? 0x94a3b8 : isQuiet ? 0x10b981 : vp.crowd_tier === "low_crowd" ? 0x38bdf8 : 0xf59e0b;

    const beaconGeo = new THREE.SphereGeometry(52, 16, 12);
    const beaconMat = new THREE.MeshStandardMaterial({
      color: pinColor,
      emissive: pinColor,
      emissiveIntensity: isFogged ? 0.15 : 0.85,
      roughness: 0.35,
      metalness: 0.1,
    });
    const beaconMesh = new THREE.Mesh(beaconGeo, beaconMat);
    beaconMesh.position.set(wPos.x, groundY + 88, wPos.z);
    beaconMesh.userData = { quietVp: vp };
    quietPinsGroup.add(beaconMesh);
    quietPinMeshes.push(beaconMesh);

    // Vertical stem down to terrain surface
    const stemGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(wPos.x, groundY + 8, wPos.z),
      new THREE.Vector3(wPos.x, groundY + 82, wPos.z),
    ]);
    const stemMat = new THREE.LineBasicMaterial({ color: pinColor, transparent: true, opacity: 0.75 });
    quietPinsGroup.add(new THREE.Line(stemGeo, stemMat));

    // Glowing ground ring halo (pulses brighter as scrubbed time enters ideal light window!)
    const haloGeo = new THREE.RingGeometry(64, 126, 28);
    const haloMat = new THREE.MeshBasicMaterial({
      color: pinColor,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    const haloMesh = new THREE.Mesh(haloGeo, haloMat);
    haloMesh.rotation.x = -Math.PI * 0.5;
    haloMesh.position.set(wPos.x, groundY + 14, wPos.z);
    haloMesh.userData = { quietVp: vp };
    quietPinsGroup.add(haloMesh);
    quietPinMeshes.push(haloMesh);

    quietPinEntries.push({ beaconMesh, haloMesh, vp });
  }
  quietPinsGroup.visible = state.showQuietPins && (state.cameraMode === "orbit" || state.cameraMode === "map2d");
  recommendedTrailGroup.visible = state.cameraMode === "orbit" || state.cameraMode === "map2d";
  updateQuietPinGlowForTime(state.currentMinutes);
  recomputeAndRenderRecommendedTrails();
  wakeRenderLoop(true);
}

// ============================================================================
// Lighting-Aware Trail Recommendation Engine (Synced with 3D Massif & Filters)
// ============================================================================
function sunDirWorldFromAngles(azimuthDeg, elevationDeg) {
  const azRad = (azimuthDeg * Math.PI) / 180;
  const elRad = (elevationDeg * Math.PI) / 180;
  return new THREE.Vector3(
    Math.sin(azRad) * Math.cos(elRad),
    Math.sin(elRad),
    -Math.cos(azRad) * Math.cos(elRad)
  ).normalize();
}

function findSolarPhaseReferenceMinutes(isSunrise) {
  const track = state.shootReport?.daily_solar_track;
  let goldenMin = isSunrise ? 6 * 60 + 20 : 18 * 60 + 30;
  let horizonMin = isSunrise ? 6 * 60 : 19 * 60;

  if (Array.isArray(track) && track.length >= 6) {
    const startM = isSunrise ? 4 * 60 : 14 * 60;
    const endM = isSunrise ? 11 * 60 : 22 * 60;
    let bestGoldErr = Infinity;
    let bestHorErr = Infinity;
    for (let m = startM; m <= endM; m += 3) {
      const { elevationDeg } = getSolarAnglesAtMinutes(m);
      const gErr = Math.abs(elevationDeg - 3.6);
      if (gErr < bestGoldErr) {
        bestGoldErr = gErr;
        goldenMin = m;
      }
      const hErr = Math.abs(elevationDeg - 0.0);
      if (hErr < bestHorErr) {
        bestHorErr = hErr;
        horizonMin = m;
      }
    }
  } else {
    const win = state.shootReport?.golden_hour_windows?.find((w) =>
      w.phase.toLowerCase().includes(isSunrise ? "sunrise" : "sunset")
    );
    if (win?.peak_time_local) {
      goldenMin = parseHHMMToMinutes(win.peak_time_local);
      horizonMin = isSunrise ? goldenMin - 18 : goldenMin + 18;
    }
  }
  return { goldenMin, horizonMin };
}

function formatMinutes12h(totalMinutes) {
  const mNorm = ((Math.round(totalMinutes) % 1440) + 1440) % 1440;
  const h24 = Math.floor(mNorm / 60);
  const mm = mNorm % 60;
  const ampm = h24 >= 12 ? "PM" : "AM";
  const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
  return `${h12}:${String(mm).padStart(2, "0")} ${ampm}`;
}

function computeLightingTrailRecommendations() {
  const lm = state.shootReport?.target_landmark;
  const patch = state.terrainPatch;
  const targetInfo = getActiveTrailPhotoTargetWorld();
  if (!lm || !patch || !targetInfo || renderedTrailIndex.length === 0) {
    return [];
  }

  const isSunrise = Boolean(document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active"));
  const { goldenMin, horizonMin } = findSolarPhaseReferenceMinutes(isSunrise);
  const baseAngles = getSolarAnglesAtMinutes(goldenMin);
  const baseSunDir = sunDirWorldFromAngles(baseAngles.azimuthDeg, baseAngles.elevationDeg);
  const baseSunHLen = Math.max(1e-5, Math.hypot(baseSunDir.x, baseSunDir.z));
  const baseSunHX = baseSunDir.x / baseSunHLen;
  const baseSunHZ = baseSunDir.z / baseSunHLen;

  const tx = targetInfo.pos.x;
  const tz = targetInfo.pos.z;
  const rimWorlds = targetInfo.rimWorlds || [targetInfo.pos];
  const minZ = patch.min_elevation_m ?? 0;

  // Quick 14-step multi-aspect crown LOS check matching our 3D shader
  const quickClearLos = (px, py, pz) => {
    const eyeY = py + 2.4;
    const dx = tx - px;
    const dz = tz - pz;
    const distM = Math.hypot(dx, dz);
    if (distM < 220 || distM > 16500) return false;

    const evalPt = (aimPt, selfClearM) => {
      const adx = aimPt.x - px;
      const adz = aimPt.z - pz;
      const adM = Math.max(10, Math.hypot(adx, adz));
      const aty = aimPt.y + 8.0;
      const tStart = 0.06;
      const tEnd = Math.max(tStart + 0.05, 1.0 - Math.min(0.22, selfClearM / adM));
      for (let i = 0; i < 14; i++) {
        const t = tStart + (tEnd - tStart) * (i / 13);
        const sx = px + adx * t;
        const sz = pz + adz * t;
        const sy = eyeY + (aty - eyeY) * t - (adM * t * adM * (1 - t)) / 14698000.0;
        const gy = sampleLocalTerrainY(sx, -sz);
        if (gy - sy > 8.5) return false;
      }
      return true;
    };

    if (evalPt(targetInfo.pos, 200)) return true;
    const toCamX = (px - tx) / distM;
    const toCamZ = (pz - tz) / distM;
    let facingRim = rimWorlds[0];
    let bestDot = -2;
    for (const rim of rimWorlds) {
      const rx = rim.x - tx;
      const rz = rim.z - tz;
      const rl = Math.hypot(rx, rz);
      const d = rl > 1 ? (rx / rl) * toCamX + (rz / rl) * toCamZ : -1;
      if (d > bestDot) {
        bestDot = d;
        facingRim = rim;
      }
    }
    return facingRim ? evalPt(facingRim, 120) : false;
  };

  // Pass 1: Broad fast scan across all named real trails in renderedTrailIndex
  const bestByTrailStyle = new Map();
  for (const item of renderedTrailIndex) {
    const rawName = String(item.trail?.name || "").trim();
    if (
      !rawName ||
      rawName.toLowerCase().includes("connector") ||
      rawName.startsWith("Mapped ") ||
      rawName.toLowerCase() === "unnamed trail"
    ) {
      continue;
    }
    const pts = item.pts || [];
    if (pts.length < 2) continue;

    const sampleStride = Math.max(1, Math.floor(pts.length / 9));
    for (let idx = 0; idx < pts.length; idx += sampleStride) {
      const p = pts[idx];
      const dx = p.x - tx;
      const dz = p.z - tz;
      const distM = Math.hypot(dx, dz);
      if (distM < 240 || distM > 15500) continue;
      if (!quickClearLos(p.x, p.y, p.z)) continue;

      const cosLight = (dx / distM) * baseSunHX + (dz / distM) * baseSunHZ;
      const angleDeg = (Math.acos(Math.max(-1, Math.min(1, cosLight))) * 180) / Math.PI;
      const prelimStyle = angleDeg <= 45 ? "alpenglow" : angleDeg >= 122 ? "backlit" : "split";

      // Ideal framing sweet spot (0.5..5.5 mi) + elevation prominence
      const distMi = distM / 1609.344;
      const distScore = distMi >= 0.45 && distMi <= 5.5 ? 1.0 : Math.max(0.25, 1.0 - Math.abs(distMi - 2.5) * 0.12);
      const sunstarAlign = prelimStyle === "backlit" ? Math.max(0, -cosLight) * 1.35 : 0;
      const prelimScore = distScore * 45 + (p.y / 2000) * 18 + sunstarAlign * 22;

      const key = `${rawName.toLowerCase()}::${prelimStyle}`;
      const existing = bestByTrailStyle.get(key);
      if (!existing || prelimScore > existing.prelimScore) {
        bestByTrailStyle.set(key, {
          item,
          pt: p,
          ptIdx: idx,
          trailName: rawName,
          prelimStyle,
          prelimScore,
          distM,
        });
      }
    }
  }

  // Keep a balanced pool across all 3 lighting styles for exact whole-subject 3D massif scoring
  const allPrelim = Array.from(bestByTrailStyle.values()).sort((a, b) => b.prelimScore - a.prelimScore);
  const pool = [];
  const seenKeys = new Set();
  for (const style of ["alpenglow", "split", "backlit"]) {
    let added = 0;
    for (const c of allPrelim) {
      if (c.prelimStyle === style && added < 9) {
        const k = `${c.trailName.toLowerCase()}::${c.prelimStyle}`;
        if (!seenKeys.has(k)) {
          seenKeys.add(k);
          pool.push(c);
          added++;
        }
      }
    }
  }

  const tu = terrainShaderMaterial?.uniforms;
  const fogStrength = tu?.uFogStrength?.value ?? 0;
  const fogTopM = tu?.uFogTopM?.value ?? 0;
  const knownVps = state.parkExplorerData?.viewpoints || [];
  const results = [];

  for (const cand of pool) {
    const ptVec = new THREE.Vector3(cand.pt.x, cand.pt.y, cand.pt.z);
    const wholeVis = analyzeWholeSubjectVisibility(ptVec, lm);
    if (!wholeVis || !wholeVis.isVisible || wholeVis.visiblePct < 16) continue;

    // Pinpoint exact peak light minute for this specific vantage & lighting style
    let peakMin = goldenMin;
    let peakRockLight = computeSubjectRockLightFromPoint(
      cand.pt.x,
      cand.pt.y,
      cand.pt.z,
      wholeVis.visibleFacets,
      { sunDir: baseSunDir, elDeg: baseAngles.elevationDeg }
    );
    if (!peakRockLight) continue;

    if (cand.prelimStyle === "backlit" || peakRockLight.kind === "backlit") {
      // Search around golden hour for the exact minute the sun sits +1.4° above the rock crest (sunstar!)
      let bestSunstarErr = Infinity;
      for (let off = -24; off <= 16; off += 4) {
        const testM = goldenMin + off;
        const angs = getSolarAnglesAtMinutes(testM);
        if (angs.elevationDeg < -1.0 || angs.elevationDeg > 16.0) continue;
        const sDir = sunDirWorldFromAngles(angs.azimuthDeg, angs.elevationDeg);
        const rl = computeSubjectRockLightFromPoint(
          cand.pt.x,
          cand.pt.y,
          cand.pt.z,
          wholeVis.visibleFacets,
          { sunDir: sDir, elDeg: angs.elevationDeg }
        );
        if (!rl) continue;
        const err = Math.abs(rl.elAboveCrestDeg - 1.4) + rl.azBehindDeg * 0.08;
        if (err < bestSunstarErr) {
          bestSunstarErr = err;
          peakMin = testM;
          peakRockLight = rl;
        }
      }
    } else {
      // Check goldenMin - 8 and goldenMin + 8 to maximize direct sunlit golden-hour warmth
      let bestWarmScore = -Infinity;
      for (const off of [-8, 0, 8]) {
        const testM = goldenMin + off;
        const angs = getSolarAnglesAtMinutes(testM);
        if (angs.elevationDeg < 0.2 || angs.elevationDeg > 14.0) continue;
        const sDir = sunDirWorldFromAngles(angs.azimuthDeg, angs.elevationDeg);
        const rl = computeSubjectRockLightFromPoint(
          cand.pt.x,
          cand.pt.y,
          cand.pt.z,
          wholeVis.visibleFacets,
          { sunDir: sDir, elDeg: angs.elevationDeg }
        );
        if (!rl) continue;
        const warmth = Math.max(0, 1.0 - Math.abs(angs.elevationDeg - 3.0) / 10.0);
        const targetLit = rl.kind === "split" ? 1.0 - Math.abs(rl.litPct - 50) / 55 : rl.litPct / 100;
        const s = targetLit * 0.65 + warmth * 0.35;
        if (s > bestWarmScore) {
          bestWarmScore = s;
          peakMin = testM;
          peakRockLight = rl;
        }
      }
    }

    // Measure real 3D hike distance & gain along this trail segment up to the sweet spot
    const pts = cand.item.pts;
    let segDistM = 0;
    let segGainM = 0;
    for (let i = 1; i <= cand.ptIdx; i++) {
      segDistM += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z);
      const dy = pts[i].y - pts[i - 1].y;
      if (dy > 0) segGainM += dy;
    }
    const trailTotalMi = Number(cand.item.trail.distance_miles || 0);
    const segMi = segDistM / 1609.344;
    const hikeOneWayMi = Number(
      Math.max(0.25, Math.min(14.0, segMi >= 0.22 ? segMi : trailTotalMi > 0.25 ? trailTotalMi * 0.55 : 0.9)).toFixed(1)
    );
    const gainFt = Math.max(
      40,
      Math.round(segGainM > 15 ? segGainM * 3.28084 : hikeOneWayMi * 240)
    );
    // Tobler-inspired hike duration (minutes one-way) + 15-min tripod setup buffer
    const hikeMinutes = Math.max(12, Math.round(hikeOneWayMi * 22 + gainFt / 32));
    const leaveMin = peakMin - hikeMinutes - 15;
    const headlampTag = !isSunrise && peakMin + hikeMinutes > horizonMin + 15
      ? "Headlamp return"
      : isSunrise && leaveMin < horizonMin - 15
        ? "Headlamp start"
        : null;

    const { lat, lon } = worldToLatLonElev(ptVec);
    const elevM = minZ + cand.pt.y;
    const elevFt = Math.round(elevM * 3.28084);

    // Match crowd tier from nearest park explorer viewpoint or infer from distance/difficulty
    let crowdTier = "low_crowd";
    let matchedDist = 1100;
    for (const vp of knownVps) {
      const vpW = latLonElevToWorld(vp.lat, vp.lon, vp.elev_m || 0);
      const d = Math.hypot(vpW.x - cand.pt.x, vpW.z - cand.pt.z);
      if (d < matchedDist) {
        matchedDist = d;
        crowdTier = vp.crowd_tier || "low_crowd";
      }
    }
    if (matchedDist >= 1100) {
      const diffLower = String(cand.item.trail.difficulty || "").toLowerCase();
      if (hikeOneWayMi >= 2.8 || diffLower.includes("hard")) crowdTier = "quiet_gem";
      else if (hikeOneWayMi < 0.8 && diffLower.includes("easy")) crowdTier = "iconic";
      else crowdTier = "low_crowd";
    }

    // Fog-lid clearance check
    let fogStatus = "clear";
    if (fogStrength > 0.2 && fogTopM > minZ + 30) {
      if (elevM < fogTopM - 15) fogStatus = "in_fog";
      else if (elevM > fogTopM + 35) fogStatus = "above_fog";
    }

    // Composite Photography Recommendation Score (0..100)
    const distMi = Number((cand.distM / 1609.344).toFixed(1));
    const distScore = distMi >= 0.45 && distMi <= 5.5 ? 100 : Math.max(40, 100 - Math.abs(distMi - 2.5) * 11);
    const lightDramaScore =
      peakRockLight.kind === "backlit"
        ? peakRockLight.isSunBehindCorridor
          ? 98
          : 80
        : peakRockLight.kind === "split"
          ? Math.max(68, 96 - Math.abs(peakRockLight.litPct - 50) * 0.7)
          : Math.max(66, Math.min(96, peakRockLight.litPct * 1.05));
    const fogAdj = fogStatus === "above_fog" ? 8 : fogStatus === "in_fog" ? -34 : 0;
    const quietAdj = crowdTier === "quiet_gem" ? 7 : crowdTier === "low_crowd" ? 3 : 0;
    const totalScore = Math.max(
      18,
      Math.min(
        99,
        Math.round(wholeVis.visiblePct * 0.42 + lightDramaScore * 0.36 + distScore * 0.14 + fogAdj + quietAdj)
      )
    );

    results.push({
      id: `${cand.trailName.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_${peakRockLight.kind}_${Math.round(cand.pt.x)}`,
      trailName: cand.trailName,
      difficulty: cand.item.trail.difficulty || "Moderate",
      lightKind: peakRockLight.kind, // "alpenglow" | "split" | "backlit"
      rockLight: peakRockLight,
      wholeVis,
      lat,
      lon,
      elevM,
      elevFt,
      worldPt: ptVec,
      trailPts: pts,
      vantageIdx: cand.ptIdx,
      distToSubjectMi: distMi,
      hikeOneWayMi,
      gainFt,
      hikeMinutes,
      peakMin,
      leaveMin,
      headlampTag,
      crowdTier,
      fogStatus,
      score: totalScore,
      isSunrise,
      subjectName: lm.name,
    });
  }

  // Deduplicate exact trailName + lightKind keeping highest score
  const dedup = new Map();
  for (const r of results) {
    const k = `${r.trailName.toLowerCase()}::${r.lightKind}`;
    const prev = dedup.get(k);
    if (!prev || r.score > prev.score) dedup.set(k, r);
  }
  return Array.from(dedup.values()).sort((a, b) => b.score - a.score);
}

function highlightRecommendedTrailIn3D(rec) {
  disposeObjectTree(recommendedTrailGroup);
  if (!rec || !rec.trailPts || rec.trailPts.length < 2) return;

  const colorHex =
    rec.lightKind === "alpenglow"
      ? 0xff6b35
      : rec.lightKind === "backlit"
        ? 0xe879f9
        : 0xfbbf24;

  // Trace the trail segment up to the sweet-spot vantage draped at < 1 m precision onto rendered terrain triangles
  const sliceEnd = Math.max(2, Math.min(rec.trailPts.length, rec.vantageIdx + 1));
  const densePts = densifyPolylineOnTerrain(rec.trailPts.slice(0, sliceEnd), 3.5, 64);
  if (densePts.length >= 2) {
    const casing = buildDrapedTrailRibbonMesh(densePts, 8.2, 0.72, 0x06101f, 0.85, 4);
    if (casing) recommendedTrailGroup.add(casing);
    const ribbon = buildDrapedTrailRibbonMesh(densePts, 5.4, 1.05, colorHex, 0.96, 5);
    if (ribbon) recommendedTrailGroup.add(ribbon);

    // Trailhead / start marker pill anchored to exact terrain surface
    const startPt = densePts[0];
    const startSprite = makeTextSprite(
      `🥾 ${rec.trailName} (Leave ${formatMinutes12h(rec.leaveMin)})`,
      "#0f172a",
      rec.lightKind === "alpenglow" ? "#ff6b35" : rec.lightKind === "backlit" ? "#e879f9" : "#fbbf24",
      "#ffffff",
      { restPxHeight: 28, hoverPxHeight: 54 }
    );
    startSprite.position.set(startPt.x, startPt.y + 110, startPt.z);
    recommendedTrailGroup.add(startSprite);
  }
  recommendedTrailGroup.visible = state.cameraMode === "orbit" || state.cameraMode === "map2d";
}

function selectRecommendedTrail(rec, enterTripod = false) {
  if (!rec || !state.terrainPatch) return;
  state.selectedRecTrailId = rec.id;

  document.querySelectorAll("#recommended-trails-list .rec-trail-card").forEach((el) => {
    el.classList.toggle("is-active", el.dataset.recId === rec.id);
  });

  // 1. Auto-scrub the 24-hour clock to this hike's exact peak light minute!
  state.currentMinutes = rec.peakMin;
  if (timeScrubber) {
    timeScrubber.value = String(Math.round(rec.peakMin));
    syncSliderValue(timeScrubber);
  }

  // 2. Highlight the hike path in 3D
  highlightRecommendedTrailIn3D(rec);

  // 3. Drop the custom tripod pin, paint the 3D whole-subject outline ray-cast fan & open Inspector
  state.lastClickedSpot = {
    lat: rec.lat,
    lon: rec.lon,
    elevM: rec.elevM,
    label: `${rec.trailName} (${rec.rockLight.label})`,
  };
  const reqId = ++tripodRequestSeq;
  const instantReport = buildInstantClientTripodReport(rec.lat, rec.lon, rec.elevM);
  if (instantReport) {
    instantReport.whole_subject_vis = rec.wholeVis;
    state.customTripodReport = instantReport;
    renderCustomTripodPinAndCrossSection(instantReport);
  }
  inspectSpotLightAt(rec.lat, rec.lon, reqId, `${rec.trailName} · ${rec.rockLight.label}`);

  // 4. Jump into Tripod Viewfinder or smoothly frame the trail vantage + lit subject on the 3D map
  if (enterTripod) {
    previewQuietViewpointInTripod({
      lat: rec.lat,
      lon: rec.lon,
      elev_m: rec.elevM,
      name: rec.trailName,
    });
    return;
  }

  const lm = state.shootReport?.target_landmark;
  if (lm) {
    const subjWorld = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
    const midX = rec.worldPt.x * 0.65 + subjWorld.x * 0.35;
    const midZ = rec.worldPt.z * 0.65 + subjWorld.z * 0.35;
    const midY = rec.worldPt.y * 0.55 + subjWorld.y * 0.45;
    if (state.cameraMode === "map2d") {
      controls.target.set(midX, midY, midZ);
      camera.position.set(midX, camera.position.y, midZ + 180);
      controls.update();
    } else if (state.cameraMode === "orbit") {
      // Position camera slightly behind & above the trail vantage looking across toward the lit rock!
      const dx = rec.worldPt.x - subjWorld.x;
      const dz = rec.worldPt.z - subjWorld.z;
      const dLen = Math.max(100, Math.hypot(dx, dz));
      const backDist = Math.max(1150, Math.min(2800, dLen * 0.72));
      controls.target.set(midX, midY + 60, midZ);
      camera.position.set(
        rec.worldPt.x + (dx / dLen) * backDist,
        Math.max(rec.worldPt.y, subjWorld.y) + backDist * 0.52,
        rec.worldPt.z + (dz / dLen) * backDist
      );
      controls.update();
    }
  }
  updateSunRaysAndShader();
  wakeRenderLoop(true);
}

function setTrailLightFilter(nextFilter) {
  state.trailLightFilter = nextFilter || "all";
  document.querySelectorAll("[data-light-filter]").forEach((b) => {
    b.setAttribute("aria-pressed", String((b.dataset.lightFilter || "all") === state.trailLightFilter));
  });
  updateParkTrailShaderUniforms();
  renderRecommendedTrailsList();
  wakeRenderLoop(true);
}

function recomputeAndRenderRecommendedTrails() {
  state.recommendedTrails = computeLightingTrailRecommendations();
  renderRecommendedTrailsList();
}

function renderRecommendedTrailsList() {
  const listEl = document.getElementById("recommended-trails-list");
  const countEl = document.getElementById("tab-trails-count");
  const statusEl = document.getElementById("quiet-status-line");
  if (!listEl) return;

  const allRecs = state.recommendedTrails || [];
  const filter = state.trailLightFilter || "all";
  const crowd = state.crowdFilter || "all";
  const maxMi = Number(state.quietMaxMiles || 14);

  let filtered = allRecs.filter((r) => {
    if (filter !== "all" && r.lightKind !== filter) return false;
    if (r.hikeOneWayMi > maxMi + 0.05) return false;
    if (crowd === "quiet_gem" && r.crowdTier !== "quiet_gem") return false;
    if (crowd === "low_crowd" && r.crowdTier === "iconic") return false;
    return true;
  });

  // Relax crowd filter gracefully if strict Quiet Gem returns 0 for a short/specific lighting filter
  let relaxedNote = "";
  if (filtered.length === 0 && crowd !== "all") {
    filtered = allRecs.filter((r) => {
      if (filter !== "all" && r.lightKind !== filter) return false;
      if (r.hikeOneWayMi > maxMi + 0.05) return false;
      return true;
    });
    if (filtered.length > 0) relaxedNote = " · showing all crowd tiers";
  }

  // When showing "All" lighting styles, ensure the #1 trail for each style is surfaced near the top
  let displayList = filtered;
  if (filter === "all" && filtered.length > 3) {
    const picked = [];
    const pickedIds = new Set();
    for (const style of ["alpenglow", "split", "backlit"]) {
      const top = filtered.find((r) => r.lightKind === style && !pickedIds.has(r.id));
      if (top) {
        picked.push(top);
        pickedIds.add(top.id);
      }
    }
    for (const r of filtered) {
      if (!pickedIds.has(r.id) && picked.length < 10) {
        picked.push(r);
        pickedIds.add(r.id);
      }
    }
    displayList = picked;
  } else {
    displayList = filtered.slice(0, 10);
  }

  if (countEl) {
    countEl.textContent = displayList.length > 0 ? String(displayList.length) : "";
    countEl.hidden = displayList.length === 0;
  }
  if (statusEl && renderedTrailIndex.length > 0) {
    const subjName = state.shootReport?.target_landmark?.name || "subject";
    const styleTxt =
      filter === "alpenglow"
        ? "Alpenglow"
        : filter === "split"
          ? "Split-Light"
          : filter === "backlit"
            ? "Backlit"
            : "all lighting";
    statusEl.textContent = `${displayList.length} recommended ${styleTxt} trails framing ${subjName}${relaxedNote}`;
  }

  if (displayList.length === 0) {
    const hint =
      renderedTrailIndex.length === 0
        ? "Loading mapped park trails…"
        : `No mapped trails matched this filter within ≤ ${maxMi} mi. Try raising max hike distance or switching lighting to "All".`;
    listEl.innerHTML = `<p class="empty-hint">${escapeHtml(hint)}</p>`;
    return;
  }

  listEl.innerHTML = "";
  for (const rec of displayList) {
    const card = document.createElement("article");
    card.className = `rec-trail-card is-${rec.lightKind}`;
    if (rec.id === state.selectedRecTrailId) card.classList.add("is-active");
    if (rec.fogStatus === "in_fog") card.classList.add("is-in-fog");
    card.dataset.recId = rec.id;

    const styleBadge =
      rec.lightKind === "alpenglow"
        ? `☀ Alpenglow · ${rec.rockLight.litPct}% lit`
        : rec.lightKind === "backlit"
          ? rec.rockLight.isSunBehindCorridor
            ? `✦ Backlit Sunstar`
            : `◐ Backlit Rim`
          : `◑ Split ${rec.rockLight.litPct}/${rec.rockLight.shadowPct}`;

    const tierLabel =
      rec.crowdTier === "quiet_gem" ? "Quiet Gem" : rec.crowdTier === "low_crowd" ? "Low-Crowd" : "Iconic";
    const tierCls =
      rec.crowdTier === "quiet_gem" ? "ql-badge-quiet" : rec.crowdTier === "iconic" ? "ql-badge-iconic" : "";
    const fogBadge =
      rec.fogStatus === "above_fog"
        ? `<span class="ql-badge ql-badge-fog-above">Above Fog</span>`
        : rec.fogStatus === "in_fog"
          ? `<span class="ql-badge ql-badge-fog-in">In Fog</span>`
          : "";
    const headlampBadge = rec.headlampTag
      ? `<span class="ql-badge rec-badge-headlamp">🔦 ${escapeHtml(rec.headlampTag)}</span>`
      : "";

    card.innerHTML = `
      <header class="rec-card-head">
        <div class="rec-title-wrap">
          <h4 class="rec-card-title">${escapeHtml(rec.trailName)}</h4>
          <span class="rec-face-sub">${escapeHtml(rec.wholeVis.faceLabel)} · <strong>${rec.wholeVis.visiblePct}%</strong> of ${escapeHtml(rec.subjectName)} visible</span>
        </div>
        <span class="rec-score-pill is-${rec.lightKind}">${rec.score}</span>
      </header>
      <div class="rec-badges-row">
        <span class="rec-style-pill is-${rec.lightKind}">${styleBadge}</span>
        <span class="ql-badge ${tierCls}">${tierLabel}</span>
        ${fogBadge}
        ${headlampBadge}
      </div>
      <div class="rec-hike-strip">
        <span>🥾 ${rec.hikeOneWayMi} mi · +${rec.gainFt.toLocaleString()} ft</span>
        <span>Leave <strong>${formatMinutes12h(rec.leaveMin)}</strong> → Peak <strong>${formatMinutes12h(rec.peakMin)}</strong></span>
      </div>
      <footer class="rec-card-footer">
        <span class="rec-dist-sub">${rec.distToSubjectMi} mi from rock · ${rec.elevFt.toLocaleString()} ft</span>
        <div class="ql-card-actions">
          <button type="button" class="btn-subtle btn-xs" data-rec-action="preview">Map &amp; Rays</button>
          <button type="button" class="btn-subtle btn-xs" data-rec-action="tripod">Tripod</button>
        </div>
      </footer>
    `;

    card.addEventListener("click", (ev) => {
      const actBtn = ev.target.closest("[data-rec-action]");
      if (actBtn?.dataset.recAction === "tripod") {
        selectRecommendedTrail(rec, true);
        return;
      }
      selectRecommendedTrail(rec, false);
    });
    listEl.appendChild(card);
  }
}

function renderBestDaysStrip(days) {
  const stripEl = document.getElementById("best-days-strip");
  const subEl = document.getElementById("best-days-sub");
  if (!stripEl) return;
  if (!Array.isArray(days) || days.length === 0) {
    if (subEl) subEl.textContent = "Live 7-day forecast unavailable";
    stripEl.innerHTML = "";
    return;
  }
  let topDay = days[0];
  for (const d of days) {
    if (d.best_score > topDay.best_score) topDay = d;
  }
  if (subEl) {
    subEl.textContent = `Best: ${topDay.day_label} ${topDay.best_phase === "sunrise" ? "AM" : "PM"} (${topDay.best_score}% · ${topDay.tag})`;
  }
  stripEl.innerHTML = "";
  for (const d of days) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "best-day-btn";
    if (d.date === state.date) btn.classList.add("is-active");
    if (d.date === topDay.date) btn.classList.add("is-top-day");
    btn.title = `${d.date}: Sunrise ${d.sunrise_score}% · Sunset ${d.sunset_score}% (${d.tag})`;
    btn.innerHTML = `
      <span class="best-day-lbl">${d.day_label}</span>
      <span class="best-day-score">${d.best_score}%</span>
      <span class="best-day-phase">${d.best_phase === "sunrise" ? "AM" : "PM"}</span>
    `;
    btn.addEventListener("click", () => {
      state.date = d.date;
      const dtInp = document.getElementById("shoot-date");
      if (dtInp) dtInp.value = d.date;
      loadLandmarkScenario(state.customCoord);
    });
    stripEl.appendChild(btn);
  }
}

function selectQuietViewpointPin(vp, openInspector = true) {
  if (!vp) return;
  state.selectedQuietPinId = vp.id;
  document.querySelectorAll("#quiet-vp-list .ql-card").forEach((el) => {
    el.classList.toggle("is-active", el.dataset.vpId === vp.id);
  });
  updateQuietPinGlowForTime(state.currentMinutes);

  if (state.terrainPatch) {
    const wPos = latLonElevToWorld(vp.lat, vp.lon, vp.elev_m || 0);
    const groundY = sampleLocalTerrainY(wPos.x, -wPos.z);
    if (state.cameraMode === "map2d") {
      controls.target.set(wPos.x, groundY, wPos.z);
      camera.position.set(wPos.x, camera.position.y, wPos.z + 180);
      controls.update();
    } else if (state.cameraMode === "orbit") {
      controls.target.set(wPos.x, groundY + 80, wPos.z);
      controls.update();
    }
  }
  if (openInspector) {
    state.lastClickedSpot = { lat: vp.lat, lon: vp.lon, elevM: vp.elev_m || 0, label: vp.name };
    const reqId = ++tripodRequestSeq;
    const instantReport = buildInstantClientTripodReport(vp.lat, vp.lon, vp.elev_m || 0);
    if (instantReport) {
      state.customTripodReport = instantReport;
      renderCustomTripodPinAndCrossSection(instantReport);
    }
    inspectSpotLightAt(vp.lat, vp.lon, reqId, vp.name);
  }
  wakeRenderLoop(true);
}

function previewQuietViewpointInTripod(vp) {
  if (!vp || !state.terrainPatch) return;
  const lm = state.shootReport?.target_landmark;
  const eye = latLonElevToWorld(vp.lat, vp.lon, vp.elev_m || 0);
  eye.y =
    Math.max(
      sampleLocalTerrainY(eye.x, -eye.z),
      sampleRenderedTerrainMeshY(eye.x, eye.z)
    ) + 2.4;
  state.cameraMode = "custom-tripod";
  configureControlsForMode(true);
  viewportStageEl?.classList.add("is-viewfinder");
  trailsGroup.visible = false;
  parkTrailsGroup.visible = false;
  quietPinsGroup.visible = false;
  customPinGroup.visible = false;
  recommendedTrailGroup.visible = false;
  lightFieldGroup.visible = false;
  sunBeamsGroup.visible = false;
  camera.near = 0.8;
  camera.updateProjectionMatrix();
  applyActiveCameraSurfaceStyle();
  vfOverlay.hidden = false;

  if (lm) {
    const targetWorld = latLonElevToWorld(lm.summit_lat, lm.summit_lon, lm.summit_elevation_m);
    aimTripodCamera(eye, targetWorld, false);
  } else {
    const azRad = ((vp.view_azimuth_deg || 265) * Math.PI) / 180;
    aimTripodCamera(eye, new THREE.Vector3(Math.sin(azRad), -0.02, -Math.cos(azRad)), true);
  }
  syncCameraModeButtons();
  updateSunRaysAndShader();
  loadViewfinderCanopyHorizon(
    vp.lat,
    vp.lon,
    eye,
    lm
      ? {
          lat: lm.upper_face_lat ?? lm.summit_lat,
          lon: lm.upper_face_lon ?? lm.summit_lon,
          elevM: lm.upper_face_z_m ?? lm.summit_elevation_m,
          name: lm.name,
        }
      : { azDeg: vp.view_azimuth_deg || 265 }
  );
  wakeRenderLoop(true);
}

function renderQuietViewpointsList(data) {
  const listEl = document.getElementById("quiet-vp-list");
  const statusEl = document.getElementById("quiet-status-line");
  if (!listEl) return;

  const vps = data?.viewpoints || [];
  if (statusEl) {
    const srcLabel = data?.trail_source?.startsWith("park_pack:")
      ? `${data.trail_count} mapped trails`
      : data?.trail_count > 0
        ? `${data.trail_count} OSM trails`
        : "No mapped trails in bbox";
    statusEl.textContent = `${vps.length} cliff-safe reachable spots · ${srcLabel}`;
  }

  if (vps.length === 0) {
    listEl.innerHTML = `<p class="empty-hint">No cliff-safe mapped-trail viewpoints matched this filter. Try raising max hike distance or switching to "All".</p>`;
    return;
  }

  const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  listEl.innerHTML = "";
  for (const vp of vps) {
    const card = document.createElement("article");
    card.className = "ql-card";
    if (vp.id === state.selectedQuietPinId) card.classList.add("is-active");
    if (vp.fog_status === "in_fog") card.classList.add("is-in-fog");
    card.dataset.vpId = vp.id;

    const tierLabel =
      vp.crowd_tier === "quiet_gem" ? "Quiet Gem" : vp.crowd_tier === "low_crowd" ? "Low-Crowd" : "Iconic";
    const tierCls =
      vp.crowd_tier === "quiet_gem" ? "ql-badge-quiet" : vp.crowd_tier === "iconic" ? "ql-badge-iconic" : "";
    const fogBadge =
      vp.fog_status === "above_fog"
        ? `<span class="ql-badge ql-badge-fog-above">Above Fog Sea</span>`
        : vp.fog_status === "in_fog"
          ? `<span class="ql-badge ql-badge-fog-in">In Fog Lid</span>`
          : "";
    const canopyBadge =
      vp.canopy_status === "open"
        ? `<span class="ql-badge ql-badge-canopy-open" title="${vp.canopy_detail || "Clear of foreground canopy"}">Open View</span>`
        : vp.canopy_status === "partial"
          ? `<span class="ql-badge ql-badge-canopy-partial" title="${vp.canopy_detail || "Likely tree window within ±40 ft"}">Tree Window</span>`
          : vp.canopy_status === "occluded"
            ? `<span class="ql-badge ql-badge-canopy-occluded" title="${vp.canopy_detail || "Likely tree-blocked sightline"}">Tree-Screened</span>`
            : "";
    const winTxt = isSunrise ? `AM ${vp.sunrise_window_local}` : `PM ${vp.sunset_window_local}`;

    card.innerHTML = `
      <header class="ql-card-head">
        <h4 class="ql-card-title">${vp.name}</h4>
        <span class="ql-score-pill ${vp.fog_status === "in_fog" ? "is-fog" : ""}">${Math.round(vp.quiet_light_score)}</span>
      </header>
      <div class="ql-badges">
        <span class="ql-badge ${tierCls}">${tierLabel}</span>
        ${canopyBadge}
        <span class="ql-badge">${vp.access_badge}</span>
        <span class="ql-badge">${Math.round(vp.elev_ft).toLocaleString()} ft · ${vp.slope_deg}°</span>
        ${fogBadge}
      </div>
      <p class="ql-why">${vp.why_tonight}</p>
      <footer class="ql-card-footer">
        <span class="ql-window-txt">${winTxt}</span>
        <div class="ql-card-actions">
          <button type="button" class="btn-subtle btn-xs" data-ql-action="inspect">Light</button>
          <button type="button" class="btn-subtle btn-xs" data-ql-action="tripod">Tripod</button>
        </div>
      </footer>
    `;

    card.addEventListener("click", (ev) => {
      const actBtn = ev.target.closest("[data-ql-action]");
      if (actBtn?.dataset.qlAction === "tripod") {
        previewQuietViewpointInTripod(vp);
        return;
      }
      selectQuietViewpointPin(vp, true);
    });
    listEl.appendChild(card);
  }
}

async function loadParkExplorer(targetSubjectOverride = null, signal = undefined) {
  const lm = state.shootReport?.target_landmark;
  if (!lm) return;
  const seq = ++_parkExplorerSeq;
  const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  const phase = isSunrise ? "sunrise" : "sunset";
  const spanM = state.terrainSpanM || 28000;
  let url =
    `/api/park-explorer?lat=${lm.summit_lat}&lon=${lm.summit_lon}` +
    `&date=${encodeURIComponent(state.date)}&phase=${phase}` +
    `&crowd=${encodeURIComponent(state.crowdFilter)}&max_miles=${encodeURIComponent(state.quietMaxMiles)}` +
    `&span_m=${encodeURIComponent(spanM)}${getActiveWeatherQueryParams()}`;
  if (targetSubjectOverride) {
    url +=
      `&target_lat=${targetSubjectOverride.lat}&target_lon=${targetSubjectOverride.lon}` +
      `&target_name=${encodeURIComponent(targetSubjectOverride.name || "Selected Subject")}`;
  }

  try {
    const res = await fetch(url, { signal });
    if (!res.ok || seq !== _parkExplorerSeq) return;
    const data = await res.json();
    if (seq !== _parkExplorerSeq) return;
    state.parkExplorerData = data;
    syncActiveParkPill(data.park_id);
    renderBestDaysStrip(data.best_days);
    renderQuietViewpointsList(data);
    buildParkTrailsAndQuietPins();
  } catch (err) {
    if (err?.name !== "AbortError") {
      console.warn("Park explorer sync warning:", err);
    }
  }
}

async function inspectSpotLightAt(lat, lon, reqId, customTitle = null) {
  const summaryEl = document.getElementById("spot-light-summary");
  const titleEl = document.getElementById("inspector-title");
  const eyebrowEl = document.getElementById("inspector-eyebrow");
  if (eyebrowEl) eyebrowEl.textContent = "SPOT LIGHT & REACHABILITY";
  if (titleEl && customTitle) titleEl.textContent = customTitle;
  if (summaryEl) {
    summaryEl.innerHTML = `<div class="spot-light-loading">Computing 360° terrain horizon, ideal light &amp; trail safety…</div>`;
  }
  inspectorCard.hidden = false;

  const lm = state.shootReport?.target_landmark;
  const isSunrise = document.getElementById("tab-corridor-sunrise")?.classList.contains("is-active");
  const phase = isSunrise ? "sunrise" : "sunset";
  const spanM = state.terrainSpanM || 28000;
  const cLat = lm ? lm.summit_lat : lat;
  const cLon = lm ? lm.summit_lon : lon;

  try {
    const url =
      `/api/spot-light?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}&date=${encodeURIComponent(state.date)}` +
      `&phase=${phase}&center_lat=${cLat}&center_lon=${cLon}&span_m=${spanM}${getActiveWeatherQueryParams()}`;
    const res = await fetch(url);
    if (!res.ok || reqId !== tripodRequestSeq) return;
    const spot = await res.json();
    if (reqId !== tripodRequestSeq) return;

    const r = spot.reachability || {};
    const safetyCls =
      r.safety_tier === "cliff_hazard"
        ? "is-hazard"
        : r.safety_tier === "safe_trail"
          ? ""
          : "is-offtrail";
    const srDelta =
      spot.sunrise.delay_min > 2
        ? `+${spot.sunrise.delay_min}m late (ridge)`
        : "Open east horizon";
    const ssDelta =
      spot.sunset.early_min > 2
        ? `-${spot.sunset.early_min}m early (ridge)`
        : "Open west horizon";
    const tierText =
      spot.crowd_tier === "quiet_gem"
        ? "Quiet Gem"
        : spot.crowd_tier === "low_crowd"
          ? "Low-Crowd"
          : "Iconic";

    if (titleEl && !customTitle) {
      titleEl.textContent = r.nearest_trail?.on_trail
        ? r.nearest_trail.trail_name
        : `Spot (${lat.toFixed(4)}, ${lon.toFixed(4)})`;
    }
    if (summaryEl) {
      summaryEl.innerHTML = `
        <div class="spot-light-hero">
          <span class="spot-light-ideal">Ideal: ${spot.ideal_phase === "sunrise" ? "Sunrise" : "Sunset"} · ${spot.ideal_window_local}</span>
          <span class="ql-badge ${spot.crowd_tier === "quiet_gem" ? "ql-badge-quiet" : ""}">${tierText} · ${Math.round(spot.ideal_light_score)}%</span>
        </div>
        <div class="spot-light-times">
          <div class="spot-time-box">
            <span class="spot-time-lbl">True Sunrise</span>
            <span class="spot-time-val">${spot.sunrise.true_local}</span>
            <span class="spot-time-delta">${srDelta}</span>
          </div>
          <div class="spot-time-box">
            <span class="spot-time-lbl">True Sunset</span>
            <span class="spot-time-val">${spot.sunset.true_local}</span>
            <span class="spot-time-delta">${ssDelta}</span>
          </div>
        </div>
        <p class="ql-why">${spot.why_ideal} · Best season: ${spot.best_season.best_sunrise_month} AM / ${spot.best_season.best_sunset_month} PM</p>
        <div class="spot-safety-pill ${safetyCls}">${r.safety_reason}</div>
      `;
    }
  } catch (err) {
    if (summaryEl && reqId === tripodRequestSeq) {
      summaryEl.innerHTML = `<div class="spot-light-loading">Spot horizon check unavailable (${err.message}).</div>`;
    }
  }
}

// Wire Map-First Explorer Controls (2D Map, Quiet Tier Filter, Trail Toggles, Subject Pivot)
btnMap2dMode?.addEventListener("click", () => setCameraMode("map2d"));

document.querySelectorAll("#quiet-tier-group [data-crowd-filter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.crowdFilter = btn.dataset.crowdFilter || "quiet_gem";
    document.querySelectorAll("#quiet-tier-group [data-crowd-filter]").forEach((b) => {
      const active = b.dataset.crowdFilter === state.crowdFilter;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    renderRecommendedTrailsList();
    loadParkExplorer();
  });
});

document.getElementById("quiet-max-miles")?.addEventListener("change", (e) => {
  state.quietMaxMiles = parseFloat(e.target.value) || 6.0;
  renderRecommendedTrailsList();
  loadParkExplorer();
});

document.getElementById("toggle-park-trails")?.addEventListener("change", (e) => {
  state.showParkTrails = Boolean(e.target.checked);
  parkTrailsGroup.visible = state.showParkTrails && (state.cameraMode === "orbit" || state.cameraMode === "map2d");
  updateParkTrailShaderUniforms();
  wakeRenderLoop(true);
});

document.querySelectorAll("#layers-trail-color-group [data-trail-color]").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.trailColorMode = btn.dataset.trailColor === "difficulty" ? "difficulty" : "photo";
    document.querySelectorAll("#layers-trail-color-group [data-trail-color]").forEach((b) => {
      const active = b.dataset.trailColor === state.trailColorMode;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    updateParkTrailShaderUniforms();
    wakeRenderLoop(true);
  });
});

// Accessible Trail Rock-Lighting Filter Toolbars (two-way synced between Map Legend & Trails Sidebar)
function wireLightingFilterToolbar(toolbarEl) {
  if (!toolbarEl) return;
  const filterBtns = Array.from(toolbarEl.querySelectorAll("[data-light-filter]"));
  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      setTrailLightFilter(btn.dataset.lightFilter || "all");
    });
  });

  // Roving-tabindex keyboard navigation fallback only when native focusgroup is unsupported
  if (!("focusGroup" in HTMLElement.prototype) && filterBtns.length > 0) {
    filterBtns.forEach((b, i) => {
      b.tabIndex = i === 0 ? 0 : -1;
    });
    toolbarEl.addEventListener("focusin", ({ target }) => {
      if (filterBtns.includes(target)) {
        filterBtns.forEach((b) => {
          b.tabIndex = b === target ? 0 : -1;
        });
      }
    });
    toolbarEl.addEventListener("keydown", (e) => {
      const idx = filterBtns.indexOf(document.activeElement);
      if (idx < 0) return;
      const rtl = getComputedStyle(toolbarEl).direction === "rtl";
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + (rtl ? -1 : 1) + filterBtns.length) % filterBtns.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx + (rtl ? 1 : -1) + filterBtns.length) % filterBtns.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = filterBtns.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        filterBtns[nextIdx].focus();
      }
    });
  }
}

wireLightingFilterToolbar(document.getElementById("trail-light-filter-bar"));
wireLightingFilterToolbar(document.getElementById("sidebar-light-filter-bar"));

document.getElementById("toggle-quiet-pins")?.addEventListener("change", (e) => {
  state.showQuietPins = Boolean(e.target.checked);
  quietPinsGroup.visible = state.showQuietPins && (state.cameraMode === "orbit" || state.cameraMode === "map2d");
  wakeRenderLoop(true);
});

document.getElementById("btn-spot-find-vps")?.addEventListener("click", () => {
  const spot = state.lastClickedSpot;
  if (!spot) return;
  const label = spot.label || `Subject (${spot.lat.toFixed(4)}, ${spot.lon.toFixed(4)})`;
  state.trailPhotoTarget = { lat: spot.lat, lon: spot.lon, elevM: spot.elevM || 0, name: label };
  state.showQuietPins = true;
  state.showParkTrails = true;
  const qpToggle = document.getElementById("toggle-quiet-pins");
  if (qpToggle) qpToggle.checked = true;
  const ptToggle = document.getElementById("toggle-park-trails");
  if (ptToggle) ptToggle.checked = true;
  updateParkTrailShaderUniforms();
  loadParkExplorer({ lat: spot.lat, lon: spot.lon, name: label });
  const statusEl = document.getElementById("quiet-status-line");
  if (statusEl) statusEl.textContent = `Highlighting trail sections & quiet viewpoints framing ${label}…`;
  wakeRenderLoop(true);
});

if (Number.isFinite(paramMm) && paramMm >= 14 && paramMm <= 300) {
  state.focalLengthMm = paramMm;
}
if (paramArchetype && ARCHETYPE_VISUAL_PROFILES[paramArchetype]) {
  state.pinnedArchetypeId = paramArchetype;
}
syncFluidLabButtons();
ensureRenderLoopRunning();
loadLandmarkScenario(state.customCoord);
