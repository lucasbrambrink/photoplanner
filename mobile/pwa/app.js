// PhotoPlanner Field Companion — Offline-First Mobile Client
(() => {
  "use strict";

  const STORAGE_KEY = "pp_field_state_v1";
  const ARCHETYPES = [
    { code: "", label: "All Light" },
    { code: "gold", label: "Filtered Gold" },
    { code: "storm", label: "Clearing Storm" },
    { code: "diffusion", label: "Mist / Fog" },
    { code: "veil", label: "High Veil" },
    { code: "softbox", label: "Softbox" },
    { code: "blue", label: "Blue Hour" },
  ];

  const DEFAULT_STOPS = [
    { id: "hd", name: "Half Dome", region: "Yosemite, CA", lat: 37.7459, lon: -119.5332, elev_m: 2694 },
    { id: "mh", name: "Marin Headlands", region: "San Francisco, CA", lat: 37.8266, lon: -122.4995, elev_m: 281 },
    { id: "gt", name: "Grand Teton", region: "Jackson Hole, WY", lat: 43.7412, lon: -110.8024, elev_m: 2100 },
  ];

  let state = loadState();
  let activeTab = "brief";
  let compassHeading = 0;
  let compassLive = false;

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          stops: Array.isArray(parsed.stops) && parsed.stops.length ? parsed.stops : DEFAULT_STOPS,
          shots: Array.isArray(parsed.shots) ? parsed.shots : [],
          activeIdx: Number.isInteger(parsed.activeIdx) ? parsed.activeIdx : 0,
          targetArch: parsed.targetArch || "",
          lastBrief: parsed.lastBrief || null,
          lastMatrix: parsed.lastMatrix || null,
          lastVantages: parsed.lastVantages || null,
          lastSyncUtc: parsed.lastSyncUtc || null,
        };
      }
    } catch (_) {}
    return {
      stops: DEFAULT_STOPS.slice(),
      shots: [],
      activeIdx: 0,
      targetArch: "",
      lastBrief: null,
      lastMatrix: null,
      lastVantages: null,
      lastSyncUtc: null,
    };
  }

  function saveState() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {}
  }

  function activeStop() {
    if (!state.stops.length) return DEFAULT_STOPS[0];
    return state.stops[Math.min(state.activeIdx, state.stops.length - 1)];
  }

  function todayIso() {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }

  function fmtHour(h) {
    if (!Number.isFinite(h)) return "--:--";
    const norm = ((h % 24) + 24) % 24;
    const hh = Math.floor(norm);
    const mm = Math.round((norm - hh) * 60) % 60;
    return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function apiOrigin() {
    return window.location.origin;
  }

  function setStatus(msg, ok = true) {
    const el = document.getElementById("sync-pill");
    if (!el) return;
    el.textContent = msg;
    el.className = ok ? "pill ok" : "pill warn";
  }

  async function syncWithMac() {
    setStatus("Syncing Mac...", true);
    try {
      const res = await fetch(`${apiOrigin()}/v1/sync/state`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (Array.isArray(data.trip_stops) && data.trip_stops.length > 0) {
        state.stops = data.trip_stops;
        state.activeIdx = Math.min(state.activeIdx, state.stops.length - 1);
      }
      if (Array.isArray(data.saved_shots)) {
        state.shots = data.saved_shots;
      }
      state.lastSyncUtc = new Date().toISOString();
      saveState();
      setStatus(`Synced (${state.stops.length} stops)`, true);
      render();
    } catch (_) {
      setStatus(navigator.onLine ? "Local Cache" : "Offline Mode", false);
    }
  }

  async function fetchBrief() {
    const stop = activeStop();
    const dateStr = todayIso();
    const hour = new Date().getHours();
    setStatus("Fetching light...", true);
    try {
      const url = `${apiOrigin()}/v1/forecast?lat=${stop.lat.toFixed(4)}&lon=${stop.lon.toFixed(4)}&elev_m=${Math.round(stop.elev_m || 1000)}&date=${dateStr}&hour=${hour}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const rep = await res.json();
      state.lastBrief = { stop, fetchedAt: new Date().toISOString(), rep };
      saveState();
      setStatus("Live Cached", true);
      render();
    } catch (_) {
      setStatus("Offline Cache", false);
      render();
    }
  }

  async function fetchTripMatrix() {
    setStatus("Scanning 7-day matrix...", true);
    try {
      const payload = {
        stops: state.stops.map((s) => ({
          name: s.name,
          lat: s.lat,
          lon: s.lon,
          elev_m: s.elev_m || 1000,
        })),
        archetype: state.targetArch || null,
        min_alert_score: 72,
      };
      const res = await fetch(`${apiOrigin()}/v1/trip-matrix`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const mat = await res.json();
      state.lastMatrix = { fetchedAt: new Date().toISOString(), mat };
      saveState();
      const alertsLen = Array.isArray(mat.alerts) ? mat.alerts.length : 0;
      setStatus(`Matrix (${alertsLen} alerts)`, true);
      render();
    } catch (_) {
      setStatus("Offline Cache", false);
      render();
    }
  }

  async function fetchVantages() {
    const stop = activeStop();
    const dateStr = todayIso();
    setStatus("Solving 3D vantages...", true);
    try {
      const archQ = state.targetArch ? `&archetype=${encodeURIComponent(state.targetArch)}` : "";
      const url = `${apiOrigin()}/v1/vantages?lat=${stop.lat.toFixed(4)}&lon=${stop.lon.toFixed(4)}&date=${dateStr}${archQ}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.lastVantages = { stop, fetchedAt: new Date().toISOString(), data };
      saveState();
      setStatus("Vantages Ready", true);
      render();
    } catch (_) {
      setStatus("Offline Cache", false);
      render();
    }
  }

  function renderStopSelector() {
    return `
      <div class="chips">
        ${state.stops
          .map(
            (s, i) => `
          <button class="chip ${i === state.activeIdx ? "active" : ""}" data-stop="${i}">
            ${esc(s.name)}
          </button>`
          )
          .join("")}
        <button class="chip" id="btn-gps">Use GPS</button>
      </div>
    `;
  }

  function renderBriefTab() {
    const stop = activeStop();
    const b = state.lastBrief && state.lastBrief.rep;
    const verdict = b && b.verdict;
    const arch = verdict && verdict.light_archetypes;
    const score = verdict ? verdict.light_quality_score : "--";
    const headline = verdict ? verdict.headline : "Tap Refresh to load 3D light forecast";
    const conds = verdict ? verdict.conditions_pill : "";
    const briefLine = verdict ? verdict.brief_line : "Works offline once cached on Wi-Fi or LTE.";
    const oroNote = b && b.orographic_adjustment && b.orographic_adjustment.summary
      ? `<div class="note">Orographic: ${esc(b.orographic_adjustment.summary)}</div>`
      : "";

    const archBars =
      arch && Array.isArray(arch.ranked)
        ? arch.ranked
            .slice(0, 4)
            .map(
              (a) => `
            <div class="bar-row">
              <span>${esc(a.label || a.id)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, a.prob_pct || 0)}%"></div></div>
              <span class="mono">${a.prob_pct || 0}%</span>
            </div>`
            )
            .join("")
        : `<div class="muted">No archetype breakdown cached yet.</div>`;

    const icsHref = `${apiOrigin()}/v1/calendar.ics?title=${encodeURIComponent(stop.name)}&lat=${stop.lat.toFixed(5)}&lon=${stop.lon.toFixed(5)}&date=${todayIso()}&hour=17.5&archetype=${encodeURIComponent(arch ? arch.dominant : "Light")}`;
    const mapsHref = `https://maps.apple.com/?ll=${stop.lat.toFixed(5)},${stop.lon.toFixed(5)}&q=${encodeURIComponent(stop.name)}`;

    return `
      ${renderStopSelector()}
      <div class="card hero">
        <div class="row-between">
          <div>
            <div class="eyebrow">${esc(stop.region || "Field Spot")}</div>
            <h2>${esc(stop.name)}</h2>
          </div>
          <div class="score-badge">${score}<span>/100</span></div>
        </div>
        <div class="headline">${esc(headline)}</div>
        <div class="muted">${esc(conds)}</div>
        <p class="brief-copy">${esc(briefLine)}</p>
        ${oroNote}
        <div class="btn-row">
          <button class="btn primary" id="btn-refresh-brief">Refresh Brief</button>
          <a class="btn" href="${mapsHref}" target="_blank" rel="noopener">Apple Maps</a>
          <a class="btn" href="${icsHref}">+ Calendar</a>
        </div>
      </div>

      <div class="card">
        <div class="eyebrow">7-Archetype Light Probabilities</div>
        ${archBars}
      </div>

      ${
        state.shots.length
          ? `<div class="card">
              <div class="eyebrow">Synced Mac Saved Shots (${state.shots.length})</div>
              ${state.shots
                .slice(0, 5)
                .map(
                  (sh) => `
                <div class="list-item">
                  <div>
                    <strong>${esc(sh.name)}</strong>
                    <div class="muted">${esc(sh.location_name)} · ${Math.round(sh.focal_mm || 35)}mm · ${fmtHour(sh.local_hour)}</div>
                  </div>
                  <a class="btn small" href="https://maps.apple.com/?ll=${sh.origin_lat.toFixed(5)},${sh.origin_lon.toFixed(5)}&q=${encodeURIComponent(sh.name)}" target="_blank" rel="noopener">Nav</a>
                </div>`
                )
                .join("")}
            </div>`
          : ""
      }
    `;
  }

  function renderTripTab() {
    const mat = state.lastMatrix && state.lastMatrix.mat;
    const rows = (mat && (mat.best_windows || mat.ranked_windows)) || [];
    return `
      <div class="card">
        <div class="row-between">
          <div>
            <div class="eyebrow">7-Day Multi-Spot Alert Matrix</div>
            <h2>${state.stops.length} Synced Trip Stops</h2>
          </div>
          <button class="btn primary small" id="btn-scan-trip">Scan 7d</button>
        </div>
        <div class="chips" style="margin-top:10px;">
          ${ARCHETYPES.map(
            (a) => `
            <button class="chip ${state.targetArch === a.code ? "active" : ""}" data-arch="${a.code}">
              ${esc(a.label)}
            </button>`
          ).join("")}
        </div>
      </div>
      ${
        rows.length
          ? rows
              .slice(0, 10)
              .map((r) => {
                const nm = r.stop_name || r.spot_name || "Stop";
                const sc = r.score ?? r.light_score ?? 0;
                const ics = r.ics_url || `${apiOrigin()}/v1/calendar.ics?title=${encodeURIComponent(nm)}&lat=${Number(r.lat).toFixed(5)}&lon=${Number(r.lon).toFixed(5)}&date=${encodeURIComponent(r.date_str)}&hour=${Number(r.peak_hour_local || 17.5).toFixed(2)}&archetype=${encodeURIComponent(r.dominant_archetype || r.headline || "Light")}`;
                return `
              <div class="card ${sc >= 82 ? "alert-hi" : ""}">
                <div class="row-between">
                  <div>
                    <strong>${esc(nm)}</strong>
                    <div class="muted">${esc(r.date_str)} · ${esc(r.phase)} · ${fmtHour(r.peak_hour_local || 17.5)}</div>
                  </div>
                  <div class="score-pill">${sc}/100</div>
                </div>
                <div class="muted" style="margin-top:6px;">${esc(r.headline || r.dominant_archetype || "")}</div>
                <div class="btn-row" style="margin-top:8px;">
                  <a class="btn small" href="https://maps.apple.com/?ll=${Number(r.lat).toFixed(5)},${Number(r.lon).toFixed(5)}&q=${encodeURIComponent(nm)}" target="_blank" rel="noopener">Maps</a>
                  <a class="btn small" href="${ics}">+ Calendar (.ics)</a>
                </div>
              </div>`;
              })
              .join("")
          : `<div class="card muted">Tap <strong>Scan 7d</strong> to rank sunrise &amp; sunset windows across all your Mac trip stops.</div>`
      }
    `;
  }

  function renderVantagesTab() {
    const stop = activeStop();
    const vdata = state.lastVantages && state.lastVantages.data;
    const list = (vdata && vdata.vantages) || [];
    return `
      ${renderStopSelector()}
      <div class="card">
        <div class="row-between">
          <div>
            <div class="eyebrow">3D Surface-Normal Vantage Solver</div>
            <h2>Where to Stand: ${esc(stop.name)}</h2>
          </div>
          <button class="btn primary small" id="btn-solve-vantages">Solve 3D</button>
        </div>
      </div>
      ${
        list.length
          ? list
              .slice(0, 6)
              .map(
                (v, idx) => `
            <div class="card">
              <div class="row-between">
                <strong>#${v.rank || idx + 1} ${esc(v.label || "Ridge Overlook")}</strong>
                <span class="score-pill">${Math.round(v.score || 0)}/100</span>
              </div>
              <div class="muted">${Math.round(v.recommended_focal_mm || 50)}mm · ${esc(v.light_angle_label || "")} · ${(Number(v.dist_to_subject_mi || 0)).toFixed(1)} mi · ${Math.round(v.elev_m || 0)}m</div>
              <div class="brief-copy">${esc(v.reason || "")}</div>
              <div class="btn-row">
                <a class="btn small" href="https://maps.apple.com/?ll=${Number(v.lat).toFixed(5)},${Number(v.lon).toFixed(5)}&q=${encodeURIComponent(v.label || "Vantage")}" target="_blank" rel="noopener">Navigate</a>
              </div>
            </div>`
              )
              .join("")
          : `<div class="card muted">Tap <strong>Solve 3D</strong> to compute optimal stand-here tripod vantages for ${esc(stop.name)}.</div>`
      }
    `;
  }

  function renderCompassTab() {
    const rep = state.lastBrief && state.lastBrief.rep;
    const sunAz = rep ? Number(rep.sun_azimuth_deg || 245) : 245;
    const sunEl = rep ? Number(rep.sun_elevation_deg || 4.0) : 4.0;
    const rotDial = -compassHeading;
    const sunAngle = sunAz - compassHeading;

    return `
      <div class="card" style="text-align:center;">
        <div class="eyebrow">Live Field Sun &amp; Tripod Compass</div>
        <h2>Heading ${Math.round(compassHeading)}° · Sun ${Math.round(sunAz)}° / ${sunEl >= 0 ? "+" : ""}${sunEl.toFixed(1)}°</h2>
        <svg viewBox="-120 -120 240 240" class="compass-svg">
          <circle cx="0" cy="0" r="102" fill="#0d1527" stroke="#334155" stroke-width="2"/>
          <g transform="rotate(${rotDial.toFixed(1)})">
            <text x="0" y="-82" fill="#f87171" font-size="14" font-weight="700" text-anchor="middle">N</text>
            <text x="86" y="5" fill="#94a3b8" font-size="12" text-anchor="middle">E</text>
            <text x="0" y="92" fill="#94a3b8" font-size="12" text-anchor="middle">S</text>
            <text x="-86" y="5" fill="#94a3b8" font-size="12" text-anchor="middle">W</text>
          </g>
          <g transform="rotate(${sunAngle.toFixed(1)})">
            <line x1="0" y1="0" x2="0" y2="-74" stroke="#fbbf24" stroke-width="3" stroke-linecap="round"/>
            <circle cx="0" cy="-78" r="7" fill="#fde047"/>
          </g>
          <polygon points="0,-108 -6,-96 6,-96" fill="#38bdf8"/>
          <circle cx="0" cy="0" r="5" fill="#e2e8f0"/>
        </svg>
        <div class="btn-row" style="justify-content:center;">
          <button class="btn primary" id="btn-enable-compass">${compassLive ? "Live Sensor ON" : "Enable iPhone Compass"}</button>
        </div>
        <div style="margin-top:10px;">
          <label class="muted">Manual Heading Trim: ${Math.round(compassHeading)}°</label>
          <input type="range" min="0" max="359" value="${Math.round(compassHeading)}" id="compass-slider" style="width:100%;margin-top:6px;"/>
        </div>
      </div>
    `;
  }

  function bindHandlers() {
    document.querySelectorAll("[data-stop]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeIdx = Number(btn.getAttribute("data-stop")) || 0;
        saveState();
        render();
        if (activeTab === "brief") fetchBrief();
        if (activeTab === "vantages") fetchVantages();
      });
    });

    const gpsBtn = document.getElementById("btn-gps");
    if (gpsBtn) {
      gpsBtn.addEventListener("click", () => {
        if (!navigator.geolocation) {
          setStatus("GPS unavailable", false);
          return;
        }
        setStatus("Locating...", true);
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            state.stops.unshift({
              id: `gps_${Date.now()}`,
              name: "My GPS Location",
              region: "Live Field",
              lat: pos.coords.latitude,
              lon: pos.coords.longitude,
              elev_m: pos.coords.altitude || 500,
            });
            state.activeIdx = 0;
            saveState();
            fetchBrief();
          },
          () => setStatus("GPS denied", false),
          { enableHighAccuracy: true, timeout: 8000 }
        );
      });
    }

    const rb = document.getElementById("btn-refresh-brief");
    if (rb) rb.addEventListener("click", fetchBrief);

    const st = document.getElementById("btn-scan-trip");
    if (st) st.addEventListener("click", fetchTripMatrix);

    const sv = document.getElementById("btn-solve-vantages");
    if (sv) sv.addEventListener("click", fetchVantages);

    document.querySelectorAll("[data-arch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.targetArch = btn.getAttribute("data-arch") || "";
        saveState();
        fetchTripMatrix();
      });
    });

    const cSlider = document.getElementById("compass-slider");
    if (cSlider) {
      cSlider.addEventListener("input", () => {
        compassHeading = Number(cSlider.value) || 0;
        render();
      });
    }

    const cBtn = document.getElementById("btn-enable-compass");
    if (cBtn) {
      cBtn.addEventListener("click", async () => {
        try {
          if (
            typeof DeviceOrientationEvent !== "undefined" &&
            typeof DeviceOrientationEvent.requestPermission === "function"
          ) {
            const perm = await DeviceOrientationEvent.requestPermission();
            if (perm !== "granted") return;
          }
          window.addEventListener("deviceorientation", (ev) => {
            if (typeof ev.webkitCompassHeading === "number") {
              compassHeading = ev.webkitCompassHeading;
              compassLive = true;
              if (activeTab === "compass") render();
            } else if (typeof ev.alpha === "number") {
              compassHeading = (360 - ev.alpha) % 360;
              compassLive = true;
              if (activeTab === "compass") render();
            }
          });
          compassLive = true;
          render();
        } catch (_) {
          setStatus("Use slider on desktop", false);
        }
      });
    }
  }

  function render() {
    const main = document.getElementById("main-content");
    if (!main) return;
    if (activeTab === "brief") main.innerHTML = renderBriefTab();
    else if (activeTab === "trip") main.innerHTML = renderTripTab();
    else if (activeTab === "vantages") main.innerHTML = renderVantagesTab();
    else main.innerHTML = renderCompassTab();

    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-tab") === activeTab);
    });
    bindHandlers();
  }

  window.addEventListener("DOMContentLoaded", () => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/field/sw.js").catch(() => {});
    }
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.getAttribute("data-tab") || "brief";
        render();
        if (activeTab === "trip" && !state.lastMatrix) fetchTripMatrix();
        if (activeTab === "vantages" && !state.lastVantages) fetchVantages();
      });
    });
    const syncBtn = document.getElementById("btn-sync-mac");
    if (syncBtn) syncBtn.addEventListener("click", syncWithMac);

    render();
    syncWithMac().then(fetchBrief);
  });
})();
