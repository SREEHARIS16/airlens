(() => {
  "use strict";

  const state = {
    activeView: "station",
    pmView: "both",
    histWindow: "48h",
    hypBasemap: "osm",
    hypConeHours: 4,
    gasBasemap: "sat",
    methBasemap: "sat",
    methConeHours: 4,
    stations: [],
    selectedStationId: null,
    stationLoaded: false,
    hyperlocalLoaded: false,
    routeLoaded: false,
    weatherLoaded: false,
    coolingLoaded: false,
    coolData: null,
    coolSelectedZoneId: null,
    coolFilterRanks: null,
    coolBasemap: "sat",
    satConfig: null,
    gasConfig: null,
    methConfig: null,
    methMode: "verified",
    radarTimers: {},
    chatConfig: null,
    chatHistory: [
      {
        role: "assistant",
        content:
          "Hi! I'm VayuNetra AI (NVIDIA NIM). Ask me about air quality forecasts, Open-Meteo weather & dispersion, Sentinel-5P gases (NO2, SO2, CO, CH4), or industrial methane screening for any Bengaluru area.",
        sources: [],
      },
    ],
  };

  function stopRadarAnimation(containerId) {
    if (state.radarTimers[containerId]) {
      clearInterval(state.radarTimers[containerId]);
      delete state.radarTimers[containerId];
    }
  }

  function startRadarAnimation(containerId) {
    stopRadarAnimation(containerId);
    const el = document.getElementById(containerId);
    if (!el || !el.data || typeof Plotly === "undefined") return;
    const radar = el.layout && el.layout.meta && el.layout.meta.radar;
    if (!radar) return;

    let idxTrail = -1;
    let idxSweep = -1;
    let idxPulse = -1;
    el.data.forEach((tr, i) => {
      if (tr.meta === "radar_trail") idxTrail = i;
      else if (tr.meta === "radar_sweep") idxSweep = i;
      else if (tr.meta === "peak_pulse") idxPulse = i;
    });
    if (idxSweep < 0 && idxPulse < 0) return;

    const cLat = Number(radar.center_lat);
    const cLon = Number(radar.center_lon);
    const radKm = Number(radar.radius_km || 12);
    const pulseRgb = radar.pulse_rgb || "250, 204, 21";
    const dLat = radKm / 111.32;
    const dLon = radKm / (111.32 * Math.max(0.1, Math.cos((cLat * Math.PI) / 180)));

    let angleDeg = 36;
    let tick = 0;

    state.radarTimers[containerId] = setInterval(() => {
      if (!document.body.contains(el) || el.offsetParent === null || !el.data) {
        return;
      }
      tick += 1;
      angleDeg = (angleDeg - 6 + 360) % 360;

      if (idxTrail >= 0 && idxSweep >= 0) {
        const tLats = [cLat];
        const tLons = [cLon];
        for (const off of [24, 16, 8, 0]) {
          const r = ((angleDeg + off) * Math.PI) / 180;
          tLats.push(cLat + dLat * Math.sin(r));
          tLons.push(cLon + dLon * Math.cos(r));
        }
        tLats.push(cLat);
        tLons.push(cLon);

        const rLead = (angleDeg * Math.PI) / 180;
        const sLats = [cLat, cLat + dLat * Math.sin(rLead)];
        const sLons = [cLon, cLon + dLon * Math.cos(rLead)];

        Plotly.restyle(el, { lat: [tLats, sLats], lon: [tLons, sLons] }, [idxTrail, idxSweep]);
      }

      if (idxPulse >= 0) {
        const phase = (tick % 16) / 15;
        const pSize = 14 + phase * 32;
        const pAlpha = (0.65 * (1 - phase * 0.88)).toFixed(2);
        Plotly.restyle(
          el,
          { "marker.size": pSize, "marker.color": `rgba(${pulseRgb}, ${pAlpha})` },
          [idxPulse]
        );
      }
    }, 125);
  }

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function show(el, visible) {
    if (!el) return;
    el.classList.toggle("hidden", !visible);
  }

  function renderPlotly(containerId, spec, showModeBar = false) {
    const el = document.getElementById(containerId);
    if (!el || !spec || typeof Plotly === "undefined") return Promise.resolve();
    const layout = Object.assign({}, spec.layout || {}, { autosize: true });
    return Plotly.react(el, spec.data || [], layout, {
      responsive: true,
      displayModeBar: showModeBar,
    });
  }

  function resizeVisiblePlots() {
    if (typeof Plotly === "undefined") return;
    $$(".plotly-box").forEach((box) => {
      if (box.offsetParent !== null && box.data) {
        try {
          Plotly.Plots.resize(box);
        } catch (_) {}
      }
    });
  }

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => resizeVisiblePlots());
    window.addEventListener("DOMContentLoaded", () => {
      $$(".plotly-box").forEach((b) => ro.observe(b));
    });
  }

  function renderTable(containerId, rows, preferredCols = null) {
    const wrap = document.getElementById(containerId);
    if (!wrap) return;
    if (!rows || rows.length === 0) {
      wrap.innerHTML = `<div class="card-desc">No rows available.</div>`;
      return;
    }
    const cols = preferredCols || Object.keys(rows[0]);
    const headHtml = cols.map((c) => `<th>${esc(c)}</th>`).join("");
    const bodyHtml = rows
      .map(
        (r) =>
          `<tr>${cols
            .map((c) => {
              const v = r[c];
              return `<td>${v === null || v === undefined ? "--" : esc(v)}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
    wrap.innerHTML = `<table class="bento-table"><thead><tr>${headHtml}</tr></thead><tbody>${bodyHtml}</tbody></table>`;
  }

  async function fetchJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // ---------- Sidebar Navigation ----------
  function switchView(viewId) {
    state.activeView = viewId;
    $$(".nav-item[data-view]").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.view === viewId)
    );
    $$(".page-view").forEach((sec) => {
      const match = sec.id === `view-${viewId}`;
      sec.classList.toggle("hidden", !match);
      sec.classList.toggle("active", match);
    });
    requestAnimationFrame(() => setTimeout(resizeVisiblePlots, 60));

    if (viewId === "hyperlocal" && !state.hyperlocalLoaded) loadHyperlocal(false);
    if (viewId === "weather" && !state.weatherLoaded) loadWeather(false);
    if (viewId === "sat" && !state.satConfig) loadSatelliteConfig();
    if (viewId === "cooling" && !state.coolingLoaded) loadCoolingConfig();
    if (viewId === "gases" && !state.gasConfig) loadGasConfig();
    if (viewId === "methane" && !state.methConfig) loadMethaneConfig();
    if (viewId === "chat") {
      if (!state.chatConfig) loadChatConfig();
      renderChatMessages();
    }
  }

  function setPmView(mode) {
    state.pmView = mode;
    $$("[data-pm-view]").forEach((b) =>
      b.classList.toggle("active", b.dataset.pmView === mode)
    );
    const grid = $("#pm-charts-grid");
    const c25 = $("#pm25-slot");
    const c10 = $("#pm10-slot");
    grid.classList.toggle("single", mode !== "both");
    show(c25, mode === "both" || mode === "pm25");
    show(c10, mode === "both" || mode === "pm10");
    requestAnimationFrame(() => setTimeout(resizeVisiblePlots, 60));
  }

  function applyHistWindowToChart(containerId, win) {
    const el = document.getElementById(containerId);
    if (!el || !el.layout || typeof Plotly === "undefined") return;
    const ranges = el.layout.meta && el.layout.meta.hist_ranges;
    if (!ranges || !ranges[win]) return;
    Plotly.relayout(el, {
      "xaxis.range": ranges[win],
      "xaxis.autorange": false,
    });
  }

  function setHistWindow(win) {
    state.histWindow = win === "7d" ? "7d" : "48h";
    $$("[data-hist-win]").forEach((b) =>
      b.classList.toggle("active", b.dataset.histWin === state.histWindow)
    );
    applyHistWindowToChart("chart-pm25", state.histWindow);
    applyHistWindowToChart("chart-pm10", state.histWindow);
  }

  // ---------- View 1: Station Air Quality ----------
  async function loadStationsAndInitial(forceRefresh = false) {
    const alerts = $("#aq-alerts");
    alerts.innerHTML = "";
    show($("#aq-station-loading"), true);
    try {
      const q = forceRefresh ? "?refresh=1" : "";
      const sResp = await fetchJson(`/api/air-quality/stations${q}`);
      state.stations = sResp.stations || [];
      const sel = $("#aq-station-select");
      if (state.stations.length === 0) {
        sel.innerHTML = `<option value="">No active Bengaluru stations (last 24h)</option>`;
        alerts.innerHTML = `<div class="alert-box error">No Bengaluru stations reported both PM2.5 and PM10 in the last 24 hours.</div>`;
        show($("#aq-station-loading"), false);
        return;
      }
      sel.innerHTML = state.stations
        .map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`)
        .join("");
      if (!state.selectedStationId || !state.stations.some((s) => String(s.id) === String(state.selectedStationId))) {
        state.selectedStationId = state.stations[0].id;
      }
      sel.value = String(state.selectedStationId);
      await loadStationForecast(state.selectedStationId, forceRefresh);
    } catch (err) {
      alerts.innerHTML = `<div class="alert-box error">${esc(err.message)}</div>`;
      show($("#aq-station-loading"), false);
    }
  }

  function setBadgeTone(el, aqi) {
    if (!el) return;
    if (aqi === null || aqi === undefined) el.className = "badge-pill neutral";
    else if (aqi <= 100) el.className = "badge-pill positive";
    else el.className = "badge-pill negative";
  }

  function applyBacktestPayload(bt) {
    if (bt && bt.pending) {
      $("#kpi-mae-val").textContent = "Computing...";
      $("#kpi-mae-badge").textContent = "Running";
      $("#kpi-mae-badge").className = "badge-pill neutral";
      $("#kpi-mae-sub").textContent = "5 × 48h rolling windows";
      $("#aq-bt-sub").textContent = "Computing...";
      $("#aq-bt-table-wrap").innerHTML = `<div class="card-desc">Running Chronos-Bolt backtest windows...</div>`;
      return;
    }

    if (bt && bt.ok) {
      const s = bt.summary;
      const pct = s.pm25_improvement_pct;
      $("#kpi-mae-val").textContent = `${s.chronos_pm25_mae.toFixed(1)} µg/m³`;
      $("#kpi-mae-badge").textContent = `${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%`;
      $("#kpi-mae-badge").className = `badge-pill ${pct >= 0 ? "positive" : "negative"}`;
      $("#kpi-mae-sub").textContent = `PM10 MAE: ${s.chronos_pm10_mae.toFixed(1)} µg/m³`;

      show($("#aq-bt-tiles"), true);
      show($("#aq-bt-error"), false);
      $("#aq-bt-sub").textContent = `${bt.num_windows} × 48h windows`;
      $("#bt-c25").textContent = s.chronos_pm25_mae.toFixed(2);
      $("#bt-b25").textContent = s.baseline_pm25_mae.toFixed(2);
      $("#bt-c10").textContent = s.chronos_pm10_mae.toFixed(2);
      $("#bt-b10").textContent = s.baseline_pm10_mae.toFixed(2);

      if (bt.windows && bt.windows.length > 0) {
        const rows = bt.windows.map((w) => {
          const c25 = Number(w.chronos_pm25_mae);
          const b25 = Number(w.baseline_pm25_mae);
          const c10 = Number(w.chronos_pm10_mae);
          const b10 = Number(w.baseline_pm10_mae);
          return {
            "Window (IST)": String(w["Window Start (IST)"]).slice(5, 16),
            "PM2.5 C/B": `${c25.toFixed(1)} / ${b25.toFixed(1)} ${c25 <= b25 ? "↓" : "↑"}`,
            "PM10 C/B": `${c10.toFixed(1)} / ${b10.toFixed(1)} ${c10 <= b10 ? "↓" : "↑"}`,
          };
        });
        renderTable("aq-bt-table-wrap", rows);
      }
    } else {
      $("#kpi-mae-val").textContent = "Skipped";
      $("#kpi-mae-badge").textContent = "Low data";
      $("#kpi-mae-badge").className = "badge-pill neutral";
      $("#kpi-mae-sub").textContent = (bt && bt.error) || "Need longer history";
      show($("#aq-bt-tiles"), false);
      const btErr = $("#aq-bt-error");
      btErr.textContent = `Backtest skipped: ${(bt && bt.error) || "Insufficient data"}`;
      show(btErr, true);
      $("#aq-bt-table-wrap").innerHTML = `<div class="card-desc">No backtest windows available for this station.</div>`;
    }
  }

  async function loadStationForecast(stationId, forceRefresh = false) {
    const alerts = $("#aq-alerts");
    show($("#aq-station-loading"), true);
    try {
      const q = `?station_id=${encodeURIComponent(stationId)}&include_backtest=0${forceRefresh ? "&refresh=1" : ""}`;
      const d = await fetchJson(`/api/air-quality/station${q}`);
      state.stationLoaded = true;
      $("#device-pill").textContent = `Device: ${d.device}`;

      const msgs = (d.warnings || []).map((w) => `<div class="alert-box warn">${esc(w)}</div>`);
      if (d.early_warning_alert) {
        msgs.push(`<div class="alert-box error">${esc(d.early_warning_alert)}</div>`);
      }
      alerts.innerHTML = msgs.join("");

      const fr = d.freshness;
      const aqi = d.current_aqi_card;
      const c = d.completeness;
      const bt = d.backtest;

      // Top 5 KPIs
      $("#kpi-aqi-val").textContent = aqi.display_val;
      $("#kpi-aqi-badge").textContent = aqi.aqi !== null ? aqi.category : "Insufficient";
      setBadgeTone($("#kpi-aqi-badge"), aqi.aqi);
      $("#kpi-aqi-sub").textContent = `As of ${fr.last_ist}`;

      $("#kpi-pm25-val").textContent = aqi.curr_pm25_str;
      $("#kpi-pm25-badge").textContent = fr.is_stale ? `${fr.age_hours}h old` : "Recent";
      $("#kpi-pm25-badge").className = `badge-pill ${fr.is_stale ? "negative" : "positive"}`;
      $("#kpi-pm25-sub").textContent = aqi.avg24_pm25_str;

      $("#kpi-pm10-val").textContent = aqi.curr_pm10_str;
      $("#kpi-pm10-badge").textContent = `${fr.pm10_7d_pct}% 7d`;
      $("#kpi-pm10-badge").className = `badge-pill ${fr.pm10_7d_pct >= 70 ? "positive" : "neutral"}`;
      $("#kpi-pm10-sub").textContent = aqi.avg24_pm10_str;

      const avg7d = ((fr.pm25_7d_pct + fr.pm10_7d_pct) / 2).toFixed(1);
      $("#kpi-comp-val").textContent = `${fr.pm25_7d_pct}%`;
      $("#kpi-comp-badge").textContent = `Avg ${avg7d}%`;
      $("#kpi-comp-badge").className = `badge-pill ${Number(avg7d) >= 75 ? "positive" : "negative"}`;
      $("#kpi-comp-sub").textContent = `PM10: ${fr.pm10_7d_pct}% (gaps shaded)`;

      applyBacktestPayload(bt);

      // Middle-Left Wide Trajectory Card
      $("#aq-section-title").textContent = `PM2.5 & PM10 Forecast — ${d.selected_station.name}`;
      $("#aq-elapsed-text").textContent = fr.elapsed_pill;
      $("#hdr-pm25-num").textContent = aqi.curr_pm25_str;
      $("#hdr-pm10-num").textContent = aqi.curr_pm10_str;
      $("#pm25-subhead").textContent = `PM2.5 Trajectory (µg/m³) • 7d: ${fr.pm25_7d_pct}%`;
      $("#pm10-subhead").textContent = `PM10 Trajectory (µg/m³) • 7d: ${fr.pm10_7d_pct}%`;

      Promise.resolve(renderPlotly("chart-pm25", d.fig_pm25)).then(() => {
        if (state.histWindow !== "48h") applyHistWindowToChart("chart-pm25", state.histWindow);
      });
      Promise.resolve(renderPlotly("chart-pm10", d.fig_pm10)).then(() => {
        if (state.histWindow !== "48h") applyHistWindowToChart("chart-pm10", state.histWindow);
      });

      // Middle-Right: 7-Day Vertical Pill Bars + Outlook
      $("#conv-elapsed-num").textContent = `${fr.elapsed_steps}/48h`;
      $("#conv-ew-pill").textContent = d.alert_card.pill;
      const days = fr.daily_completeness_7d || [];
      $("#daily-pill-bars").innerHTML = days
        .map(
          (item) => `
            <div class="pbar-col">
              <span class="pbar-pct">${Math.round(item.pct)}%</span>
              <div class="pbar-track">
                <div class="pbar-fill" style="height:${Math.max(4, item.pct)}%"></div>
              </div>
              <span class="pbar-day">${esc(item.day)}</span>
              <span class="pbar-date">${esc(item.date)}</span>
            </div>`
        )
        .join("");

      const ew = d.alert_card;
      const ewBanner = $("#aq-ew-banner");
      ewBanner.style.background = ew.bg;
      ewBanner.style.color = ew.fg;
      $("#aq-ew-title").textContent = ew.title;
      $("#aq-ew-badge").textContent = ew.pill;
      $("#aq-ew-body").textContent = ew.body;

      // Bottom-Left: Semi-Circle SVG AQI Gauge
      $("#aq-aqi-title").textContent = aqi.title;
      const arc = $("#aqi-gauge-arc");
      const maxArc = 314.16;
      const pctGauge = aqi.aqi !== null ? Math.min(1.0, Math.max(0.05, aqi.aqi / 500.0)) : 0.0;
      arc.setAttribute("stroke-dashoffset", String(maxArc * (1.0 - pctGauge)));
      arc.style.stroke = aqi.aqi !== null ? aqi.bg : "#d1d5db";
      $("#gauge-aqi-num").textContent = aqi.display_val;
      $("#gauge-aqi-num").style.fontSize = aqi.aqi === null ? "16px" : "28px";
      $("#gauge-aqi-cat").textContent = aqi.category;
      $("#aq-dom-poll").textContent = aqi.dominant_pollutant;
      $("#aq-sub-indices").textContent = `${aqi.pm25_sub_index} / ${aqi.pm10_sub_index}`;

      const totH = Math.max(1, c.total_hours);
      const validDirect = Math.max(0, c.valid_pm25_hours - c.pm25_interp_3h);
      const pValid = (100 * validDirect) / totH;
      const pInterp = (100 * c.pm25_interp_3h) / totH;
      const pGap = Math.max(0, 100 - pValid - pInterp);
      $("#seg-valid").style.width = `${pValid.toFixed(1)}%`;
      $("#seg-interp").style.width = `${pInterp.toFixed(1)}%`;
      $("#seg-gap").style.width = `${pGap.toFixed(1)}%`;

      $("#comp-legend-grid").innerHTML = `
        <div class="legend-row"><span class="legend-left"><i class="legend-dot" style="background:#22c55e"></i>30d PM2.5 Valid</span><span class="legend-val">${c.valid_pm25_hours}/${c.total_hours}h</span></div>
        <div class="legend-row"><span class="legend-left"><i class="legend-dot" style="background:#10b981"></i>30d PM10 Valid</span><span class="legend-val">${c.valid_pm10_hours}/${c.total_hours}h</span></div>
        <div class="legend-row"><span class="legend-left"><i class="legend-dot" style="background:#60a5fa"></i>Interpolated &le;3h</span><span class="legend-val">${c.pm25_interp_3h}h / ${c.pm10_interp_3h}h</span></div>
        <div class="legend-row"><span class="legend-left"><i class="legend-dot" style="background:#f59e0b"></i>Gaps &gt;3h</span><span class="legend-val">${c.pm25_gaps_gt3h}h / ${c.pm10_gaps_gt3h}h</span></div>
      `;

      setTimeout(resizeVisiblePlots, 60);

      // Fetch backtest asynchronously if deferred
      if (bt && bt.pending) {
        fetchJson(`/api/air-quality/backtest?station_id=${encodeURIComponent(stationId)}${forceRefresh ? "&refresh=1" : ""}`)
          .then((btResp) => applyBacktestPayload(btResp.backtest))
          .catch(() => {});
      }
    } catch (err) {
      alerts.innerHTML = `<div class="alert-box error">${esc(err.message)}</div>`;
    } finally {
      show($("#aq-station-loading"), false);
    }
  }

  // ---------- View 2: Hyperlocal & Hotspots ----------
  async function loadHyperlocal(forceRefresh = false) {
    show($("#hyp-loading"), true);
    $("#hyp-alerts").innerHTML = "";
    try {
      const sel = $("#hyp-area-select");
      const chosen = sel.value || "";
      const params = new URLSearchParams();
      if (chosen) params.set("area", chosen);
      if (chosen === "Custom Coordinates") {
        params.set("lat", $("#hyp-lat").value);
        params.set("lon", $("#hyp-lon").value);
      }
      params.set("cone_hours", String(state.hypConeHours));
      if (forceRefresh) params.set("refresh", "1");

      const d = await fetchJson(`/api/air-quality/hyperlocal?${params.toString()}`);
      state.hyperlocalLoaded = true;

      if (sel.options.length === 0) {
        const opts = [...d.neighbourhoods, "Custom Coordinates"];
        sel.innerHTML = opts.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
        sel.value = opts[0];
        populateRouteCompareSelects(d.neighbourhoods);
      }
      if (sel.value !== "Custom Coordinates") {
        $("#hyp-lat").value = d.target_lat.toFixed(4);
        $("#hyp-lon").value = d.target_lon.toFixed(4);
      }
      if (!d.ok) {
        show($("#hyp-content"), false);
        $("#hyp-alerts").innerHTML = `<div class="alert-box warn">${esc(d.error)}</div>`;
        return;
      }

      show($("#hyp-content"), true);
      const ic = d.idw_card;
      $("#hyp-aqi-val").textContent = ic.aqi_str;
      $("#hyp-aqi-cat").textContent = ic.category;
      setBadgeTone($("#hyp-aqi-cat"), ic.aqi);
      $("#hyp-card-title").textContent = `Target: ${d.target_label}`;
      $("#hyp-pm25-val").textContent = ic.est_pm25;
      $("#hyp-pm10-val").textContent = ic.est_pm10;
      $("#hyp-conf-label").textContent = d.confidence.label;
      $("#hyp-conf-dist").textContent = `${d.nearest_distance_km} km`;
      $("#hyp-conf-note").textContent = `Nearest: ${d.nearest_station}`;

      renderPlotly("chart-hyp-map", d.fig_map);
      applyHypBasemap();
      if (d.fig_idw) renderPlotly("chart-hyp-idw", d.fig_idw);
      renderConeBanner("#hyp-cone-banner", d.downwind_cone, "PM Hotspot Drift");
      renderTable("hyp-weights-table", d.weights_table);
      renderTable("hyp-hotspots-table", d.hotspots_table);
      renderTable("hyp-blind-table", d.blind_spots_table);
      if (!state.routeLoaded) loadRouteCompare(forceRefresh);
      setTimeout(resizeVisiblePlots, 60);
    } catch (err) {
      $("#hyp-alerts").innerHTML = `<div class="alert-box error">${esc(err.message)}</div>`;
    } finally {
      show($("#hyp-loading"), false);
    }
  }

  function renderConeBanner(selector, cone, label) {
    const el = $(selector);
    if (!el) return;
    if (!cone || !cone.available) {
      show(el, false);
      return;
    }
    const exp = cone.exposed_neighbourhoods || [];
    const expTxt = exp.length > 0
      ? exp.slice(0, 4).map((e) => `<b>${esc(e.neighbourhood)}</b> (${e.distance_km} km, ~${e.eta_hours}h)`).join(", ")
      : "No listed neighbourhood inside this cone";
    el.className = "alert-box info";
    el.innerHTML =
      `<strong>${esc(label)} (${cone.hours_ahead}h Wind Cone):</strong> Origin <b>${esc(cone.origin_name)}</b> &bull; ` +
      `Wind <code>${cone.wind_speed_kmh} km/h &rarr; ${esc(cone.toward_compass)}</code> (reach ${cone.reach_km} km) &bull; ` +
      `Downwind areas: ${expTxt}.`;
    show(el, true);
  }

  function populateRouteCompareSelects(areas) {
    if (!areas || areas.length < 2) return;
    const opts = areas.map((a) => `<option value="${esc(a)}">${esc(a)}</option>`).join("");
    ["#cmp-area-1", "#cmp-area-2", "#cmp-area-3", "#route-origin", "#route-dest"].forEach((id) => {
      const s = $(id);
      if (s && s.options.length === 0) s.innerHTML = opts;
    });
    if ($("#cmp-area-1")) $("#cmp-area-1").value = areas[0];
    if ($("#cmp-area-2")) $("#cmp-area-2").value = areas[1] || areas[0];
    if ($("#cmp-area-3")) $("#cmp-area-3").value = areas[2] || areas[0];
    if ($("#route-origin")) $("#route-origin").value = areas[0];
    if ($("#route-dest")) $("#route-dest").value = areas[2] || areas[1] || areas[0];
  }

  async function loadRouteCompare(forceRefresh = false) {
    if (!$("#route-origin") || !$("#route-origin").value) return;
    try {
      const d = await fetchJson("/api/air-quality/route-compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          areas: [$("#cmp-area-1").value, $("#cmp-area-2").value, $("#cmp-area-3").value],
          origin: $("#route-origin").value,
          destination: $("#route-dest").value,
          force_refresh: forceRefresh,
        }),
      });
      if (!d.ok) return;
      state.routeLoaded = true;
      const cmpRows = (d.comparison || []).map((r) => ({
        Neighbourhood: r.neighbourhood,
        "PM2.5": r.est_pm25 !== null ? `${r.est_pm25} µg/m³` : "N/A",
        "PM10": r.est_pm10 !== null ? `${r.est_pm10} µg/m³` : "N/A",
        "Est. AQI": r.est_aqi !== null ? `${r.est_aqi} (${r.category})` : "N/A",
        "48h Peak AQI": r.peak_48h_aqi !== null ? r.peak_48h_aqi : "N/A",
        "Best 3h Window": r.best_3h_window,
        Sensor: `${r.distance_km} km`,
      }));
      renderTable("hyp-compare-table", cmpRows);

      const rt = d.route;
      const sumBox = $("#hyp-route-summary");
      const best = rt.best_departure_window;
      const worst = rt.worst_departure_window;
      sumBox.innerHTML =
        `<b>Corridor:</b> ${esc(rt.origin)} &rarr; ${esc(rt.destination)} (<code>${rt.distance_km} km</code>, 7 waypoints) &bull; ` +
        `<b>Current Route Avg:</b> AQI <code>${rt.current_avg_aqi ?? "N/A"}</code> (${rt.current_avg_pm25 ?? "N/A"} µg/m³ PM2.5)<br>` +
        (best ? `<b>Cleanest 3h Departure Window:</b> ${esc(best.start_ist)} &rarr; ${esc(best.end_ist)} (Avg PM2.5: <code>${best.avg_pm25} µg/m³</code>)` : "") +
        (worst ? ` &bull; <b>Avoid:</b> ${esc(worst.start_ist)} (${worst.avg_pm25} µg/m³)` : "");
      show(sumBox, true);
      if (d.fig_route) renderPlotly("chart-hyp-route", d.fig_route);
      setTimeout(resizeVisiblePlots, 60);
    } catch (_) {}
  }

  // ---------- View 3: Weather & Advisories ----------
  async function loadWeather(forceRefresh = false) {
    show($("#wx-loading"), true);
    $("#wx-warnings").innerHTML = "";
    try {
      const q = `?station_id=${encodeURIComponent(state.selectedStationId || "")}${forceRefresh ? "&refresh=1" : ""}`;
      const d = await fetchJson(`/api/air-quality/weather${q}`);
      state.weatherLoaded = true;
      show($("#wx-content"), true);
      $("#wx-station-pill").textContent = `Station: ${d.station_short}`;

      if (d.weather_error) {
        $("#wx-warnings").innerHTML += `<div class="alert-box warn">Weather context unavailable: ${esc(d.weather_error)}</div>`;
      }
      if (d.weather && d.weather.cache_warning) {
        $("#wx-warnings").innerHTML += `<div class="alert-box warn">${esc(d.weather.cache_warning)}</div>`;
      }

      if (d.weather) {
        const w = d.weather;
        $("#wx-disp-level").textContent = w.dispersion.level;
        $("#wx-disp-wind").textContent = `${w.wind_speed_kmh} km/h ${w.wind_dir}`;
        $("#wx-disp-summary").textContent = w.dispersion.summary;
        $("#wx-temp").textContent = `${w.temperature_c} °C`;
        $("#wx-station-short").textContent = `At ${w.station_short}`;
        $("#wx-rh").textContent = `${w.humidity_pct}%`;
        $("#wx-precip").textContent = `Precip: ${w.precip_mm} mm/h`;
        if (d.fig_weather) renderPlotly("chart-wx-pm", d.fig_weather);
      }

      $("#wx-peak-hrs").textContent = d.peak_hours_str || "N/A";
      const best = d.best_outdoor_window;
      const worst = d.worst_exposure_window;
      $("#wx-best-win").innerHTML = best
        ? `<b>${esc(best.start_ist)}</b> &rarr; <b>${esc(best.end_ist)}</b> &bull; Avg PM2.5: <b>${best.avg_pm25} µg/m³</b>, PM10: <b>${best.avg_pm10} µg/m³</b>`
        : "Not enough future forecast hours.";
      $("#wx-worst-win").innerHTML = worst
        ? `<b>${esc(worst.start_ist)}</b> &rarr; <b>${esc(worst.end_ist)}</b> &bull; Avg PM2.5: <b>${worst.avg_pm25} µg/m³</b>, PM10: <b>${worst.avg_pm10} µg/m³</b>`
        : "Not enough future forecast hours.";

      $("#wx-planner-title").textContent = `City planner diurnal profile — ${d.station_short}`;
      if (d.fig_diurnal) renderPlotly("chart-wx-diurnal", d.fig_diurnal);
      setTimeout(resizeVisiblePlots, 60);
    } catch (err) {
      $("#wx-warnings").innerHTML = `<div class="alert-box error">${esc(err.message)}</div>`;
    } finally {
      show($("#wx-loading"), false);
    }
  }

  // ---------- View 4: Satellite View ----------
  async function loadSatelliteConfig() {
    try {
      const cfg = await fetchJson("/api/satellite/config");
      state.satConfig = cfg;
      show($("#sat-error"), false);
      $("#sat-preset").innerHTML = cfg.presets.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("");
    } catch (err) {
      const er = $("#sat-error");
      er.textContent = err.message;
      show(er, true);
    }
  }

  async function runSatellite(forceRefresh = false) {
    if (!state.satConfig) await loadSatelliteConfig();
    show($("#sat-loading"), true);
    show($("#sat-error"), false);
    show($("#sat-empty"), false);
    try {
      const d = await fetchJson("/api/satellite/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset: $("#sat-preset").value,
          max_cloud_pct: Number($("#sat-cloud").value),
          lookback_days: Number($("#sat-lookback").value),
          force_refresh: forceRefresh,
        }),
      });
      const m = d.data;
      if ($("#sat-source-badge") && m.gee_project) {
        $("#sat-source-badge").textContent = `GEE: ${m.gee_project}`;
      }
      $("#sat-acq-ist").textContent = m.acquisition_ist;
      $("#sat-acq-utc").textContent = `UTC: ${m.acquisition_utc.slice(0, 19)}Z`;
      $("#sat-age").textContent = m.image_age;
      $("#sat-cloud-res").textContent = `${Number(m.cloud_pct).toFixed(1)}%`;
      $("#sat-cloud-filter").textContent = `< ${$("#sat-cloud").value}%`;
      $("#sat-mgrs").textContent = m.mgrs_tile;
      $("#sat-radius").textContent = `${(m.radius_m / 1000).toFixed(1)} km`;
      $("#sat-center-foot").textContent = `${m.center_lat.toFixed(4)}, ${m.center_lon.toFixed(4)}`;

      $("#sat-img").src = m.image_data_uri;
      $("#sat-img-caption").textContent = `${m.preset} — Fetched from Google Earth Engine (${m.dataset} B4/B3/B2)`;
      $("#sat-meta-title").textContent = `${m.preset} Provenance`;
      $("#sat-extra-meta").innerHTML =
        `<b>Google Earth Engine Project:</b> <code>${esc(m.gee_project || "configured")}</code><br>` +
        `<b>Scene ID:</b> <code>${esc(m.scene_id)}</code><br>` +
        `<b>Dataset:</b> <code>${esc(m.dataset)}</code> (~5d Sentinel-2 orbital overpass)<br>` +
        `<b>Center Coordinates:</b> ${m.center_lat.toFixed(4)}, ${m.center_lon.toFixed(4)}`;
      show($("#sat-result"), true);
    } catch (err) {
      show($("#sat-result"), false);
      const er = $("#sat-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#sat-loading"), false);
    }
  }

  // ---------- View 5: Trace Gases ----------
  const CUSTOM_GAS_PRESET = "Custom Area (Click Map / Coords)";

  function previewCircleOnPlot(containerId, lat, lon, radiusKm) {
    const el = document.getElementById(containerId);
    if (!el || !el.data || typeof Plotly === "undefined") return;
    const roiIdx = el.data.findIndex((t) => t.meta === "roi_ring");
    if (roiIdx < 0) return;
    const dLat = radiusKm / 111.32;
    const dLon = radiusKm / (111.32 * Math.max(0.1, Math.cos((lat * Math.PI) / 180)));
    const lats = [];
    const lons = [];
    for (let i = 0; i <= 72; i++) {
      const a = (2 * Math.PI * i) / 72;
      lats.push(lat + dLat * Math.sin(a));
      lons.push(lon + dLon * Math.cos(a));
    }
    Plotly.restyle(el, { lat: [lats], lon: [lons], "line.color": "rgba(255, 255, 255, 0.92)", "line.width": 2.4 }, [roiIdx]);
  }

  function hookMapLibreClick(containerId, onMapClick) {
    const el = document.getElementById(containerId);
    if (!el) return;
    let tries = 0;
    const attempt = () => {
      const m = el._fullLayout && el._fullLayout.map && el._fullLayout.map._subplot && el._fullLayout.map._subplot.map;
      if (m) {
        if (!m._vayunetraClickHooked) {
          m._vayunetraClickHooked = true;
          m.getCanvas().style.cursor = "crosshair";
          m.on("click", (ev) => {
            if (!ev || !ev.lngLat) return;
            onMapClick(ev.lngLat.lat, ev.lngLat.lng);
          });
        }
        return;
      }
      if (tries < 24) {
        tries += 1;
        setTimeout(attempt, 120);
      }
    };
    attempt();
  }

  function bindGasMapClickHandler() {
    hookMapLibreClick("chart-gas-map", (lat, lon) => {
      const clickLat = Number(lat).toFixed(4);
      const clickLon = Number(lon).toFixed(4);
      const radKm = Number($("#gas-custom-rad").value || 10);
      $("#gas-preset").value = CUSTOM_GAS_PRESET;
      show($("#gas-custom-bar"), true);
      $("#gas-custom-lat").value = clickLat;
      $("#gas-custom-lon").value = clickLon;
      previewCircleOnPlot("chart-gas-map", Number(clickLat), Number(clickLon), radKm);
      runGasAnalysis(false);
    });
  }

  function bindMethMapClickHandler() {
    hookMapLibreClick("chart-meth-scr-map", (lat, lon) => {
      const clickLat = Number(lat).toFixed(4);
      const clickLon = Number(lon).toFixed(4);
      $("#meth-rec-site").value = "Custom Coordinates (Lat / Lon)";
      show($("#methane-rec-custom"), true);
      $("#meth-rec-name").value = `Custom (${clickLat}, ${clickLon})`;
      $("#meth-rec-lat").value = clickLat;
      $("#meth-rec-lon").value = clickLon;
      updateRecentCaption();
      previewCircleOnPlot("chart-meth-scr-map", Number(clickLat), Number(clickLon), 12);
      show($("#meth-result"), false);
      setPendingPlumeStatus(
        `Moved target to ${clickLat}, ${clickLon} — click "Scan Gas Map + Plume AI" to check for methane plumes here.`
      );
      loadRecentScreeningMap();
    });
  }

  async function loadGasConfig() {
    try {
      const cfg = await fetchJson("/api/gases/config");
      state.gasConfig = cfg;
      show($("#gas-error"), false);
      $("#gas-disclaimer").textContent = cfg.disclaimer;
      $("#gas-select").innerHTML = Object.entries(cfg.gases)
        .map(([k, info]) => `<option value="${esc(k)}">${esc(k)} — ${esc(info.name.split("(")[0].trim())}</option>`)
        .join("");
      const presets = [...cfg.presets, CUSTOM_GAS_PRESET];
      $("#gas-preset").innerHTML = presets.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("");
    } catch (err) {
      const er = $("#gas-error");
      er.textContent = err.message;
      show(er, true);
    }
  }

  function fmtGas(val, unit) {
    if (val === null || val === undefined || Number.isNaN(val)) return "N/A";
    const v = Number(val);
    if (unit === "ppb") return `${v.toFixed(1)} ppb`;
    if (Math.abs(v) >= 0.001 || v === 0) return `${v.toFixed(4)} ${unit}`;
    return `${v.toExponential(3)} ${unit}`;
  }

  async function runGasAnalysis(forceRefresh = false) {
    if (!state.gasConfig) await loadGasConfig();
    const presetVal = $("#gas-preset").value;
    const isCustom = presetVal === CUSTOM_GAS_PRESET;
    show($("#gas-custom-bar"), isCustom);

    show($("#gas-loading"), true);
    $("#gas-loading-text").textContent = isCustom
      ? `Moving Sentinel-5P scan circle to ${$("#gas-custom-lat").value}, ${$("#gas-custom-lon").value} (${$("#gas-custom-rad").value} km) and querying Google Earth Engine...`
      : "Querying Sentinel-5P column history (12 months + 30-day prior baseline) & spatial map...";
    show($("#gas-error"), false);
    show($("#gas-empty"), false);
    try {
      const payload = {
        gas: $("#gas-select").value,
        preset: presetVal,
        z_thresh: Number($("#gas-z").value),
        force_refresh: forceRefresh,
      };
      if (isCustom) {
        payload.custom_lat = Number($("#gas-custom-lat").value);
        payload.custom_lon = Number($("#gas-custom-lon").value);
        payload.custom_radius_km = Number($("#gas-custom-rad").value);
      }
      const d = await fetchJson("/api/gases/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const m = d.data;
      const u = m.unit;
      $("#gas-card-title").textContent = `${m.name} — ${m.preset_name}`;
      $("#gas-pass-pill").textContent = `${m.latest_observation_date}`;
      $("#gas-kpi-latest").textContent = fmtGas(m.latest_valid_val, u);
      $("#gas-kpi-latest-sub").textContent = `Observed ${m.latest_valid_date || "N/A"}`;
      $("#gas-kpi-map").textContent = fmtGas(m.map_mean_val, u);
      $("#gas-kpi-map-sub").textContent = `${m.map_window_start} to ${m.map_window_end}`;
      $("#gas-kpi-cov").textContent = `${Number(m.mean_valid_coverage_pct).toFixed(1)}% avg`;
      $("#gas-kpi-cov-sub").textContent = `Valid: ${m.display_valid_days}/${m.display_total_days} days`;
      $("#gas-map-cov-pill").textContent = `Map: ${Number(m.map_valid_coverage_pct).toFixed(1)}%`;
      $("#gas-kpi-unusual-lbl").textContent = `Unusual Days (|z| ≥ ${Number(m.z_thresh).toFixed(1)})`;
      $("#gas-kpi-unusual").textContent = String(m.unusual_days_count);
      $("#gas-qa-note").innerHTML = `<b>Band:</b> <code>${esc(m.band)}</code> &bull; <b>Quality Filter:</b> ${esc(m.qa_note)}`;
      $("#gas-ts-win-pill").textContent = `${m.display_start_date} to ${m.display_end_date}`;

      show($("#gas-result"), true);
      Promise.resolve(renderPlotly("chart-gas-map", d.fig_map, false)).then(() => {
        if (state.gasBasemap === "osm") applyRadarOverlayBasemap("chart-gas-map", "osm");
        startRadarAnimation("chart-gas-map");
        bindGasMapClickHandler();
      });
      renderPlotly("chart-gas-ts", d.fig_timeseries, true);

      const rows = (d.unusual_rows || []).slice().reverse().map((r) => ({
        "Date (UTC)": r.date,
        [`Value (${u})`]: fmtGas(r.val, u),
        [`Prior 30d Median (${u})`]: fmtGas(r.baseline_median, u),
        "MAD z-score": r.mad_z_score !== null ? Number(r.mad_z_score).toFixed(2) : "--",
        "Valid Pixels": `${Number(r.coverage_pct).toFixed(1)}%`,
        Flag: r.anomaly_status,
      }));
      $("#gas-unusual-summary").textContent = `Unusual days (${rows.length} flagged)`;
      renderTable("gas-unusual-table", rows);
      setTimeout(resizeVisiblePlots, 60);
    } catch (err) {
      show($("#gas-result"), false);
      const er = $("#gas-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#gas-loading"), false);
    }
  }

  // ---------- View 6: Methane Plumes ----------
  function updateVerifiedSceneCaption() {
    if (!state.methConfig || state.methMode !== "verified") return;
    const slug = $("#meth-verified-select").value;
    const s = state.methConfig.verified_scenes.find((x) => x.slug === slug);
    if (!s) return;
    $("#meth-scene-caption").innerHTML =
      `Real location: <b>${esc(s.country)} — ${esc(s.location_name)}</b> (${s.lat.toFixed(4)}, ${s.lon.toFixed(4)}) &bull; ` +
      `Satellite: <code>${esc(s.satellite)}</code> &bull; Wind: <code>U=${s.wind_u.toFixed(2)}, V=${s.wind_v.toFixed(2)} m/s</code> &bull; Clear: <code>${s.percentage_clear.toFixed(1)}%</code>`;
  }

  function updateRecentCaption() {
    if (!state.methConfig || state.methMode !== "recent") return;
    const val = $("#meth-rec-site").value;
    const isCustom = val === "Custom Coordinates (Lat / Lon)";
    show($("#methane-rec-custom"), isCustom);
    if (!isCustom) {
      const coords = state.methConfig.recent_sites[val];
      $("#meth-scene-caption").innerHTML = `Center: <code>${coords.lat.toFixed(4)}, ${coords.lon.toFixed(4)}</code> (2 km &times; 2 km Sentinel-2 10m ROI)`;
    } else {
      $("#meth-scene-caption").textContent = "Enter custom latitude & longitude (2 km × 2 km Sentinel-2 10m ROI).";
    }
  }

  function switchMethaneMode(mode) {
    state.methMode = mode;
    $$("[data-methane-mode]").forEach((b) =>
      b.classList.toggle("active", b.dataset.methaneMode === mode)
    );
    show($("#methane-ctrl-verified"), mode === "verified");
    show($("#methane-ctrl-recent"), mode === "recent");
    show($("#methane-upload-form"), mode === "upload");
    show($("#methane-rec-custom"), mode === "recent" && $("#meth-rec-site").value === "Custom Coordinates (Lat / Lon)");
    show($("#meth-screening-section"), mode === "recent");
    show($("#meth-error"), false);
    show($("#meth-verdict-banner"), false);
    show($("#meth-result"), false);
    if (mode === "verified") updateVerifiedSceneCaption();
    else if (mode === "recent") {
      updateRecentCaption();
      setPendingPlumeStatus(
        "Click \"Scan Gas Map + Plume AI\" to check whether a methane plume is present here."
      );
      loadRecentScreeningMap();
    }
    else $("#meth-scene-caption").textContent = "";
  }

  function setPendingPlumeStatus(msg) {
    const banner = $("#meth-verdict-banner");
    if (banner) {
      banner.className = "alert-box info";
      banner.innerHTML = `<strong>Methane Plume Check:</strong> ${esc(msg)}`;
      show(banner, true);
    }
    const box = $("#meth-scr-plume-box");
    if (box) {
      box.className = "plume-status-box pending";
      $("#meth-scr-plume-badge").className = "badge-pill neutral";
      $("#meth-scr-plume-badge").textContent = "Pending";
      $("#meth-scr-plume-text").textContent = msg;
    }
  }

  async function loadMethaneConfig() {
    try {
      const cfg = await fetchJson("/api/methane/config");
      state.methConfig = cfg;
      $("#meth-verified-select").innerHTML = cfg.verified_scenes
        .map((s) => {
          const badge = s.isplume ? "Plume Scene" : "No-Plume";
          return `<option value="${esc(s.slug)}">[${badge}] ${esc(s.country)} — ${esc(s.location_name)} (${esc(s.tile_date.slice(0, 10))})</option>`;
        })
        .join("");

      const recOpts = [...Object.keys(cfg.recent_sites), "Custom Coordinates (Lat / Lon)"];
      $("#meth-rec-site").innerHTML = recOpts.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("");
      switchMethaneMode("verified");
    } catch (err) {
      const er = $("#meth-error");
      er.textContent = err.message;
      show(er, true);
    }
  }

  function applyGtToggle() {
    const el = document.getElementById("chart-meth-sat");
    const chk = $("#meth-gt-toggle");
    if (!el || !el.data || !chk) return;
    const gtIndices = [];
    el.data.forEach((tr, idx) => {
      if (tr.meta === "gt") gtIndices.push(idx);
    });
    if (gtIndices.length > 0) {
      Plotly.restyle(el, { visible: chk.checked ? true : false }, gtIndices);
    }
  }

  function renderMethaneResult(res) {
    show($("#meth-result"), true);
    const recMetaEl = $("#meth-recent-meta");
    if (res.recent_scan_meta) {
      const rm = res.recent_scan_meta;
      recMetaEl.innerHTML =
        `<b>Acquisition Date:</b> ${esc(rm.acquisition_ist)} (<code>${esc(rm.acquisition_utc.slice(0, 19))}Z</code>) &bull; ` +
        `<b>Image Age:</b> ${esc(rm.image_age)}<br>` +
        `<b>Target Scene:</b> <code>${esc(rm.target_tile)}</code> (${rm.percentage_clear.toFixed(1)}% clear) &bull; ` +
        `<b>Background:</b> ${esc(rm.background_date_utc)} (<code>${esc(rm.background_tile)}</code>) &bull; ` +
        `<b>Wind:</b> <code>U=${rm.wind_u.toFixed(2)}, V=${rm.wind_v.toFixed(2)} m/s</code> (${esc(rm.wind_source)})`;
      show(recMetaEl, true);
    } else {
      show(recMetaEl, false);
    }

    const banner = $("#meth-verdict-banner");
    const areaText = Number(res.plume_area_km2) >= 0.01
      ? `${Number(res.plume_area_km2).toFixed(4)} km²`
      : `${Math.round(res.plume_area_m2)} m²`;
    const scoreText = Number(res.scene_score).toFixed(4);
    if (res.is_plume) {
      banner.className = "alert-box warn";
      banner.innerHTML =
        `<strong>Possible methane plume detected here — needs verification.</strong> ` +
        `${esc(res.context_label)} (AI score ${scoreText} &ge; 0.50 cutoff, estimated plume area ${areaText}). Automated predictions require analyst/ground verification.`;
    } else {
      banner.className = "alert-box success";
      banner.innerHTML =
        `<strong>No methane plume detected here.</strong> ` +
        `${esc(res.context_label)} (AI score ${scoreText} &lt; 0.50 cutoff, 0 m² plume area).`;
    }
    show(banner, true);

    const scrBox = $("#meth-scr-plume-box");
    if (scrBox) {
      if (res.is_plume) {
        scrBox.className = "plume-status-box alert";
        $("#meth-scr-plume-badge").className = "badge-pill negative";
        $("#meth-scr-plume-badge").textContent = "Plume Detected";
        $("#meth-scr-plume-text").textContent =
          `Possible methane plume detected (AI score ${scoreText}, area ${areaText}) — needs verification.`;
      } else {
        scrBox.className = "plume-status-box safe";
        $("#meth-scr-plume-badge").className = "badge-pill positive";
        $("#meth-scr-plume-badge").textContent = "No Plume";
        $("#meth-scr-plume-text").textContent =
          `No methane plume detected in the 2×2 km Sentinel-2 scan (AI score ${scoreText} < 0.50 cutoff, 0 m²).`;
      }
    }

    $("#meth-res-sub").textContent = `${res.height}×${res.width} px • ${res.crs}`;
    $("#meth-kpi-score").textContent = Number(res.scene_score).toFixed(4);
    const areaKm2 = Number(res.plume_area_km2);
    $("#meth-kpi-area").textContent = areaKm2 >= 0.01 ? `${areaKm2.toFixed(4)} km²` : `${Math.round(res.plume_area_m2)} m²`;
    $("#meth-kpi-pixels").textContent = `${res.plume_pixels} px`;
    $("#meth-kpi-time").textContent = `${Number(res.processing_time_s).toFixed(2)} s`;
    $("#meth-kpi-device").textContent = res.device;
    $("#meth-kpi-clear").textContent = `${Number(res.clear_pct).toFixed(1)}%`;
    $("#meth-kpi-dim").textContent = `${res.height}×${res.width}`;

    const hasGt = Boolean(res.has_ground_truth);
    show($("#meth-gt-toggle-wrap"), hasGt);
    if (hasGt && res.iou !== null && res.iou !== undefined) {
      $("#meth-kpi-iou").textContent = Number(res.iou).toFixed(4);
      $("#meth-kpi-gt").textContent = `GT ${res.gt_pixels} px`;
    } else if (hasGt) {
      $("#meth-kpi-iou").textContent = "0 px overlap";
      $("#meth-kpi-gt").textContent = `GT ${res.gt_pixels} px`;
    } else {
      $("#meth-kpi-iou").textContent = "N/A";
      $("#meth-kpi-gt").textContent = "No GT mask";
    }

    renderPlotly("chart-meth-sat", res.fig_satellite, true);
    renderPlotly("chart-meth-mbmp", res.fig_mbmp, true);
    applyGtToggle();
    setTimeout(resizeVisiblePlots, 60);
  }

  async function runVerifiedMethane() {
    show($("#meth-loading"), true);
    $("#meth-loading-text").textContent = "Running MARS-S2L on verified benchmark scene...";
    show($("#meth-error"), false);
    show($("#meth-verdict-banner"), false);
    try {
      const d = await fetchJson("/api/methane/verified", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug: $("#meth-verified-select").value }),
      });
      renderMethaneResult(d.result);
    } catch (err) {
      show($("#meth-result"), false);
      const er = $("#meth-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#meth-loading"), false);
    }
  }

  async function runUploadMethane(ev) {
    ev.preventDefault();
    const cur = $("#up-cur").files[0];
    const bg = $("#up-bg").files[0];
    const cm = $("#up-cm").files[0];
    const gt = $("#up-gt").files[0];
    if (!cur || !bg || !cm) {
      const er = $("#meth-error");
      er.textContent = "Please upload all 3 required files: Current image, Background image, and Cloud mask.";
      show(er, true);
      return;
    }

    const fd = new FormData();
    fd.append("current", cur);
    fd.append("background", bg);
    fd.append("cloudmask", cm);
    if (gt) fd.append("ground_truth", gt);
    fd.append("wind_u", $("#up-wu").value || "0");
    fd.append("wind_v", $("#up-wv").value || "0");

    show($("#meth-loading"), true);
    $("#meth-loading-text").textContent = "Validating GeoTIFF bands/size/CRS and running MARS-S2L...";
    show($("#meth-error"), false);
    try {
      const d = await fetchJson("/api/methane/upload", { method: "POST", body: fd });
      renderMethaneResult(d.result);
    } catch (err) {
      show($("#meth-result"), false);
      const er = $("#meth-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#meth-loading"), false);
    }
  }

  function getRecentSiteParams() {
    const sel = $("#meth-rec-site").value;
    const isCustom = sel === "Custom Coordinates (Lat / Lon)";
    const siteName = isCustom ? $("#meth-rec-name").value || "Custom Target" : sel;
    const lat = isCustom ? Number($("#meth-rec-lat").value) : state.methConfig.recent_sites[sel].lat;
    const lon = isCustom ? Number($("#meth-rec-lon").value) : state.methConfig.recent_sites[sel].lon;
    const gas = $("#meth-rec-gas") ? $("#meth-rec-gas").value : "CH4";
    return { siteName, lat, lon, gas };
  }

  async function loadRecentScreeningMap() {
    if (!state.methConfig || state.methMode !== "recent") return;
    const { siteName, lat, lon, gas } = getRecentSiteParams();
    show($("#meth-screening-section"), true);
    show($("#meth-scr-loading"), true);
    try {
      const d = await fetchJson("/api/methane/screening", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          site_name: siteName,
          lat,
          lon,
          gas,
          cone_hours: state.methConeHours,
          force_refresh: false,
        }),
      });
      const s = d.screening;
      const u = s.unit;
      const banner = $("#meth-scr-banner");
      banner.className = `alert-box ${s.is_elevated ? "warn" : "info"}`;
      banner.innerHTML =
        `<strong>Sentinel-5P ${esc(s.gas)} Screening (${esc(siteName)}):</strong> ${esc(s.screening_status)} ` +
        `&bull; Latest valid pass: <b>${esc(s.latest_valid_date || "N/A")}</b> (1.1 km column, not surface AQI).`;
      renderConeBanner("#meth-cone-banner", d.downwind_cone, `${s.gas} Peak Drift`);

      $("#meth-scr-map-title").textContent = `${s.name} Map — ${siteName}`;
      $("#meth-scr-date-pill").textContent = `${s.map_window_start} to ${s.map_window_end}`;
      $("#meth-scr-gas-pill").textContent = `${s.gas} (${u})`;
      $("#meth-scr-latest").textContent = fmtGas(s.latest_valid_val, u);
      $("#meth-scr-latest-sub").textContent = `Valid coverage: ${Number(s.map_valid_coverage_pct).toFixed(1)}%`;
      $("#meth-scr-peak").textContent = fmtGas(s.map_max_val, u);
      $("#meth-scr-peak-sub").textContent =
        s.peak_lat !== null ? `${s.peak_lat.toFixed(3)}°N, ${s.peak_lon.toFixed(3)}°E` : "ROI mean";
      $("#meth-scr-delta").textContent = fmtGas(s.enhancement_over_p05, u);
      $("#meth-scr-z").textContent = s.latest_mad_z !== null ? `${Number(s.latest_mad_z).toFixed(2)}` : "Baseline < 5d";
      $("#meth-scr-unusual").textContent = `${s.recent_unusual_days} unusual day(s) in 30d`;
      $("#meth-scr-note").innerHTML =
        `<b>Red box:</b> 2 km &times; 2 km MARS-S2L high-resolution point-plume scan zone &bull; ` +
        `<b>Gold pin:</b> 30-day spatial peak (${esc(s.collection)}).`;

      Promise.resolve(renderPlotly("chart-meth-scr-map", d.fig_map, true)).then(() => {
        if (state.methBasemap === "osm") applyRadarOverlayBasemap("chart-meth-scr-map", "osm");
        startRadarAnimation("chart-meth-scr-map");
        bindMethMapClickHandler();
      });
      setTimeout(resizeVisiblePlots, 60);
    } catch (err) {
      const banner = $("#meth-scr-banner");
      banner.className = "alert-box warn";
      banner.textContent = `Sentinel-5P screening map unavailable: ${err.message}`;
    } finally {
      show($("#meth-scr-loading"), false);
    }
  }

  async function runRecentMethane() {
    const { siteName, lat, lon } = getRecentSiteParams();
    setPendingPlumeStatus(`Scanning ${siteName} with MARS-S2L AI to check whether a methane plume is present...`);
    loadRecentScreeningMap();

    show($("#meth-loading"), true);
    $("#meth-loading-text").textContent = `Running MARS-S2L (Sentinel-2 L1C + background + wind) inside 2×2 km box for ${siteName}...`;
    show($("#meth-error"), false);
    try {
      const d = await fetchJson("/api/methane/recent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          site_name: siteName,
          lat,
          lon,
          lookback_days: Number($("#meth-rec-lookback").value),
          max_cloud_pct: Number($("#meth-rec-cloud").value),
          force_refresh: false,
        }),
      });
      renderMethaneResult(d.result);
    } catch (err) {
      show($("#meth-result"), false);
      const er = $("#meth-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#meth-loading"), false);
    }
  }

  function applyRadarOverlayBasemap(plotId, mode) {
    const el = document.getElementById(plotId);
    if (!el || !el.layout || typeof Plotly === "undefined") return;
    const radar = el.layout.meta && el.layout.meta.radar;
    const overlay = radar && radar.overlay_layer ? [radar.overlay_layer] : [];
    if (mode === "osm") {
      Plotly.relayout(el, {
        "map.style": "open-street-map",
        "map.layers": overlay,
      });
    } else {
      Plotly.relayout(el, {
        "map.style": "white-bg",
        "map.layers": [
          {
            sourcetype: "raster",
            source: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
            below: "traces",
          },
          {
            sourcetype: "raster",
            source: ["https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"],
            below: "traces",
          },
          ...overlay,
        ],
      });
    }
  }

  function applyHypBasemap() {
    const el = document.getElementById("chart-hyp-map");
    if (!el || !el.layout || typeof Plotly === "undefined") return;
    if (state.hypBasemap === "sat") {
      Plotly.relayout(el, {
        "map.style": "white-bg",
        "map.layers": [
          {
            sourcetype: "raster",
            source: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            ],
            below: "traces",
          },
        ],
      });
    } else {
      Plotly.relayout(el, {
        "map.style": "open-street-map",
        "map.layers": [],
      });
    }
  }

  // ---------- Event Wiring & Boot ----------
  window.addEventListener("DOMContentLoaded", () => {
    $("#sidebar-collapse-btn").addEventListener("click", () => {
      $("#app-shell").classList.toggle("collapsed");
      setTimeout(resizeVisiblePlots, 220);
    });

    $$(".nav-item[data-view]").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view))
    );

    $$("[data-pm-view]").forEach((b) =>
      b.addEventListener("click", () => setPmView(b.dataset.pmView))
    );

    $$("[data-hist-win]").forEach((b) =>
      b.addEventListener("click", () => setHistWindow(b.dataset.histWin))
    );

    $$("[data-hyp-base]").forEach((b) =>
      b.addEventListener("click", () => {
        state.hypBasemap = b.dataset.hypBase;
        $$("[data-hyp-base]").forEach((x) =>
          x.classList.toggle("active", x.dataset.hypBase === state.hypBasemap)
        );
        applyHypBasemap();
      })
    );

    $$("[data-hyp-cone]").forEach((b) =>
      b.addEventListener("click", () => {
        state.hypConeHours = Number(b.dataset.hypCone);
        $$("[data-hyp-cone]").forEach((x) =>
          x.classList.toggle("active", Number(x.dataset.hypCone) === state.hypConeHours)
        );
        loadHyperlocal(false);
      })
    );

    $("#hyp-cmp-btn").addEventListener("click", () => loadRouteCompare(false));
    $("#hyp-route-btn").addEventListener("click", () => loadRouteCompare(false));
    $("#cool-run-btn").addEventListener("click", () => runCoolingSites(false));
    $("#cool-refresh-btn").addEventListener("click", () => runCoolingSites(true));
    $$("[data-cool-base]").forEach((b) =>
      b.addEventListener("click", () => {
        state.coolBasemap = b.dataset.coolBase;
        $$("[data-cool-base]").forEach((x) =>
          x.classList.toggle("active", x.dataset.coolBase === state.coolBasemap)
        );
        applyCoolBasemap();
      })
    );

    $$("[data-meth-cone]").forEach((b) =>
      b.addEventListener("click", () => {
        state.methConeHours = Number(b.dataset.methCone);
        $$("[data-meth-cone]").forEach((x) =>
          x.classList.toggle("active", Number(x.dataset.methCone) === state.methConeHours)
        );
        loadRecentScreeningMap();
      })
    );

    $$("[data-gas-base]").forEach((b) =>
      b.addEventListener("click", () => {
        state.gasBasemap = b.dataset.gasBase;
        $$("[data-gas-base]").forEach((x) =>
          x.classList.toggle("active", x.dataset.gasBase === state.gasBasemap)
        );
        applyRadarOverlayBasemap("chart-gas-map", state.gasBasemap);
      })
    );

    $$("[data-meth-base]").forEach((b) =>
      b.addEventListener("click", () => {
        state.methBasemap = b.dataset.methBase;
        $$("[data-meth-base]").forEach((x) =>
          x.classList.toggle("active", x.dataset.methBase === state.methBasemap)
        );
        applyRadarOverlayBasemap("chart-meth-scr-map", state.methBasemap);
      })
    );

    $("#aq-station-select").addEventListener("change", (e) => {
      state.selectedStationId = e.target.value;
      state.weatherLoaded = false;
      loadStationForecast(state.selectedStationId, false);
      if (state.activeView === "weather") loadWeather(false);
    });

    $("#aq-refresh-btn").addEventListener("click", () => {
      state.hyperlocalLoaded = false;
      state.weatherLoaded = false;
      loadStationsAndInitial(true);
      if (state.activeView === "hyperlocal") loadHyperlocal(true);
      if (state.activeView === "weather") loadWeather(true);
    });

    $("#hyp-area-select").addEventListener("change", (e) => {
      const isCustom = e.target.value === "Custom Coordinates";
      $("#hyp-lat").disabled = !isCustom;
      $("#hyp-lon").disabled = !isCustom;
      if (!isCustom) loadHyperlocal(false);
    });
    $("#hyp-run-btn").addEventListener("click", () => loadHyperlocal(false));

    $("#sat-cloud").addEventListener("input", (e) => {
      $("#sat-cloud-val").textContent = `${e.target.value}%`;
    });
    $("#sat-run-btn").addEventListener("click", () => runSatellite(false));
    $("#sat-refresh-btn").addEventListener("click", () => runSatellite(true));

    $("#gas-z").addEventListener("input", (e) => {
      $("#gas-z-val").textContent = Number(e.target.value).toFixed(1);
    });
    $("#gas-preset").addEventListener("change", (e) => {
      const isCustom = e.target.value === CUSTOM_GAS_PRESET;
      show($("#gas-custom-bar"), isCustom);
    });
    $("#gas-custom-rad").addEventListener("input", (e) => {
      $("#gas-custom-rad-val").textContent = `${e.target.value} km`;
    });
    $("#gas-custom-btn").addEventListener("click", () => runGasAnalysis(false));
    $("#gas-run-btn").addEventListener("click", () => runGasAnalysis(false));
    $("#gas-refresh-btn").addEventListener("click", () => runGasAnalysis(true));

    $$("[data-methane-mode]").forEach((b) =>
      b.addEventListener("click", () => switchMethaneMode(b.dataset.methaneMode))
    );
    $("#meth-verified-select").addEventListener("change", updateVerifiedSceneCaption);
    $("#meth-verified-btn").addEventListener("click", runVerifiedMethane);
    $("#methane-upload-form").addEventListener("submit", runUploadMethane);
    $("#meth-rec-site").addEventListener("change", () => {
      updateRecentCaption();
      show($("#meth-result"), false);
      setPendingPlumeStatus(
        "Click \"Scan Gas Map + Plume AI\" to check whether a methane plume is present here."
      );
      loadRecentScreeningMap();
    });
    $("#meth-rec-gas").addEventListener("change", loadRecentScreeningMap);
    $("#meth-rec-cloud").addEventListener("input", (e) => {
      $("#meth-rec-cloud-val").textContent = `${e.target.value}%`;
    });
    $("#meth-recent-btn").addEventListener("click", runRecentMethane);
    $("#meth-gt-toggle").addEventListener("change", applyGtToggle);

    // Chat & Floating Drawer Wiring
    renderChatMessages();
    loadChatConfig();
    $("#chat-main-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChatPrompt($("#chat-main-input").value, "main");
    });
    $("#chat-drawer-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChatPrompt($("#chat-drawer-input").value, "drawer");
    });
    $$("[data-chat-prompt]").forEach((btn) =>
      btn.addEventListener("click", () => sendChatPrompt(btn.dataset.chatPrompt, "main"))
    );
    $("#chat-clear-btn").addEventListener("click", () => {
      state.chatHistory = state.chatHistory.slice(0, 1);
      renderChatMessages();
    });
    $("#chat-fab").addEventListener("click", () => {
      const dr = $("#chat-drawer");
      dr.classList.toggle("hidden");
      if (!dr.classList.contains("hidden")) {
        renderChatMessages();
        $("#chat-drawer-input").focus();
      }
    });
    $("#chat-drawer-close").addEventListener("click", () => show($("#chat-drawer"), false));
    $("#chat-drawer-expand").addEventListener("click", () => {
      show($("#chat-drawer"), false);
      switchView("chat");
    });

    loadStationsAndInitial(false);
  });

  async function loadCoolingConfig() {
    try {
      await fetchJson("/api/cooling/config");
      state.coolingLoaded = true;
    } catch (_) {}
  }

  function applyCoolBasemap() {
    const el = document.getElementById("chart-cool-map");
    if (!el || !el.layout || typeof Plotly === "undefined") return;
    if (state.coolBasemap === "osm") {
      Plotly.relayout(el, {
        "map.style": "open-street-map",
        "map.layers": [],
      });
    } else {
      Plotly.relayout(el, {
        "map.style": "white-bg",
        "map.layers": [
          {
            sourcetype: "raster",
            source: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            ],
            below: "traces",
          },
          {
            sourcetype: "raster",
            source: [
              "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            ],
            below: "traces",
          },
        ],
      });
    }
  }

  function renderCoolingSitesGrid() {
    const c = state.coolData;
    if (!c) return;
    const allSites = c.sites || [];
    const filterSet = state.coolFilterRanks ? new Set(state.coolFilterRanks) : null;
    const sites = filterSet ? allSites.filter((s) => filterSet.has(s.rank)) : allSites;

    const filterBar = $("#cool-sites-filter-bar");
    if (filterBar) {
      if (filterSet && state.coolSelectedZoneId) {
        const z = (c.comfort_zones || []).find((item) => item.zone_id === state.coolSelectedZoneId);
        filterBar.innerHTML =
          `<span>Showing <strong>${sites.length}</strong> nearby candidate site(s) for <strong>${esc(z ? z.title : state.coolSelectedZoneId)}</strong> (within 5.5 km).</span>` +
          ` <button type="button" class="pill-btn" id="cool-clear-filter-btn" style="height:26px;padding:0 10px;font-size:11.5px;margin-left:8px;">Show all ${allSites.length}</button>`;
        show(filterBar, true);
        const clr = $("#cool-clear-filter-btn");
        if (clr) {
          clr.addEventListener("click", () => {
            state.coolFilterRanks = null;
            renderCoolingSitesGrid();
          });
        }
      } else {
        show(filterBar, false);
      }
    }

    $("#cool-sites-grid").innerHTML = sites.length
      ? sites
          .map((s) => {
            const thumbHtml = s.satellite_image_uri
              ? `<img class="cool-thumb" src="${s.satellite_image_uri}" alt="Candidate site #${s.rank}" />`
              : `<div class="card-desc" style="padding:12px;color:#cbd5e1;">No S2 preview</div>`;
            return `
              <article class="cool-site-card" id="cool-site-card-${s.rank}">
                <div class="cool-thumb-wrap">
                  ${thumbHtml}
                  <span class="cool-rank-pill">#${s.rank} • ${s.score_pct}%</span>
                </div>
                <div class="cool-site-body">
                  <div class="cool-site-head">
                    <span class="badge-pill neutral">${esc(s.label)}</span>
                    <span class="muted-tag">${esc(s.nearest_locality || "")} (${s.lat.toFixed(4)}, ${s.lon.toFixed(4)})</span>
                  </div>
                  <div class="cool-site-stats">
                    <span><strong>LST:</strong> ${s.mean_lst_c} °C</span>
                    <span><strong>500m Pop:</strong> ${Number(s.pop_500m).toLocaleString()}</span>
                    <span><strong>Area:</strong> ${s.area_ha} ha (~${Number(s.est_trees_capacity || Math.round(s.area_ha * 150)).toLocaleString()} trees)</span>
                    <span><strong>S2:</strong> ${esc(s.satellite_acq_date || "Recent")}</span>
                  </div>
                  <p class="cool-site-reason">${esc(s.reason)}</p>
                </div>
              </article>
            `;
          })
          .join("")
      : `<div class="alert-box warn">No ranked Top 10 patches fell within 5.5 km of this zone. Click <strong>Show all ${allSites.length}</strong> above.</div>`;
  }

  function renderComfortFloatCard(zone) {
    const card = $("#cool-comfort-float");
    if (!card || !zone) return;
    const comp = zone.components || {};
    const h = comp.heat || {};
    const a = comp.air || {};
    const g = comp.gases || {};

    const hasScore = zone.comfort_score !== null && zone.comfort_score !== undefined;
    const cls = hasScore
      ? zone.category === "Good"
        ? "good"
        : zone.category === "Fair"
          ? "fair"
          : "poor"
      : "na";

    const fmtRow = (label, item) => {
      if (item.score === null || item.score === undefined) {
        return `<li><strong>${label} (${item.weight_pct || "--"}%):</strong> <span class="comfort-missing-txt">${esc(item.detail || "Data Missing")}</span></li>`;
      }
      return `<li><strong>${label} (${item.weight_pct || "--"}%):</strong> ${Number(item.score).toFixed(2)} — ${esc(item.detail || "")}</li>`;
    };

    const scoreBannerHtml = hasScore
      ? `<div class="comfort-score-banner ${cls}">
           <span>Area Comfort Score: <span class="comfort-score-num">${zone.comfort_score}</span> / 100</span>
           <span class="comfort-cat-pill">${esc(zone.category)}</span>
         </div>`
      : `<div class="comfort-score-banner na">
           <span>Area Comfort Score: <span class="comfort-score-num">N/A</span></span>
         </div>`;

    const actionHtml = hasScore
      ? `<button type="button" class="comfort-nearby-btn" id="cool-view-nearby-btn">
           &#128205; View Nearby Cooling Sites (${zone.nearby_count || 0})
         </button>`
      : `<div class="comfort-na-badge">${esc(zone.status_note || "No Score: Missing required data component")}</div>
         <button type="button" class="comfort-nearby-btn" id="cool-view-nearby-btn">
           &#128205; View Nearby Cooling Sites (${zone.nearby_count || 0})
         </button>`;

    card.innerHTML = `
      <div class="comfort-card-head">
        <div class="comfort-card-title">${esc(zone.title)}</div>
        <button type="button" class="icon-circle-btn" id="cool-float-close" aria-label="Close card" style="width:26px;height:26px;">&times;</button>
      </div>
      ${scoreBannerHtml}
      <div class="comfort-subhead">Detailed Breakdown <span>(Scale 0 to 1, 1 is best)</span></div>
      <ul class="comfort-breakdown-list">
        ${fmtRow("Heat", h)}
        ${fmtRow("Air", a)}
        ${fmtRow("Gases", g)}
      </ul>
      <p class="comfort-disclaimer">*Our comfort index, not an official measure. Data sources verified: Landsat, OpenAQ &amp; Sentinel-5P.</p>
      ${actionHtml}
    `;
    show(card, true);

    const closeBtn = $("#cool-float-close");
    if (closeBtn) closeBtn.addEventListener("click", () => show(card, false));

    const nearbyBtn = $("#cool-view-nearby-btn");
    if (nearbyBtn) {
      nearbyBtn.addEventListener("click", () => {
        state.coolFilterRanks = (zone.nearby_site_ranks && zone.nearby_site_ranks.length)
          ? zone.nearby_site_ranks
          : null;
        renderCoolingSitesGrid();
        const sec = $("#cool-sites-section");
        if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  }

  function selectComfortZone(zoneId) {
    const c = state.coolData;
    if (!c || !c.comfort_zones) return;
    const zone = c.comfort_zones.find((z) => z.zone_id === zoneId);
    if (!zone) return;
    state.coolSelectedZoneId = zoneId;

    $$("#cool-zones-strip .cool-zone-chip").forEach((el) =>
      el.classList.toggle("active", el.dataset.zoneId === zoneId)
    );
    renderComfortFloatCard(zone);

    const mapEl = document.getElementById("chart-cool-map");
    if (mapEl && mapEl.data && typeof Plotly !== "undefined") {
      const borderIdx = mapEl.data.findIndex((t) => t.name === "__selected_zone_border__");
      if (borderIdx >= 0 && Array.isArray(zone.ring)) {
        const lons = zone.ring.map((p) => p[0]);
        const lats = zone.ring.map((p) => p[1]);
        Plotly.restyle(mapEl, { lat: [lats], lon: [lons] }, [borderIdx]);
      }
    }
  }

  function bindCoolingMapClick() {
    const mapEl = document.getElementById("chart-cool-map");
    if (!mapEl || typeof mapEl.on !== "function") return;
    mapEl.on("plotly_click", (ev) => {
      if (!ev || !ev.points || !ev.points.length) return;
      const pt = ev.points[0];
      const traceName = pt.data && pt.data.name;
      if (traceName === "Cooling Candidate Sites") {
        const rank = Number(pt.customdata);
        state.coolFilterRanks = Number.isFinite(rank) ? [rank] : null;
        renderCoolingSitesGrid();
        const card = document.getElementById(`cool-site-card-${rank}`);
        if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }
      if (typeof pt.customdata === "string" && pt.customdata.startsWith("Z")) {
        selectComfortZone(pt.customdata);
      }
    });
  }

  async function runCoolingSites(forceRefresh = false) {
    show($("#cool-loading"), true);
    show($("#cool-error"), false);
    show($("#cool-empty"), false);
    state.coolFilterRanks = null;
    try {
      const d = await fetchJson("/api/cooling/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          radius_km: Number($("#cool-radius").value || 15),
          force_refresh: forceRefresh,
        }),
      });
      const c = d.cooling;
      state.coolData = c;
      const hs = c.heat_summary || {};
      const ls = c.land_summary || {};

      $("#cool-season-pill").textContent = hs.season_window || "March–May";
      $("#cool-kpi-heat").textContent = hs.mean_c !== undefined && hs.mean_c !== null ? `${hs.mean_c} °C` : "N/A";
      $("#cool-kpi-heat-sub").textContent = `P90: ${hs.p90_c ?? "--"} °C (${hs.scene_count ?? 0} scenes)`;

      $("#cool-kpi-land").textContent = ls.candidate_area_ha !== undefined ? `${ls.candidate_area_ha} ha` : "N/A";
      $("#cool-kpi-land-sub").textContent = `${ls.candidate_pct_of_roi ?? "--"}% of ROI (${ls.dw_scene_count ?? 0} DW passes)`;

      $("#cool-kpi-wp").textContent = `WorldPop ${c.worldpop_year}`;
      $("#cool-kpi-wp-sub").textContent = "100m pop density • 500m radius";

      $("#cool-kpi-count").textContent = `${(c.sites || []).length} / ${c.post_osm_count}`;
      $("#cool-kpi-count-sub").textContent = `Raw patches ≥0.5ha: ${c.raw_patch_count} • OSM: ${c.osm_status}`;

      show($("#cool-result"), true);
      renderPlotly("chart-cool-map", d.fig_map, true);
      applyCoolBasemap();
      bindCoolingMapClick();

      const zones = c.comfort_zones || [];
      $("#cool-zones-strip").innerHTML = zones
        .map((z) => {
          const has = z.comfort_score !== null && z.comfort_score !== undefined;
          const cls = has
            ? z.category === "Good"
              ? "good"
              : z.category === "Fair"
                ? "fair"
                : "poor"
            : "na";
          return `<button type="button" class="cool-zone-chip" data-zone-id="${esc(z.zone_id)}">
            <span>${esc(z.area_code)}: ${esc(z.name)}</span>
            <span class="cool-zone-score ${cls}">${has ? z.comfort_score : "N/A"}</span>
          </button>`;
        })
        .join("");

      $$("#cool-zones-strip .cool-zone-chip").forEach((btn) =>
        btn.addEventListener("click", () => selectComfortZone(btn.dataset.zoneId))
      );

      if (c.default_zone_id) {
        selectComfortZone(c.default_zone_id);
      } else {
        show($("#cool-comfort-float"), false);
      }

      const bestSite = c.best_tree_site || (c.sites || [])[0];
      const bestCard = $("#cool-best-tree-card");
      if (bestCard && bestSite) {
        const pmTxt = bestSite.est_pm25 !== undefined && bestSite.est_pm25 !== null
          ? `<span><strong>Est. PM2.5:</strong> ${bestSite.est_pm25} µg/m³ (AQI ${bestSite.est_aqi ?? "N/A"})</span>`
          : "";
        bestCard.innerHTML = `
          <div class="card-head-row mb-12">
            <div>
              <h2 class="card-h2">Best spot to plant trees — Rank #1 (${bestSite.score_pct}% Priority)</h2>
              <p class="card-desc">${esc(bestSite.nearest_locality || "Bengaluru")} &bull; ${bestSite.lat.toFixed(4)}, ${bestSite.lon.toFixed(4)} &bull; ${esc(c.tree_density_note || "")}</p>
            </div>
            <span class="badge-pill positive">Est. ~${Number(bestSite.est_trees_capacity || 0).toLocaleString()} trees</span>
          </div>
          <div class="cool-site-card" style="background:#f0fdf4;border-color:#bbf7d0;">
            <div class="cool-thumb-wrap">
              ${bestSite.satellite_image_uri ? `<img class="cool-thumb" src="${bestSite.satellite_image_uri}" alt="Best tree planting site" />` : ""}
              <span class="cool-rank-pill">#1 Best Tree Spot</span>
            </div>
            <div class="cool-site-body">
              <div class="cool-site-head">
                <span class="badge-pill neutral">${esc(bestSite.label)}</span>
                <a class="muted-tag" href="https://www.google.com/maps?q=${bestSite.lat},${bestSite.lon}" target="_blank" rel="noopener">Open coords in Maps &rarr;</a>
              </div>
              <div class="cool-site-stats">
                <span><strong>March–May Heat:</strong> ${bestSite.mean_lst_c} °C</span>
                <span><strong>500m Residents:</strong> ${Number(bestSite.pop_500m).toLocaleString()} (WorldPop ${c.worldpop_year})</span>
                <span><strong>Open Land:</strong> ${bestSite.area_ha} ha (~${Number(bestSite.est_trees_capacity || 0).toLocaleString()} trees)</span>
                ${pmTxt}
              </div>
              <p class="cool-site-reason">${esc(bestSite.reason)}</p>
            </div>
          </div>
        `;
        show(bestCard, true);
      } else if (bestCard) {
        show(bestCard, false);
      }

      renderCoolingSitesGrid();
      setTimeout(resizeVisiblePlots, 60);
    } catch (err) {
      show($("#cool-result"), false);
      const er = $("#cool-error");
      er.textContent = err.message;
      show(er, true);
    } finally {
      show($("#cool-loading"), false);
    }
  }

  function formatChatText(txt) {
    let safe = esc(txt);
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
    return safe;
  }

  const BOT_AVATAR_SVG =
    `<div class="bot-avatar-frame xs" aria-hidden="true">` +
    `<svg viewBox="0 0 120 112" class="bot-svg">` +
    `<ellipse cx="21" cy="50" rx="8" ry="13" fill="#aecae3"/>` +
    `<ellipse cx="91" cy="50" rx="8" ry="13" fill="#aecae3"/>` +
    `<rect x="21" y="23" width="70" height="53" rx="18" fill="#dcebff"/>` +
    `<rect x="29" y="33" width="54" height="33" rx="10" fill="#112d60"/>` +
    `<circle cx="43" cy="46" r="5" fill="#15e6d8"/><circle cx="69" cy="46" r="5" fill="#15e6d8"/>` +
    `<path d="M49 54 A7 6 0 0 0 63 54 Z" fill="#15e6d8"/>` +
    `<path d="M30 78 H82 C82 97 70 107 56 107 C42 107 30 97 30 78 Z" fill="#c9e0f5"/>` +
    `<circle cx="56" cy="90" r="8" fill="#112d60"/>` +
    `<path d="M68 8 H108 Q114 8 114 14 V44 Q114 50 108 50 H102 L101 59 L92 50 H68 Q62 50 62 44 V14 Q62 8 68 8 Z" fill="#5cba74"/>` +
    `<rect x="70" y="17" width="35" height="4" rx="2" fill="#429457"/>` +
    `<rect x="70" y="26" width="35" height="4" rx="2" fill="#429457"/>` +
    `<rect x="70" y="35" width="25" height="4" rx="2" fill="#429457"/>` +
    `</svg></div>`;

  function renderChatMessages() {
    const html = state.chatHistory
      .map((m) => {
        const isUser = m.role === "user";
        const cls = m.isError ? "error" : isUser ? "user" : "assistant";
        const srcs =
          m.sources && m.sources.length > 0
            ? `<div class="chat-sources">${m.sources.map((s) => `<span class="chat-src-pill">${esc(s)}</span>`).join("")}</div>`
            : "";
        const avatar = isUser ? "" : BOT_AVATAR_SVG;
        return `<div class="chat-msg-row ${isUser ? "user" : "assistant"}">${avatar}<div class="chat-bubble ${cls}">${formatChatText(m.content)}${srcs}</div></div>`;
      })
      .join("");
    ["#chat-main-messages", "#chat-drawer-messages"].forEach((sel) => {
      const box = $(sel);
      if (box) {
        box.innerHTML = html;
        box.scrollTop = box.scrollHeight;
      }
    });
  }

  function collectActiveUiContext() {
    const ctx = {
      active_view: state.activeView,
      selected_station_id: state.selectedStationId ? Number(state.selectedStationId) : null,
      focus_name: "Bengaluru",
      focus_lat: null,
      focus_lon: null,
    };
    if (state.activeView === "gases" && $("#gas-preset").value === CUSTOM_GAS_PRESET) {
      ctx.focus_name = `Custom Circle (${$("#gas-custom-lat").value}, ${$("#gas-custom-lon").value})`;
      ctx.focus_lat = Number($("#gas-custom-lat").value);
      ctx.focus_lon = Number($("#gas-custom-lon").value);
    } else if (state.activeView === "methane" && state.methMode === "recent" && state.methConfig) {
      const p = getRecentSiteParams();
      ctx.focus_name = p.siteName;
      ctx.focus_lat = p.lat;
      ctx.focus_lon = p.lon;
    } else if (state.activeView === "hyperlocal" && $("#hyp-area-select").value) {
      ctx.focus_name = $("#hyp-area-select").value;
      ctx.focus_lat = Number($("#hyp-lat").value);
      ctx.focus_lon = Number($("#hyp-lon").value);
    } else if (state.selectedStationId && state.stations.length > 0) {
      const st = state.stations.find((s) => String(s.id) === String(state.selectedStationId));
      if (st) {
        ctx.focus_name = st.name;
        ctx.focus_lat = st.latitude;
        ctx.focus_lon = st.longitude;
      }
    }
    return ctx;
  }

  async function loadChatConfig() {
    try {
      const cfg = await fetchJson("/api/chat/config");
      state.chatConfig = cfg;
      const badge = $("#chat-key-badge");
      const al = $("#chat-key-alert");
      if (cfg.configured) {
        badge.className = "badge-pill positive";
        badge.textContent = `NVIDIA NIM • ${cfg.model}`;
        show(al, false);
      } else {
        badge.className = "badge-pill negative";
        badge.textContent = "NVIDIA_API_KEY missing";
        al.textContent = cfg.error || "Please add NVIDIA_API_KEY inside .env to enable AI responses.";
        show(al, true);
      }
    } catch (_) {}
  }

  async function sendChatPrompt(rawText, source = "main") {
    const text = (rawText || "").trim();
    if (!text) return;
    if (source === "main") $("#chat-main-input").value = "";
    else $("#chat-drawer-input").value = "";

    const priorHistory = state.chatHistory
      .filter((m) => !m.isError)
      .map((m) => ({ role: m.role, content: m.content }));

    state.chatHistory.push({ role: "user", content: text, sources: [] });
    renderChatMessages();
    show($("#chat-main-loading"), true);
    show($("#chat-drawer-loading"), true);

    try {
      const res = await fetchJson("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          history: priorHistory,
          ui_context: collectActiveUiContext(),
        }),
      });
      state.chatHistory.push({
        role: "assistant",
        content: res.reply,
        sources: res.sources || [],
      });
      loadChatConfig();
    } catch (err) {
      state.chatHistory.push({
        role: "assistant",
        content: `Error: ${err.message}`,
        sources: [],
        isError: true,
      });
    } finally {
      show($("#chat-main-loading"), false);
      show($("#chat-drawer-loading"), false);
      renderChatMessages();
    }
  }
})();
