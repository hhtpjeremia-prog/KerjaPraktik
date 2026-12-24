const LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
const LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";

function ensureLeaflet() {
  if (!document.getElementById("atcs-leaflet-css")) {
    const link = document.createElement("link");
    link.id = "atcs-leaflet-css";
    link.rel = "stylesheet";
    link.href = LEAFLET_CSS;
    link.crossOrigin = "";
    document.head.appendChild(link);
  }
  if (window.L) return Promise.resolve(true);
  if (window.__atcsLeafletPromise) return window.__atcsLeafletPromise;
  window.__atcsLeafletPromise = new Promise((resolve) => {
    const existing = document.getElementById("atcs-leaflet-js");
    if (existing) {
      existing.addEventListener("load", () => resolve(Boolean(window.L)), { once: true });
      existing.addEventListener("error", () => resolve(false), { once: true });
      return;
    }
    const sc = document.createElement("script");
    sc.id = "atcs-leaflet-js";
    sc.src = LEAFLET_JS;
    sc.crossOrigin = "";
    sc.onload = () => resolve(Boolean(window.L));
    sc.onerror = () => resolve(false);
    document.head.appendChild(sc);
  });
  return window.__atcsLeafletPromise;
}

function splitColor(sp) {
  if (sp === "test") return "#B42318";
  if (sp === "val") return "#9A7426";
  return "#2B5945";
}

function fmtVal(v) {
  return (v === null || v === undefined) ? "n/a" : String(v);
}

export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const payload = data || {};
  const markers = Array.isArray(payload.markers) ? payload.markers : [];
  const selectedId = String(payload.selected || "");
  const cartoKey = String(payload.cartoKey || "").trim();
  const isDark = Boolean(payload.darkMode);

  const root = parentElement.querySelector(".atcs-lmap");
  const container = parentElement.querySelector(".atcs-map-canvas");
  if (!root || !container) return;

  root.classList.toggle("is-dark", isDark);
  container.textContent = "";

  let disposed = false;
  let map = null;
  let resizeTimer = null;

  function renderSvgFallback() {
    if (!markers.length) return;
    const lons = markers.map((m) => m.display_lon);
    const lats = markers.map((m) => m.display_lat);
    const minLon = Math.min(...lons) - 0.004, maxLon = Math.max(...lons) + 0.004;
    const minLat = Math.min(...lats) - 0.0025, maxLat = Math.max(...lats) + 0.0025;
    const W = 760, H = 410;
    const px = (lon) => ((lon - minLon) / (maxLon - minLon)) * (W - 100) + 50;
    const py = (lat) => H - (((lat - minLat) / (maxLat - minLat)) * (H - 90) + 45);
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("class", "atcs-svg-fallback");
    const ring = document.createElementNS(ns, "circle");
    ring.setAttribute("cx", String(px(106.835879)));
    ring.setAttribute("cy", String(py(-6.484866)));
    ring.setAttribute("r", "44");
    ring.setAttribute("fill", "none");
    ring.setAttribute("stroke", "#767676");
    ring.setAttribute("stroke-dasharray", "4 4");
    svg.appendChild(ring);
    for (const m of markers) {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", String(px(m.display_lon)));
      c.setAttribute("cy", String(py(m.display_lat)));
      c.setAttribute("r", m.camera_id === selectedId ? "9" : "7");
      c.setAttribute("fill", splitColor(m.split));
      c.setAttribute("stroke", isDark ? "#F3F4F6" : "#1E2124");
      c.setAttribute("stroke-width", "1.5");
      c.style.cursor = "pointer";
      c.addEventListener("click", () => setTriggerValue("open_video", String(m.camera_id)));
      svg.appendChild(c);
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", String(px(m.display_lon) + 12));
      t.setAttribute("y", String(py(m.display_lat) + 4));
      t.setAttribute("font-size", "12");
      t.setAttribute("font-weight", "600");
      t.setAttribute("fill", isDark ? "#F3F4F6" : "#1E2124");
      t.textContent = m.label + " (" + String(m.split || "").toUpperCase() + ")";
      svg.appendChild(t);
    }
    container.textContent = "";
    container.appendChild(svg);
  }

  function buildPopupEl(m) {
    const box = document.createElement("div");
    box.className = "atcs-pop-box";
    const t = document.createElement("div");
    t.className = "atcs-pop-title";
    t.textContent = m.full_name;
    const meta = document.createElement("div");
    meta.className = "atcs-pop-meta";
    meta.textContent = m.split + " · " + m.resolution + " · 2 Okt 2026 " + (m.recorded_window || "");
    box.appendChild(t);
    box.appendChild(meta);

    const vwrap = document.createElement("div");
    vwrap.className = "atcs-pop-video-wrap";
    const lowerRaw = String(m.raw_video_url || "").toLowerCase();
    if (lowerRaw.startsWith("http://") || lowerRaw.startsWith("https://")) {
      vwrap.setAttribute("data-raw-url", String(m.raw_video_url));
      const hint = document.createElement("div");
      hint.className = "atcs-pop-video-empty";
      hint.textContent = "Memuat pratinjau video raw...";
      vwrap.appendChild(hint);
    } else {
      const empty = document.createElement("div");
      empty.className = "atcs-pop-video-empty";
      empty.textContent = "Video raw belum tersedia untuk titik ini.";
      vwrap.appendChild(empty);
    }
    box.appendChild(vwrap);

    const rows = [
      ["One-Shot (5 Classes)", fmtVal(m.one_shot_crossings)],
      ["Teacher v3", fmtVal(m.teacher_crossings)],
      ["Hybrid KD", fmtVal(m.hybrid_crossings)],
    ];
    for (const [k, v] of rows) {
      const r = document.createElement("div");
      r.className = "atcs-pop-row";
      const kl = document.createElement("span");
      kl.textContent = k;
      const vl = document.createElement("strong");
      vl.textContent = v;
      r.appendChild(kl);
      r.appendChild(vl);
      box.appendChild(r);
    }

    const acts = document.createElement("div");
    acts.className = "atcs-pop-actions";
    const btnMon = document.createElement("button");
    btnMon.type = "button";
    btnMon.className = "atcs-pop-btn primary";
    btnMon.textContent = "Hasil Pemrosesan";
    btnMon.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const popVid = box.querySelector("video");
      if (popVid) popVid.pause();
      setTriggerValue("open_video", String(m.camera_id));
    });
    const btnMap = document.createElement("a");
    btnMap.className = "atcs-pop-btn";
    const mapsUrl = String(m.maps_url || "");
    if (mapsUrl.startsWith("https://")) btnMap.href = mapsUrl;
    btnMap.target = "_blank";
    btnMap.rel = "noopener noreferrer";
    btnMap.textContent = "Koordinat Maps";
    acts.appendChild(btnMon);
    acts.appendChild(btnMap);
    box.appendChild(acts);

    const copyRow = document.createElement("div");
    copyRow.className = "atcs-pop-copy-row";
    const gpsTxt = Number(m.lat).toFixed(6) + ", " + Number(m.lon).toFixed(6);
    const gpsSpan = document.createElement("span");
    gpsSpan.textContent = gpsTxt;
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "atcs-pop-copy-btn";
    copyBtn.textContent = "Salin GPS";
    copyBtn.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(gpsTxt).then(() => {
          copyBtn.textContent = "Tersalin!";
          setTimeout(() => { copyBtn.textContent = "Salin GPS"; }, 1800);
        }).catch(() => {});
      }
    });
    copyRow.appendChild(gpsSpan);
    copyRow.appendChild(copyBtn);
    box.appendChild(copyRow);
    return box;
  }

  ensureLeaflet().then((ok) => {
    if (disposed) return;
    if (!ok || !window.L) {
      renderSvgFallback();
      return;
    }
    const L = window.L;
    if (container.__atcsLeafletMap) {
      try { container.__atcsLeafletMap.remove(); } catch (_) {}
      container.__atcsLeafletMap = null;
    }
    const mapNode = document.createElement("div");
    mapNode.className = "atcs-map-inner";
    container.textContent = "";
    container.appendChild(mapNode);
    map = L.map(mapNode, { zoomControl: false, scrollWheelZoom: false });
    L.control.zoom({ position: "bottomleft" }).addTo(map);
    container.__atcsLeafletMap = map;
    if (cartoKey) {
      const styleName = isDark ? "dark_all" : "light_all";
      L.tileLayer(
        "https://{s}.basemaps.cartocdn.com/" + styleName + "/{z}/{x}/{y}{r}.png?apikey=" + encodeURIComponent(cartoKey),
        { attribution: "&copy; OpenStreetMap contributors &copy; CARTO", maxZoom: 19 }
      ).addTo(map);
    } else {
      const baseName = isDark ? "World_Dark_Gray_Base" : "World_Light_Gray_Base";
      const refName = isDark ? "World_Dark_Gray_Reference" : "World_Light_Gray_Reference";
      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + baseName + "/MapServer/tile/{z}/{y}/{x}",
        { attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, OpenStreetMap contributors", maxZoom: 16 }
      ).addTo(map);
      L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/" + refName + "/MapServer/tile/{z}/{y}/{x}",
        { attribution: "", maxZoom: 16, opacity: 0.85 }
      ).addTo(map);
    }

    L.circle([-6.484866, 106.835879], {
      radius: 260,
      color: "#595F66",
      weight: 1.2,
      dashArray: "4 4",
      fillColor: "#1E2124",
      fillOpacity: 0.04,
    }).addTo(map);

    const bounds = [];
    for (const m of markers) {
      bounds.push([m.display_lat, m.display_lon]);
      if (m.shared_anchor) {
        L.polyline([[m.lat, m.lon], [m.display_lat, m.display_lon]], {
          color: "#767676",
          weight: 1,
          dashArray: "2 3",
        }).addTo(map);
      }
      const isSel = m.camera_id === selectedId;
      const icon = L.divIcon({ className: "", html: "", iconSize: [0, 0] });
      const mk = L.marker([m.display_lat, m.display_lon], { icon }).addTo(map);
      mk.on("add", () => {
        const el = mk.getElement();
        if (!el) return;
        const wrap = document.createElement("div");
        const posCls = m.label_pos ? (" pos-" + m.label_pos) : " pos-right";
        wrap.className = "atcs-pin-wrap" + posCls;
        const dot = document.createElement("span");
        dot.className = "atcs-pin-dot" + (isSel ? " selected" : "");
        dot.style.background = splitColor(m.split);
        const tag = document.createElement("span");
        tag.className = "atcs-pin-tag" + (isSel ? " selected" : "");
        tag.textContent = m.label;
        wrap.appendChild(dot);
        wrap.appendChild(tag);
        el.appendChild(wrap);
      });
      mk.bindPopup(buildPopupEl(m), {
        maxWidth: 340,
        minWidth: 296,
        autoPanPaddingTopLeft: [28, 28],
        autoPanPaddingBottomRight: [28, 86],
      });
      mk.on("popupopen", (ev) => {
        const el = ev.popup ? ev.popup.getElement() : null;
        if (!el) return;
        const vwrap = el.querySelector(".atcs-pop-video-wrap[data-raw-url]");
        if (!vwrap || vwrap.querySelector("video")) return;
        const rawUrl = vwrap.getAttribute("data-raw-url") || "";
        const lower = rawUrl.toLowerCase();
        if (!lower.startsWith("http://") && !lower.startsWith("https://")) return;
        const vid = document.createElement("video");
        vid.controls = true;
        vid.playsInline = true;
        vid.muted = true;
        vid.preload = "metadata";
        vid.crossOrigin = "anonymous";
        vid.src = rawUrl;
        vwrap.textContent = "";
        vwrap.appendChild(vid);
      });
      mk.on("popupclose", (ev) => {
        const el = ev.popup ? ev.popup.getElement() : null;
        if (!el) return;
        const v = el.querySelector("video");
        if (v) {
          v.pause();
          v.removeAttribute("src");
          v.load();
          const vwrap = v.parentElement;
          if (vwrap && vwrap.hasAttribute("data-raw-url")) {
            const hint = document.createElement("div");
            hint.className = "atcs-pop-video-empty";
            hint.textContent = "Memuat pratinjau video raw...";
            vwrap.textContent = "";
            vwrap.appendChild(hint);
          }
        }
      });
    }
    if (bounds.length > 0) {
      map.fitBounds(bounds, { padding: [56, 86], maxZoom: 15 });
    }
    resizeTimer = setTimeout(() => {
      if (!disposed && map) map.invalidateSize();
    }, 150);
  });

  return () => {
    disposed = true;
    if (resizeTimer) {
      clearTimeout(resizeTimer);
      resizeTimer = null;
    }
    if (map) {
      try { map.remove(); } catch (_) {}
      map = null;
    }
    if (container.__atcsLeafletMap) {
      try { container.__atcsLeafletMap.remove(); } catch (_) {}
      container.__atcsLeafletMap = null;
    }
    container.textContent = "";
  };
}
