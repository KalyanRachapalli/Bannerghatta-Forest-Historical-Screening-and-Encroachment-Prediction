import {element, json, request, title} from "./components.js";
import "./assets/map-theme.js";

const theme = globalThis.BannerghattaMap;
const mapSettings = await fetch("/api/map-config").then(response =>
  response.ok ? response.json() : {}).catch(() => ({}));
const contextURL = new URL("./assets/local-map-context.geojson", import.meta.url);
let contextPromise;
const loadContext = () => contextPromise ??= fetch(contextURL).then(response =>
  response.ok ? response.json() : {}).catch(() => ({}));

export class MapView {
  constructor(label, base, signal) {
    this.base = base;
    this.signal = signal;
    this.canvas = element("div", {class: "map-canvas", role: "region", "aria-label": label});
    this.status = element("p", {class: "map-status", "aria-live": "polite"});
    this.retryRaster = element("button", {class: "raster-retry", type: "button", hidden: ""}, "Retry raster");
    this.tools = element("div", {class: "map-tools"});
    const full = element("button", {type: "button", onclick: async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await this.node.requestFullscreen();
      } catch {
        this.status.textContent = "Fullscreen is unavailable in this browser.";
      }
    }}, "Fullscreen map");
    this.heading = title(label);
    this.node = element("section", {class: "panel map-panel"}, element("div", {class: "map-title"}, this.heading, full),
      this.tools, this.canvas, this.status, this.retryRaster);
    this.vectors = new Map();
    this.errors = new Map();
    this.fitted = false;
  }
  attach() {
    this.map = L.map(this.canvas, theme.MAP_OPTIONS).setView([12.77, 77.56], 11);
    this.context = loadContext();
    this.controls = theme.attach(this.map, {}, mapSettings);
    this.context.then(context => { if (this.map) this.controls.setContext(context); });
    const observer = new ResizeObserver(() => this.map?.invalidateSize({pan: false}));
    observer.observe(this.canvas);
    this.signal.addEventListener("abort", () => {
      observer.disconnect();
      this.pendingRaster?.controller.abort();
      this.pendingRaster = null;
      const map = this.map;
      this.map = null;
      if (map) {
        map.off("moveend");
        map.stop();
        map.eachLayer(layer => {
          if (layer instanceof L.Path || layer instanceof L.GridLayer) layer.remove();
        });
        // Let any pending Canvas redraw finish before Leaflet destroys its context.
        requestAnimationFrame(() => map.remove());
      }
      if (this.imageUrl) URL.revokeObjectURL(this.imageUrl);
    }, {once: true});
  }
  setLabel(label) {
    this.heading.textContent = label;
    this.canvas.setAttribute("aria-label", label);
  }
  fit(bounds, force = false) {
    if (this.map && bounds.isValid() && (!this.fitted || force)) {
      theme.fit(this.map, bounds);
      this.fitted = true;
    }
  }
  showStatus() {
    const opening = this.pendingRaster ? `Opening ${this.pendingRaster.label}…` : "";
    this.status.textContent = [opening, ...this.errors.values()].filter(Boolean).join(" ");
  }
  clearRaster() {
    this.controls.unregister("raster");
    this.image?.remove();
    if (this.imageUrl) URL.revokeObjectURL(this.imageUrl);
    this.image = this.imageUrl = this.imageKey = null;
  }
  async raster(key, {label = key, medium = 40, high = 70, threshold = 0} = {}) {
    this.pendingRaster?.controller.abort();
    this.pendingRaster = null;
    this.layerKey = key;
    this.errors.delete("raster");
    this.retryRaster.hidden = true;
    this.retryRaster.onclick = null;
    if (!key) {
      this.clearRaster();
      this.showStatus();
      return;
    }
    const controller = new AbortController();
    const pending = {controller, label};
    this.pendingRaster = pending;
    this.showStatus();
    let url;
    try {
      const response = await request(`${this.base}/raster/${key}?medium=${medium}&high=${high}&threshold=${threshold}`,
        controller.signal);
      const bounds = L.latLngBounds(JSON.parse(response.headers.get("X-Map-Bounds")));
      if (!bounds.isValid()) throw new Error("Map bounds are unavailable.");
      const blob = await response.blob();
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      const image = new Image();
      image.alt = label;
      image.src = url;
      await image.decode();
      if (controller.signal.aborted) return;
      const overlay = theme.raster(image, bounds, label);
      const visible = this.imageKey !== key || this.controls.isVisible("raster");
      this.clearRaster();
      this.controls.track("raster", label, overlay, {visible, items: theme.legendFor(key, medium, high, threshold)});
      this.image = overlay;
      this.imageKey = key;
      this.imageUrl = url;
      url = null;
      this.fit(bounds);
    } catch (error) {
      if (controller.signal.aborted) return;
      this.errors.set("raster", `Could not open ${label}. ${error.message}`);
      this.retryRaster.onclick = () => this.raster(key, {label, medium, high, threshold});
      this.retryRaster.hidden = false;
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (this.pendingRaster === pending) {
        this.pendingRaster = null;
        this.showStatus();
      }
    }
  }
  async boundaries(saved, visible, {parkOnly = false} = {}) {
    try {
      const scope = parkOnly ? "?scope=park" : "";
      const geo = saved ? await json(`${this.base}/vector/park${scope}`, this.signal)
        : theme.referenceBoundaries(await this.context);
      if (!this.map) return;
      const bounds = L.latLngBounds([]);
      for (const group of theme.boundaryGroups(geo, !saved)) {
        const layer = theme.vector(group.geo, group.id, group.label);
        this.controls.track(group.id, group.label, layer, {...group, visible});
        if (layer.getBounds().isValid()) bounds.extend(layer.getBounds());
      }
      this.fit(bounds);
    } catch (error) {
      if (!this.map) return;
      this.errors.set("park", `Boundaries. ${error.message}`);
      this.showStatus();
    }
  }
  vector(key, label, visible) {
    let layer;
    let pending;
    const entry = {label, visible, color: theme.COLORS[key], toggle: async (on) => {
      if (!on) {layer?.remove(); return;}
      try {
        pending ??= json(`${this.base}/vector/${key}`, this.signal).then(geo => theme.vector(geo, key, label));
        layer = await pending;
        if (!this.map || !entry.visible) return;
        layer.addTo(this.map);
        this.fit(layer.getBounds());
        this.errors.delete(key);
      } catch (error) {
        pending = null;
        if (!this.map) return;
        this.errors.set(key, `${label}. ${error.message}`);
      }
      this.showStatus();
    }};
    this.controls.register(key, entry);
    if (visible) entry.toggle(true);
  }
  removeVector(key) {
    this.vectors.get(key)?.remove();
    this.vectors.delete(key);
    this.controls.unregister(key);
  }
  addVector(key, label, geo, selected, {showMarkers = false} = {}) {
    this.removeVector(key);
    const areas = theme.vector(geo, key, label, selected);
    const layer = showMarkers ? L.featureGroup([areas]) : areas;
    if (showMarkers) {
      areas.eachLayer(area => {
        const row = area.feature.properties;
        const name = `Priority ${row.priority}`;
        const position = Number.isFinite(row.latitude) && Number.isFinite(row.longitude)
          ? [row.latitude, row.longitude] : area.getBounds().getCenter();
        const width = Math.max(20, String(row.priority).length * 6 + 8);
        const icon = L.divIcon({
          className: "patrol-area-pin", html: element("span", {}, String(row.priority)),
          iconSize: [width, 20], iconAnchor: [width / 2, 24],
        });
        const marker = L.marker(position, {icon, title: name, riseOnHover: true});
        marker.on("add", () => marker.getElement().setAttribute("aria-label", name));
        marker.on("click", () => selected(row));
        layer.addLayer(marker);
      });
    }
    this.vectors.set(key, layer);
    this.controls.track(key, label, layer, {color: theme.COLORS[key]});
    this.fit(areas.getBounds());
    return areas;
  }
}

export function syncMaps(left, right) {
  theme.syncMaps(left.map, right.map, () => left.fitted && right.fitted && !left.signal.aborted);
}
