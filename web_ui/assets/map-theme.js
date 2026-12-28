(() => {
  "use strict";
  const OSM_CREDIT = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';
  const providers = {
    light: {name: "Light / Minimal", url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      maxNativeZoom: 19, attribution: OSM_CREDIT, className: "bm-light-tiles"},
    satellite: {name: "Satellite Imagery", url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", maxNativeZoom: 19,
      attribution: '<a href="https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer">Esri World Imagery</a> · Vantor, Earthstar Geographics, GIS User Community'},
    terrain: {name: "Terrain / Topo", url: "https://tile.opentopomap.org/{z}/{x}/{y}.png", maxNativeZoom: 15,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, SRTM · &copy; <a href="https://opentopomap.org">OpenTopoMap</a> (<a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA</a>)'},
    local: {name: "Saved Local Context"},
  };
  const MAP_OPTIONS = {zoomControl: true, maxZoom: 20, preferCanvas: true,
    zoomAnimation: false, fadeAnimation: false, markerZoomAnimation: false};
  const PAD = [26, 26];
  const RASTER_OPACITY = .82;
  const COLORS = {park: "#125d4e", study: "#a16418", esz: "#794117", loss: "#af392e", built: "#b14c14",
    "persist-loss": "#783b64", "persist-built": "#97673d", "historic-zones": "#a23346",
    "forecast-zones": "#a23346", roads: "#726557"};
  const RANK = ["#3b7a57", "#d9822b", "#b83a2d"];
  const DIVERGING = ["#9d4532", "#f7f0d7", "#226a4b"];
  const LOCAL_CREDIT = 'Local roads and places &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors via <a href="https://download.geofabrik.de/asia/india/southern-zone.html">Geofabrik</a>';
  const node = (tag, text, css) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (css) el.className = css;
    return el;
  };

  function legendFor(key = "", medium = 40, high = 70, threshold = 0) {
    if (["rank", "vegetation-rank", "built-rank", "forecast-rank"].includes(key)) {
      if (key === "forecast-rank") [medium, high] = [80, 90];
      return [[RANK[0], `Lower rank · below ${medium}`], [RANK[1], `Medium rank · ${medium}–<${high}`],
        [RANK[2], `Higher rank · ${high} and above`]];
    }
    if (key === "dndvi") return [["#a22d20", "−0.20 or less · decrease"], ["#f9f5e4", "0.00 · no change"],
      ["#116641", "+0.20 or more · increase"]];
    if (key === "ndvi_past" || key === "ndvi_present") return [["#9a432c", "0.00 or less · low"],
      ["#faf2d3", "0.35 · moderate"], ["#115839", "0.70 or more · high"]];
    if (key === "ndvi_rate") return DIVERGING.map((color, i) =>
      [color, ["Vegetation loss (−)", "Little or no change", "Vegetation gain (+)"][i]]);
    if (key === "dndbi") return DIVERGING.map((color, i) =>
      [color, ["Built-up index decrease (−)", "Little or no change", "Built-up index increase (+)"][i]]);
    if (key.startsWith("ndvi")) return DIVERGING.map((color, i) =>
      [color, ["Lower vegetation greenness", "Intermediate greenness", "Higher vegetation greenness"][i]]);
    if (key.startsWith("ndbi")) return DIVERGING.map((color, i) =>
      [color, ["Lower built-up index", "Intermediate index", "Higher built-up index"][i]]);
    if (key === "quality") return [["#72568f", "Too few clear observations or missing coverage"]];
    if (key === "forest_to_built") return [["#b83a2d", "Trees in the first season, built land in the second"]];
    if (key === "forecast-observed") return [["#3594da", "Observed trees-to-built transition"]];
    if (key === "probability") return [[RANK[2], threshold > 0
      ? `Darker red means higher probability · showing ${Math.round(threshold * 100)}% and above`
      : "Darker red means higher estimated probability"]];
    if (key === "forecast-bivariate" || key === "historical-bivariate") return RANK.map((color, i) =>
      [color, `${["Lower", "Medium", "Higher"][i]} rank · lighter shade means greater spread`]);
    if (key === "uncertainty") return [["#513883", "Darker purple means greater tree disagreement"]];
    if (key === "spread") return [[DIVERGING[0], "Lower spread"], [DIVERGING[2], "Greater spread"]];
    return key ? [[null, "False color · near infrared, red, shortwave infrared"]] : [];
  }

  function attach(map, context = {}, {cartoKey} = {}) {
    const choices = {...providers};
    if (cartoKey) {
      choices.light = {...providers.light,
        url: `https://basemaps.cartocdn.com/rastertiles/light_all/{z}/{x}/{y}.png?key=${encodeURIComponent(cartoKey)}`,
        attribution: OSM_CREDIT + ', &copy; <a href="https://carto.com/attribution">CARTO</a>', className: ""};
      choices.street = {...providers.light, name: "OpenStreetMap", className: ""};
    }
    map.getContainer().classList.add("bm-map");
    map.attributionControl?.setPrefix(false);
    L.control.scale({imperial: false}).addTo(map);
    for (const [name, zIndex] of [["map-context", 190], ["project-raster", 380], ["project-boundaries", 430]]) {
      map.createPane(name).style.zIndex = zIndex;
    }

    const fallback = L.geoJSON(null, {
      pane: "map-context", interactive: false,
      style: ({properties}) => ({color: properties.context === "main" ? "#a5865d" : "#b6b1a2",
        opacity: .9, weight: properties.context === "main" ? 1.6 : .9}),
      pointToLayer: (feature, latlng) => {
        const place = feature.properties.place;
        const label = node("span", feature.properties.name, `bm-place bm-place-${place}`);
        return L.marker(latlng, {pane: "map-context", interactive: false, keyboard: false,
          icon: L.divIcon({className: "bm-place-icon", html: label, iconSize: [0, 0]})});
      },
    });
    function setContext(data) {
      fallback.clearLayers();
      fallback.addData((data.features || []).filter(row => row.properties.context !== "boundary"));
    }
    setContext(context);
    const detailVisibility = () => map.getContainer().classList.toggle("bm-show-villages", map.getZoom() >= 12);
    map.on("zoomend", detailVisibility);
    detailVisibility();

    const selector = node("select");
    selector.setAttribute("aria-label", "Basemap");
    for (const [id, provider] of Object.entries(choices)) {
      const option = node("option", provider.name);
      option.value = id;
      selector.append(option);
    }
    const status = node("span", "", "bm-basemap-status");
    status.setAttribute("role", "status");
    const basemapControl = L.control({position: "topright"});
    basemapControl.onAdd = () => {
      const card = node("div", "", "bm-basemap");
      const label = node("label", "Basemap");
      label.append(selector);
      card.append(label, status);
      L.DomEvent.disableClickPropagation(card);
      L.DomEvent.disableScrollPropagation(card);
      return card;
    };
    basemapControl.addTo(map);

    let active;
    let tile;
    let fallbackCredit = false;
    function showFallbackCredit(visible) {
      if (!map.attributionControl || visible === fallbackCredit) return;
      fallbackCredit = visible;
      if (visible) fallback.addTo(map);
      else fallback.remove();
      map.attributionControl[visible ? "addAttribution" : "removeAttribution"](LOCAL_CREDIT);
    }
    function setBasemap(key, message = "") {
      if (!Object.hasOwn(choices, key)) return;
      active = key;
      selector.value = key;
      if (tile) tile.remove();
      tile = null;
      status.textContent = message;
      showFallbackCredit(true);
      if (key === "local") return;
      const {url, maxNativeZoom, attribution, className} = choices[key];
      let success = 0;
      let failed = 0;
      const next = L.tileLayer(url, {keepBuffer: 2, maxNativeZoom, maxZoom: MAP_OPTIONS.maxZoom, attribution, className,
        referrerPolicy: "strict-origin-when-cross-origin"});
      tile = next;
      next.on("loading", () => { success = 0; failed = 0; });
      next.on("tileload", () => { success++; });
      next.on("tileerror", () => { failed++; });
      next.on("load", () => {
        if (tile !== next || active !== key) return;
        if (!success && failed) {
          // Leaflet still uses the tile layer after firing its load event.
          queueMicrotask(() => {
            if (tile !== next || active !== key || !map.hasLayer(next)) return;
            if (key === "light" && cartoKey) setBasemap("street", "Positron unavailable. Trying OpenStreetMap.");
            else setBasemap("local", `${choices[key].name} unavailable. Showing saved context.`);
          });
        } else {
          showFallbackCredit(Boolean(failed));
          status.textContent = failed ? "Some tiles are unavailable." : "";
        }
      });
      next.addTo(map);
    }
    selector.addEventListener("change", () => setBasemap(selector.value));

    const overlays = new Map();
    const card = node("details", "", "bm-legend");
    card.open = true;
    const body = node("div", "", "bm-legend-body");
    card.append(node("summary", "Map legend"), body);
    const legend = L.control({position: "bottomright"});
    legend.onAdd = () => {
      L.DomEvent.disableClickPropagation(card);
      L.DomEvent.disableScrollPropagation(card);
      return card;
    };
    legend.addTo(map);

    function swatch(color, dashed) {
      const mark = node("span", "", dashed ? "bm-swatch bm-swatch-dashed" : "bm-swatch");
      mark.setAttribute("aria-hidden", "true");
      mark.style.setProperty("--bm-color", color);
      return mark;
    }
    function redraw() {
      const focus = body.contains(document.activeElement) ? document.activeElement.dataset.overlay : null;
      body.replaceChildren();
      card.hidden = !overlays.size;
      for (const [id, entry] of overlays) {
        const button = node("button", "", "bm-legend-toggle");
        button.type = "button";
        button.dataset.overlay = id;
        button.setAttribute("aria-pressed", String(entry.visible));
        button.setAttribute("aria-label", entry.label);
        if (entry.color) button.append(swatch(entry.color, entry.dashed));
        button.append(node("span", entry.label));
        button.addEventListener("click", () => {
          entry.visible = !entry.visible;
          entry.toggle(entry.visible);
          redraw();
        });
        body.append(button);
        if (entry.visible && entry.items?.length) {
          const group = node("ul", "", "bm-legend-key");
          for (const [color, label] of entry.items) {
            const row = node("li");
            if (color) row.append(swatch(color));
            row.append(node("span", label));
            group.append(row);
          }
          body.append(group);
        }
        if (focus === id) button.focus({preventScroll: true});
      }
    }
    function register(id, entry) {
      overlays.set(id, entry);
      redraw();
    }
    function track(id, label, layer, opts = {}) {
      const visible = opts.visible ?? true;
      if (visible) layer.addTo(map);
      register(id, {...opts, label, visible, toggle(on) { if (on) layer.addTo(map); else layer.remove(); }});
    }
    function unregister(id) { overlays.delete(id); redraw(); }
    function reveal(id) {
      const current = overlays.get(id);
      if (current && !current.visible) {
        current.visible = true;
        current.toggle(true);
        redraw();
      }
    }
    map.whenReady(() => setBasemap(navigator.onLine === false ? "local" : "light"));
    redraw();
    return {register, unregister, track, reveal, setContext, isVisible: id => overlays.get(id)?.visible ?? true};
  }

  function syncMaps(left, right, ready = () => true) {
    let active = false;
    for (const [source, target] of [[left, right], [right, left]]) {
      source.on("moveend", () => {
        if (!active && ready()) {
          active = true;
          target.setView(source.getCenter(), source.getZoom(), {animate: false});
          active = false;
        }
      });
    }
  }

  function fit(map, bounds) {
    map.fitBounds(bounds, {padding: PAD, animate: false, maxZoom: 17});
  }
  function raster(source, bounds, label) {
    return L.imageOverlay(source, bounds, {alt: label, opacity: RASTER_OPACITY, pane: "project-raster",
      className: "bm-pixel-raster"});
  }

  function boundaryType(feature) {
    return feature.properties?.name === "park_boundary" ? "park" :
      feature.properties?.name === "official_esz_boundary" ? "esz" : "study";
  }
  function boundaryGroups(geo, reference = false) {
    const groups = [];
    for (const key of ["park", "study", "esz"]) {
      const features = (geo?.features || []).filter(row => boundaryType(row) === key);
      if (!features.length) continue;
      const label = key === "park" ? "Park core boundary" :
        key === "esz" ? "Official ESZ boundary" : "Study area buffer";
      groups.push({id:key, label:reference ? `Reference ${label.toLowerCase()}` : label,
        color:COLORS[key], dashed:key !== "park", geo:{type:"FeatureCollection", features}});
    }
    return groups;
  }
  const referenceBoundaries = context => ({type:"FeatureCollection",
    features:(context?.features || []).filter(row => row.properties.context === "boundary")});

  function popup(properties, label, location) {
    const content = node("div", "", "bm-popup");
    content.append(node("strong", properties.zone_name || (properties.priority ? `Priority ${properties.priority}` : label)));
    const list = node("dl");
    const details = [["Name", properties.name && !["park_boundary", "analytical_buffer", "analytical_buffer_5km", "official_esz_boundary"].includes(properties.name)
      ? properties.name : null],
    ["Area", Number.isFinite(properties.area_ha) ? `${properties.area_ha.toLocaleString("en-IN", {maximumFractionDigits: 2})} ha` : null],
    ["Risk tier", properties.tier || properties.risk_class],
    ["Mean rank", Number.isFinite(properties.mean_rank) ? `${properties.mean_rank.toFixed(1)} / 100` : null],
    ["Mean probability", Number.isFinite(properties.mean_probability) ? `${(100 * properties.mean_probability).toFixed(2)}%` : null],
    ["Candidate cause", properties.cause_label || properties.cause_hint || properties.probable_cause],
    ["Coordinates", location ? `${location.lat.toFixed(5)}, ${location.lng.toFixed(5)}` : null]];
    for (const [title, value] of details) {
      if (value != null) list.append(node("dt", title), node("dd", value));
    }
    content.append(list);
    return content;
  }

  function decorate(layer, key, label, onSelect) {
    const boundary = ["park", "study", "esz"].includes(key);
    const color = COLORS[key] || COLORS["historic-zones"];
    layer.setStyle(() => ({
      color, weight: key === "park" ? 2.5 : boundary ? 2 : key === "roads" ? 1.25 : 1.6,
      opacity: boundary ? .98 : .85, fillColor: color, fillOpacity: boundary ? 0 : .78,
      dashArray: boundary && key !== "park" ? "6, 6" : undefined,
    }));
    layer.eachLayer(part => {
      const properties = part.feature?.properties || {};
      const short = properties.priority ? `Priority ${properties.priority}` : label;
      part.bindTooltip(node("span", short), {sticky:true});
      part.bindPopup(eventLayer => popup(properties, label, eventLayer.getLatLng?.() || eventLayer.getBounds?.().getCenter()));
      part.on("click", event => {
        part.setPopupContent(popup(properties, label, event.latlng));
        if (onSelect) onSelect(properties);
      });
    });
    return layer;
  }
  function vector(geo, key, label, onSelect) {
    return decorate(L.geoJSON(geo, {pane: ["park", "study", "esz"].includes(key) ? "project-boundaries" : "overlayPane",
      pointToLayer: (_feature, latlng) => L.circleMarker(latlng, {radius: 4})}), key, label, onSelect);
  }

  globalThis.BannerghattaMap = {MAP_OPTIONS, COLORS, RASTER_OPACITY, attach, fit, raster, vector, syncMaps,
    decorate, legendFor, boundaryGroups, referenceBoundaries};
})();
