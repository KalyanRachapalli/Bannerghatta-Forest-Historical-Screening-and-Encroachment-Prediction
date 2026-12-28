import {
  bars, detail, element as h, json, link, metrics, note, number, panel, percent,
  raw, readable, table, unavailable, unit,
} from "./components.js";
import {MapView, syncMaps} from "./map.js";

const PAGES = {
  overview: ["Study overview", "Forest change in Bannerghatta", "Explore satellite screening results, compare forest conditions, and trace the evidence behind field priorities."],
  historical: ["Historical analysis", "Change screening", "Inspect areas flagged by paired Sentinel-2 composites and the quality of the observations behind them.", "historical"],
  spectral: ["Historical analysis", "Satellite explorer", "Compare aligned composites or inspect saved vegetation and built-up indices.", "historical"],
  forecast: ["Predictive analysis", "Forecast risk map", "Explore the estimated chance of standing forest converting to satellite-classified built land over the saved forecast period.", "forecast"],
  patrol: ["Field review", "Patrol priorities", "Review ranked areas and inspect their positions, supporting measurements, and available field exports.", "forecast"],
  insights: ["Model research", "Model insights", "See the predictors used by the selected model and compare their overall contribution.", "forecast"],
  validation: ["Research evidence", "Model validation", "Review spatial and temporal evaluation separately, with the labels and cohorts each result uses.", "forecast"],
  method: ["Research evidence", "Data & methodology", "Follow the study area, inputs, and interpretation from satellite observations to field review."],
  runs: ["Reproducibility", "Pipeline & runs", "Inspect the selected run’s recorded settings, completion artifacts, warnings, and processing times."],
  downloads: ["Reproducibility", "Downloads", "Open the saved artifacts for the selected run and export available field documents."],
};
const $ = selector => document.querySelector(selector);
const ui = Object.fromEntries(["heading", "view", "start-year", "end-year", "end-year-label", "source-status",
  "sidebar", "mobile-toggle", "presentation"].map(id => [id, $(`#${id}`)]));
const state = {runs: null, selected: {}, aborted: null};
const route = () => Object.hasOwn(PAGES, location.hash.slice(1)) ? location.hash.slice(1) : "overview";
const base = run => `/api/runs/${run.id}`;
const workflow = (page, params) => (page === "validation" && params.get("evaluation") === "historical")
  ? "historical" : PAGES[page][3] || (params.get("workflow") === "forecast" ? "forecast" : "historical");
const EVALUATION_WORKFLOWS = [
  ["tree-to-built", "Tree-to-built experiment"],
  ["forecast", "Forecast"],
  ["historical", "Historical susceptibility"],
];
const experimentURL = "/api/validation/tree-to-built";
const validationHref = evaluation => {
  const url = new URL(location.href);
  url.searchParams.set("evaluation", evaluation);
  url.hash = "validation";
  return url.href;
};
const yearOptions = years => [...new Set(years)].sort().map(year => [year, year]);
const reportFields = (...names) => "?" + names.map(name => `name=${name}`).join("&");
const para = text => h("p", {}, text);
const links = (...items) => h("div", {class: "links"}, items);
const listing = obj => Object.entries(obj || {}).map(([key, value]) => ({key: readable(key), value}));

function options(select, pairs, selected) {
  select.replaceChildren(...pairs.map(([value, label]) => h("option", {value}, label)));
  if (pairs.some(([value]) => value === selected)) select.value = selected;
  select.disabled = !pairs.length;
}

function choose(label, pairs, value, change) {
  const select = h("select", {onchange: event => change(event.target.value)});
  options(select, pairs, value);
  return h("label", {}, label, select);
}

function slider(label, value, min, max, change, suffix = "") {
  const output = h("output", {}, `${value}${suffix}`);
  const input = h("input", {type: "range", value, min, max, step: 1, "aria-label": label,
    oninput: event => {output.textContent = `${event.target.value}${suffix}`;},
    onchange: event => change(Number(event.target.value), event.target, output)});
  return h("label", {}, h("span", {}, label, " ", output), input);
}

function makeMap(run, signal, label, parent) {
  const map = new MapView(label, base(run), signal);
  parent.append(map.node);
  map.attach();
  return map;
}

function addToggles(map, run, keys, enabled) {
  for (const key of keys) {
    const label = run.vectors[key];
    const visible = enabled.includes(key);
    if (key === "park") map.boundaries(Boolean(label), visible);
    else if (label) map.vector(key, label, visible);
  }
}

const FORECAST_PROBABILITY_MINIMUM = .01;

function dataMap(run, signal, parent, settings) {
  const {title, layers, vectors, active, initial} = settings;
  const choices = layers.filter(key => Object.hasOwn(run.layers, key));
  if (!choices.length && !vectors.some(key => run.vectors[key])) {
    parent.append(unavailable("No map layers are saved for this run."));
    return;
  }
  const map = makeMap(run, signal, title, parent);
  let layer = initial === "" || choices.includes(initial) ? initial : choices[0];
  let medium = run.config.thresholds?.medium_risk_percent ?? 40;
  let high = run.config.thresholds?.high_risk_percent ?? 70;
  const evidence = run.spatial_evidence?.roc_auc;
  const rankNotice = h("div");
  if (evidence && Number.isFinite(evidence.mean)) {
    rankNotice.append(para(`Repeated spatial CV ROC-AUC (mean ± SD): ${number(evidence.mean, 3)} ± ${number(evidence.std, 3)}`));
  }
  if (run.spatial_evidence?.weak) {
    rankNotice.append(note("Model ranking is weak in this run; treat the ranks as low-confidence leads", true));
  }
  const update = () => map.raster(layer, {label: run.layers[layer], medium, high,
    threshold: layer === "probability" ? FORECAST_PROBABILITY_MINIMUM : 0});
  const mediumSlider = slider("Display medium rank starts", medium, 1, 99, (value, input, output) => {
    medium = Math.min(value, high - 1);
    input.value = output.textContent = medium;
    update();
  });
  const highSlider = slider("Display high rank starts", high, 2, 100, (value, input, output) => {
    high = Math.max(value, medium + 1);
    input.value = output.textContent = high;
    update();
  });
  function toggleSliders() {
    mediumSlider.hidden = highSlider.hidden = !["rank", "vegetation-rank", "built-rank"].includes(layer);
    rankNotice.hidden = !["rank", "vegetation-rank", "built-rank", "historical-bivariate"].includes(layer);
  }
  if (choices.length) {
    function selectLayer(value) {
      if (value === layer) return;
      layer = value;
      toggleSliders();
      update();
    }
    const control = choose("Raster layer", [["", "Vectors only"], ...choices.map(key => [key, run.layers[key]])],
      layer, selectLayer);
    control.querySelector("select").addEventListener("input", event => selectLayer(event.target.value));
    map.tools.append(control, mediumSlider, highSlider);
  }
  addToggles(map, run, vectors, active);
  if (rankNotice.childElementCount) map.tools.append(rankNotice);
  toggleSliders();
  update();
  return map;
}

async function reports(run, signal, root, names) {
  const data = await json(base(run) + "/reports" + reportFields(...names), signal);
  if (data.errors.length) root.append(note(`Some saved artifacts are incomplete or malformed: ${data.errors.join(", ")}.`, true));
  return data.reports;
}

function screenMetrics(run, overviewStats) {
  if (run.archive_screening) {
    const result = run.config;
    return metrics([
      ["Tree cover classified as built", unit(result.conversion_ha, " ha", 1)],
      ["Mapped change patches", number(result.polygons, 0)],
      ["Area observed in both seasons", unit(result.paired_land_cover_ha, " ha", 1)],
      ["Analysis grid", "10 m"],
    ]);
  }
  const summary = run.config.screening_summary || {};
  const quality = run.config.compositing?.quality_summary;
  const values = [
    ["Vegetation change candidates", unit(summary.vegetation_loss_area_ha, " ha", 1)],
    ["Built-up change candidates", unit(summary.new_built_up_area_ha, " ha", 1)],
    ["Analysis grid", unit(run.config.grid?.scale_m, " m")],
  ];
  if (overviewStats) values.push(["Usable imagery", unit(overviewStats.usable_coverage, "%", 1)],
    ["Saved high-priority polygons", number(overviewStats.high_zone_count, 0)]);
  else values.push(["Second period low coverage", unit(quality?.second_low_coverage_percent, "%", 1)]);
  return metrics(values);
}

const HISTORICAL_RANKS = ["rank", "vegetation-rank", "built-rank", "spread", "historical-bivariate"];
const HISTORICAL_MAP = ["park", "loss", "built", "persist-loss", "persist-built", "historic-zones", "roads"];
const SPECTRAL = ["before", "after", "ndvi_past", "ndvi_present", "ndbi_past", "ndbi_present", "dndvi", "dndbi", "quality"];

async function overview(run, signal, root) {
  if (run.kind === "forecast") {
    forecast(run, signal, root);
    return;
  }
  if (run.archive_screening) {
    dataMap(run, signal, root, {title: "Study area and change candidates", layers: ["dndvi", "dndbi"],
      vectors: ["park", "built"], active: ["park", "built"], initial: "dndvi"});
    root.append(screenMetrics(run),
      note("The comparison flags land mapped as trees in the first season and built land in the second. Field evidence is needed to confirm the change."),
      links(link("Explore historical screening", "#historical", true), link("Open the forecast", "#forecast")));
    return;
  }
  dataMap(run, signal, root, {title: "Study area and change candidates", layers: [...HISTORICAL_RANKS, "quality"],
    vectors: HISTORICAL_MAP, active: ["park", "loss", "built"], initial: "rank"});
  const cards = h("div", {}, screenMetrics(run));
  root.append(cards,
    note("Candidate polygons flag satellite changes for review. The relative susceptibility rank compares locations within this run. Field or official reference evidence is needed to establish encroachment."),
    links(link("Explore historical screening", "#historical", true), link("Open the forecast", "#forecast")));
  try {
    const stats = await json(base(run) + "/overview", signal);
    if (!signal.aborted) cards.replaceChildren(screenMetrics(run, stats));
  } catch {
    if (!signal.aborted) cards.replaceChildren(screenMetrics(run, {}));
  }
}

async function historical(run, signal, root) {
  if (run.archive_screening) {
    root.append(screenMetrics(run));
    dataMap(run, signal, root, {title: "Historical change map",
      layers: ["dndvi", "dndbi", "ndvi_past", "ndvi_present"],
      vectors: ["park", "built"], active: ["park", "built"], initial: "dndvi"});
    root.append(note("The mapped patches are changes from the Dynamic World trees class to the built class. Confirm candidates with independent imagery or field observations."),
      links(...[["Historical GeoTIFF", "historical_change.tif"], ["Change polygons", "forest_to_built.geojson"]]
        .map(([label, file]) => link(label, base(run) + "/download?file=" + encodeURIComponent(file)))));
    return;
  }
  root.append(screenMetrics(run));
  dataMap(run, signal, root, {title: "Historical change map", layers: ["quality", "dndvi", "dndbi", "before", "after"],
    vectors: HISTORICAL_MAP.filter(key => key !== "historic-zones"), active: ["park", "loss", "built"], initial: ""});
  const quality = run.config.compositing?.quality_summary;
  root.append(panel("Observation quality", para(run.config.boundary?.wording || "Boundary metadata is unavailable."),
    quality ? metrics([["First period low coverage", unit(quality.first_low_coverage_percent, "%", 1)],
      ["Second period low coverage", unit(quality.second_low_coverage_percent, "%", 1)]]) : unavailable(),
    raw("Actual observation windows and clear-observation rules", {
      used: run.config.actual_composite_windows_used, candidates: run.config.adaptive_composite_candidate_windows,
      minimum: run.config.compositing?.minimum_clear_observations_per_pixel, mask: run.config.masks,
    })));
  const warnings = run.config.warnings || {};
  for (const [key, message] of Object.entries({
    seasonal_offset_warning: "The saved dates differ in season. Leaf shedding and moisture could contribute to apparent change.",
    monsoon_warning: "A comparison date falls within the monsoon period. Inspect cloud coverage and seasonal vegetation change.",
    low_coverage_warning: "The run flags substantial low coverage. Masked pixels remain unknown.",
    rainfall_drought_confounding_warning: "The run flags a rainfall difference. Drought could contribute to apparent vegetation loss.",
  })) if (warnings[key]) root.append(note(message, true));
  const saved = await reports(run, signal, root, ["persistence", "mad", "hansen", "causes", "rainfall"]);
  if (signal.aborted) return;
  root.append(panel("Supporting evidence",
    para("Hansen offers a comparison dataset with different date windows and change definitions. Persistence and rule-based cause notes support review. Independent reference evidence is needed to confirm cause."),
    raw("Annual persistence", saved.persistence), raw("Threshold sensitivity", saved.mad),
    raw("Hansen comparison", saved.hansen), raw("Cause evidence availability", saved.causes),
    raw("Rainfall context", saved.rainfall)));
  if (run.vectors.loss && run.vectors.built) root.append(links(link("Download change summary CSV", base(run) + "/export/csv")));
}

function archiveSpectral(run, signal, root) {
  const [start, end] = run.period;
  const names = {
    ndvi_past: `${start} NDVI`,
    ndvi_present: `${end} NDVI`,
    dndvi: `NDVI change · ${start} → ${end}`,
    dndbi: `NDBI change · ${start} → ${end}`,
  };
  const keys = Object.keys(names).filter(key => run.layers[key]);
  if (!keys.length) {root.append(unavailable()); return;}
  const changes = keys.filter(key => key === "dndvi" || key === "dndbi");
  const summary = h("div", {class: "comparison-summary", "aria-live": "polite"});
  const comparison = h("div", {class: "compare"});
  const legend = para("Both years use the same NDVI colors. The change layer subtracts the start year from the end year.");
  const actions = h("div", {class: "comparison-actions"}, legend);
  root.append(summary, actions, comparison);
  const maps = [makeMap(run, signal, names.ndvi_past, comparison),
    makeMap(run, signal, names.ndvi_present, comparison)];
  syncMaps(...maps);

  const buttonsReady = ["ndvi_past", "ndvi_present", "dndvi"].every(key => keys.includes(key));
  const changeButton = buttonsReady ? h("button", {type: "button", "aria-pressed": "false"}, "Show NDVI change") : null;
  const sideKeys = [["ndvi_past", ...changes], ["ndvi_present", ...changes]];
  const selectors = maps.map((map, index) => {
    const available = sideKeys[index].filter(key => keys.includes(key));
    const control = choose(index === 0 ? "Left map layer" : "Right map layer",
      available.map(key => [key, names[key]]), available[0], key => setLayer(index, key));
    map.tools.append(control);
    addToggles(map, run, ["park"], ["park"]);
    return control.querySelector("select");
  });

  function showLayer(index, key) {
    if (!key || maps[index].layerKey === key) return;
    selectors[index].value = key;
    maps[index].setLabel(names[key]);
    maps[index].raster(key, {label: names[key]});
  }

  function updateChangeButton() {
    if (!changeButton) return;
    const active = selectors[0].value === "ndvi_past" && selectors[1].value === "dndvi";
    changeButton.setAttribute("aria-pressed", String(active));
    changeButton.textContent = active ? "Show both years" : "Show NDVI change";
  }

  function setLayer(index, key) {
    showLayer(index, key);
    updateChangeButton();
  }

  selectors.forEach((selector, index) => {
    if (!selector.value) maps[index].tools.append(unavailable("No observation is saved for this side."));
    else showLayer(index, selector.value);
  });
  if (changeButton) {
    changeButton.addEventListener("click", () => {
      const active = changeButton.getAttribute("aria-pressed") === "true";
      showLayer(0, "ndvi_past");
      showLayer(1, active ? "ndvi_present" : "dndvi");
      updateChangeButton();
    });
    actions.prepend(changeButton);
  }

  json(base(run) + "/ndvi-comparison", signal).then(stats => {
    if (signal.aborted) return;
    if (!stats.paired_pixels) {
      summary.replaceChildren(unavailable("The two seasons have no shared valid NDVI pixels."));
      return;
    }
    const change = `${stats.mean_change > 0 ? "+" : ""}${number(stats.mean_change, 3)}`;
    const step = stats.change_step.toFixed(2);
    summary.replaceChildren(metrics([
      [`${start} mean NDVI`, number(stats.start_mean, 3)],
      [`${end} mean NDVI`, number(stats.end_mean, 3)],
      ["Mean NDVI change", change],
      [`Decrease of ${step} or more`, percent(stats.decrease_share)],
      [`Increase of ${step} or more`, percent(stats.increase_share)],
    ]), h("p", {class: "comparison-caption"}, "Calculated over pixels observed in both seasons."));
  }).catch(() => {
    if (!signal.aborted) summary.replaceChildren(unavailable("Paired NDVI statistics are unavailable for this run."));
  });
}

function spectral(run, signal, root) {
  if (run.archive_screening) {
    archiveSpectral(run, signal, root);
    return;
  }
  const annual = Object.keys(run.layers).filter(key => key.startsWith("annual-"));
  const keys = [...SPECTRAL.filter(key => run.layers[key]), ...annual];
  if (!keys.length) {root.append(unavailable()); return;}
  const comparison = h("div", {class: "compare"});
  root.append(para("NDVI describes vegetation greenness. NDBI highlights built surfaces and can respond to exposed soil. Composite colors use near infrared, red, and shortwave infrared."), comparison);
  const maps = [
    makeMap(run, signal, "Left comparison", comparison),
    makeMap(run, signal, "Right comparison", comparison),
  ];
  syncMaps(...maps);
  maps.forEach((map, index) => {
    const sideKeys = keys.filter(key => key !== (index === 0 ? "ndvi_present" : "ndvi_past"));
    const preferred = ["before", "after"][index];
    const initial = sideKeys.includes(preferred) ? preferred : (index === 0 ? sideKeys[0] : sideKeys.at(-1));
    addToggles(map, run, ["park"], ["park"]);
    if (!initial) {
      map.tools.append(unavailable("No observation or index is available for this side."));
      return;
    }
    map.tools.prepend(choose("Observation or index", sideKeys.map(key => [key,
      key === "before" ? `${run.period[0]} · first composite` : key === "after" ? `${run.period[1]} · second composite` : run.layers[key]]),
    initial, key => map.raster(key, {label: run.layers[key]})));
    map.raster(initial, {label: run.layers[initial]});
  });
  root.append(panel("Annual coverage",
    para("The annual composites use January–April observations. SR is surface reflectance, and TOA is top-of-atmosphere reflectance used in a fallback where configured."),
    table(Object.values(run.reports.coverage?.years || {}).map(row => row))));
}

const isPairedForecast = run => run.config.stats?.execution?.forecast_model === "paired_snapshot_rf";

function forecast(run, signal, root) {
  const stats = run.config.stats || {};
  root.append(metrics([
    ["Standing forest", unit(stats.standing_forest_ha, " ha", 1)],
    ["High-risk standing forest", unit(stats.high_risk_ha, " ha", 1)],
    ["Saved high-priority zones", number(stats.high_priority_zones, 0)],
    ["Average tree agreement", percent(stats.average_tree_agreement)],
  ]));
  dataMap(run, signal, root, {title: "Standing forest forecast", layers: ["forecast-rank", "probability", "forecast-bivariate", "forecast-observed"],
    vectors: ["park", "forecast-zones", "roads"], active: ["park"], initial: "forecast-rank"});
  root.append(note(run.config.disclaimer || "Inspect the forecast assumptions and verify priority areas in the field."),
    detail("How to read the forecast",
      para(isPairedForecast(run)
        ? "Rank is a percentile within eligible standing forest. Scenario probability projects the observed five-year transition to three years using a constant annual conversion rate."
        : "Rank is a percentile within eligible standing forest. Probability is the calibrated estimate for the saved forest-to-built target."),
      para("Tree agreement describes variation among tree scores. It is separate from the held-out evaluation and from any interval around the evaluation scores.")),
    raw("Forecast estimator and execution settings", stats.execution),
    links(link("Review forecast validation", validationHref("forecast"), true), link("Open patrol priorities", "#patrol")));
}

async function patrolPage(run, signal, root) {
  const isForecast = run.kind === "forecast";
  const key = isForecast ? "forecast-zones" : "historic-zones";
  if (!run.vectors[key]) {root.append(unavailable("No patrol geometry is saved for this run.")); return;}
  const map = makeMap(run, signal, "Saved priority areas", root);
  if (isForecast) map.boundaries(true, true, {parkOnly: true});
  else addToggles(map, run, ["park"], ["park"]);
  const results = panel("Ranked areas");
  const body = h("div");
  results.append(body);
  root.append(results);
  let sequence = 0;
  let evidenceVersion = 0;
  async function load(tier) {
    const version = ++sequence;
    evidenceVersion++;
    map.removeVector(key);
    body.replaceChildren(unavailable("Opening saved patrol areas…"));
    const query = `?tier=${encodeURIComponent(tier)}${isForecast ? "&scope=park" : ""}`;
    try {
      const geo = await json(base(run) + "/patrol" + query, signal);
      if (signal.aborted || version !== sequence) return;
      const rows = geo.features.map(feature => feature.properties);
      if (!rows.length) {
        body.replaceChildren(unavailable(isForecast ? "No saved areas in this tier lie fully inside the park."
          : "No saved areas match this tier."));
        return;
      }
      const selection = h("div", {class: "panel"});
      const byPriority = new Map();
      let selectedPriority = null;
      const selected = async row => {
        selectedPriority = row.priority;
        body.querySelectorAll("button[data-priority]").forEach(button => {
          const active = Number(button.dataset.priority) === selectedPriority;
          button.setAttribute("aria-pressed", active);
          button.closest("tr").classList.toggle("selected-row", active);
        });
        const chosen = ++evidenceVersion;
        const layer = byPriority.get(row.priority);
        if (layer) {
          map.controls.reveal(key);
          map.fit(layer.getBounds(), true);
          layer.openPopup();
        }
        selection.replaceChildren(h("h3", {}, `Area ${row.priority}`), metrics([
          ["Mean rank", unit(row.mean_rank, " / 100", 1)],
          ["Area", unit(row.area_ha, " ha", 2)],
          [isForecast ? (isPairedForecast(run) ? "Mean scenario probability" : "Mean calibrated probability") : "Nearest saved road", isForecast
            ? percent(row.mean_probability, 2) : unit(row.nearest_road_distance_m, " m", 0)],
          ["Study-area edge", unit(row.analysis_boundary_distance_m, " m", 0)],
        ]));
        if (!isForecast) {
          try {
            const series = await json(base(run) + `/evidence?priority=${row.priority}`, signal);
            if (!signal.aborted && chosen === evidenceVersion) selection.append(
              h("h3", {}, "Mean NDVI in annual composites"), bars(series, "year", "mean_ndvi", "Mean NDVI"));
          } catch (error) {
            if (!signal.aborted && chosen === evidenceVersion) selection.append(note(error.message, true));
          }
        }
      };
      const shapes = map.addVector(key, run.vectors[key], geo, selected, {showMarkers: isForecast});
      shapes.eachLayer(part => byPriority.set(part.feature.properties.priority, part));
      if (isForecast && version > 1) map.fit(shapes.getBounds(), true);
      body.replaceChildren(
        note(isForecast ? `Showing ${rows.length} saved areas fully inside the park boundary. Verify conditions and land status before action.`
          : "Ranked using the saved relative susceptibility scores. Road distances use the saved current OSM snapshot when available."),
        table(rows, [
          ["priority", "Rank", (value, row) => h("button", {type: "button", onclick: () => selected(row),
            "data-priority": value, "aria-pressed": value === selectedPriority,
            "aria-label": `Inspect priority ${value}`}, String(value))],
          ["latitude", "Latitude", value => number(value, 5)], ["longitude", "Longitude", value => number(value, 5)],
          ["mean_rank", "Mean rank"], ...(isForecast ? [
            ["mean_probability", "Probability", value => percent(value, 2)], ["mean_uncertainty", "Tree uncertainty"],
          ] : [["area_ha", "Area (ha)"]]),
          ["nearest_road_distance_m", "Nearest road (m)"], ["analysis_boundary_distance_m", "Study-area edge (m)"],
        ], {selected: row => row.priority === selectedPriority}),
        selection, links(...["GeoJSON", "KML", "GPX", "PDF"].map(kind => link(kind,
          !isForecast && kind === "GeoJSON"
            ? base(run) + "/download?file=model%2Fhigh_susceptibility_zones.geojson"
            : base(run) + `/export/${kind.toLowerCase()}` + query))));
      selection.replaceChildren(para(isForecast ? "Choose a map marker or table rank to inspect the area."
        : "Choose a table rank or a polygon to inspect its evidence."));
    } catch (error) {
      if (!signal.aborted && version === sequence) body.replaceChildren(note(error.message, true));
    }
  }
  if (isForecast) results.insertBefore(choose("Saved risk tier", [["High Risk", "High Risk"], ["Medium Risk", "Medium Risk"]],
    "High Risk", load), body);
  await load("High Risk");
}

async function insights(run, signal, root) {
  const isForecast = run.kind === "forecast";
  const data = await reports(run, signal, root, isForecast ? ["evaluation"] : ["importance", "metrics", "temporalImportance"]);
  if (signal.aborted) return;
  const evaluation = data.evaluation;
  const values = isForecast
    ? Object.entries(evaluation?.driver_importance || {}).map(([driver, score]) => ({driver, score}))
    : (Array.isArray(data.importance) ? data.importance : []);
  const card = panel(isForecast ? "Forecast predictor importance" : "Historical model predictor importance");
  const plot = h("div");
  const scores = isForecast ? [["score", "Saved driver importance"]]
    : [["impurity_importance", "Impurity importance"], ["permutation_importance", "Permutation importance"]];
  const draw = score => {
    const description = scores.find(([key]) => key === score)[1];
    plot.replaceChildren(bars([...values].sort((a, b) => (b[score] ?? -Infinity) - (a[score] ?? -Infinity)),
      "driver", score, description));
  };
  if (scores.length > 1 && values.length) card.append(choose("Importance method", scores, scores[0][0], draw));
  card.append(plot, para("Importance summarizes the fitted model across its data. Field evidence is needed to explain individual changes."));
  draw(scores[0][0]);
  root.append(card, raw("Model predictors and recorded settings", {
    features: evaluation?.feature_names || data.metrics?.feature_names || run.config.feature_names,
    settings: run.config.model || run.config.selected_parameters,
    evaluation_estimator: evaluation?.execution?.evaluation_model,
    forecast_estimator: evaluation?.execution?.forecast_model,
  }));
  if (isForecast && evaluation && !(evaluation.feature_names || []).includes("d_road")) {
    root.append(note("Dated road distance is absent from the selected evaluation feature list."));
  }
  if (!isForecast) root.append(raw("Separate change-type model results", data.metrics?.separate_domain_models),
    raw("Historical temporal feature importance", data.temporalImportance));
}

function validationRows(groups) {
  return Object.entries(groups || {}).map(([name, row]) => ({
    name, pixels: row.pixels, positives: row.positives, pr_auc: row.pr_auc, roc_auc: row.roc_auc, brier: row.brier_score,
    precision5: row.top_area?.["5"]?.precision, capture5: row.top_area?.["5"]?.capture,
    precision10: row.top_area?.["10"]?.precision, capture10: row.top_area?.["10"]?.capture,
    precision20: row.top_area?.["20"]?.precision, capture20: row.top_area?.["20"]?.capture,
  }));
}
const VALIDATION_FIELDS = [["name", "Model or cohort"], ["pixels", "Pixels"], ["positives", "Conversions"],
  ["pr_auc", "PR-AUC"], ["roc_auc", "ROC-AUC"], ["brier", "Brier score"],
  ["precision5", "Top 5% precision", value => percent(value)], ["capture5", "Top 5% capture", value => percent(value)],
  ["precision10", "Top 10% precision", value => percent(value)], ["capture10", "Top 10% capture", value => percent(value)],
  ["precision20", "Top 20% precision", value => percent(value)], ["capture20", "Top 20% capture", value => percent(value)]];

function forecastValidation(root, data) {
  const evaluation = data.evaluation;
  if (!evaluation) {root.append(unavailable("A matching forecast evaluation is unavailable.")); return;}
  const backtest = data.backtest;
  if (backtest) {
    root.append(panel("Rolling temporal backtest", backtest.status === "available"
      ? table(backtest.periods.flatMap(period => Object.entries(period.models).map(([model, scores]) => ({
        cutoff: period.cutoff, model: readable(model), roc_auc: scores.roc_auc, pr_auc: scores.pr_auc,
        precision_top_5pct: scores.precision_top_5pct, brier_score: scores.brier_score,
      })))) : note(backtest.message),
      raw("Cohorts, calibration and skipped periods", backtest)));
  }
  if (evaluation.execution?.forecast_model === "paired_snapshot_rf") {
    root.append(note("The 2021 and 2026 snapshots provide one observed transition. Independent three-year validation is unavailable."),
      panel("Observed training period", table(evaluation.training_cohorts)));
    return;
  }
  const choices = Object.keys(evaluation.pooled || {});
  const section = panel("Held-out forecast tests");
  const view = h("div");
  const draw = key => {
    const pooled = evaluation.pooled[key];
    const cohorts = Object.fromEntries((evaluation.cohorts || [])
      .filter(row => row.models?.[key]).map(row => [row.cohort, row.models[key]]));
    const gain = (pooled.gain_lift || []).map(row => ({...row, area: percent(row.fraction)}));
    view.replaceChildren(metrics([["PR-AUC", number(pooled.pr_auc, 3)], ["ROC-AUC", number(pooled.roc_auc, 3)],
      ["Top 10% area capture", percent(pooled.top_area?.["10"]?.capture)], ["Brier score", number(pooled.brier_score, 3)]]),
    table(validationRows(cohorts), VALIDATION_FIELDS),
    detail("Calibration reliability", table(pooled.reliability)),
    detail("Gain and lift", bars(gain, "area", "capture", "Capture share"), table(gain)),
    raw("Spatial block intervals for this model", evaluation.test_uncertainty?.models?.[key]));
  };
  const initial = choices.includes("multi_horizon_rf") ? "multi_horizon_rf" : choices[0];
  if (initial) {
    section.append(choose("Evaluation model", choices.map(key => [key, readable(key)]), initial, draw), view);
    draw(initial);
  } else section.append(unavailable());
  root.append(note("Forecast tests use satellite-derived conversion labels. PR-AUC and ROC-AUC are discrimination scores where higher is better. Lower Brier scores indicate better probability accuracy on comparable samples."),
    section, panel("Study design and comparisons",
      table([["Training", evaluation.train], ["Held-out evaluation", evaluation.test], ["Forecast", [evaluation.inference]]]
        .filter(([, periods]) => Array.isArray(periods)).flatMap(([group, periods]) => periods.filter(Array.isArray)
          .map(([start, end]) => ({group, start, end})))),
      raw("Label rules, execution and leakage controls", {
        target: evaluation.target, metrics_scope: evaluation.metrics_scope, execution: evaluation.execution,
        feature_periods: evaluation.feature_periods, block_size_m: evaluation.block_size_m,
        buffer_gap_m: evaluation.buffer_gap_m, training_cohorts: evaluation.training_cohorts,
      }),
      detail("Compare pooled models and ablations", table(validationRows(evaluation.pooled), VALIDATION_FIELDS),
        para("Random Forest horizon models use calibrated scores. Check each benchmark and ablation’s settings before interpreting differences.")),
      raw("Horizon comparison", data.horizon), raw("Spatial validation", evaluation.spatial_cv),
      raw("Spatial block sensitivity", evaluation.block_size_sensitivity),
      raw("SR / TOA fallback stratification", evaluation.toa_fallback),
      raw("Unavailable benchmark comparisons", evaluation.comparisons_unavailable)));
}

async function experimentValidation(root, signal) {
  const result = await json(experimentURL, signal);
  if (signal.aborted) return;
  const [start, end] = result.period;
  const scores = result.holdout;
  root.append(panel(`${start}–${end} tree-to-built experiment`,
    para(`${result.model} · held-out northern area · ${number(scores.n, 0)} cells · ${number(scores.positives, 0)} satellite-labelled changes`),
    metrics([["Held-out ROC-AUC", number(scores.roc_auc, 3)], ["Held-out PR-AUC", number(scores.pr_auc, 3)],
      ["Top 5% precision", percent(scores.precision_top_5pct)]]),
    para("This test measures how well the model ranks historical tree-to-built changes identified by satellite imagery."),
    scores.leakage_review_flag
      ? note("High development scores were strongly influenced by proximity to existing built land. Independent confirmation of the changes is pending.", true)
      : scores.pending_manual_validation ? note("Independent confirmation of the satellite labels is pending.") : null),
  panel(`Development results · ${result.folds} spatial folds`, table(result.development, [
    ["model", "Model"], ["roc_auc_mean", "ROC-AUC mean", value => number(value, 3)],
    ["roc_auc_sd", "ROC-AUC SD", value => number(value, 3)],
    ["pr_auc_mean", "PR-AUC mean", value => number(value, 3)],
    ["precision_top_5pct_mean", "Top 5% precision", value => percent(value)],
  ])));
}

async function validation(run, signal, root) {
  const isForecast = run.kind === "forecast";
  const data = await reports(run, signal, root, isForecast ? ["evaluation", "horizon", "backtest"] : ["metrics", "temporal", "review", "toa"]);
  if (signal.aborted) return;
  if (isForecast) {forecastValidation(root, data); return;}
  const result = data.metrics;
  const cv = result?.spatial_cv;
  if (!cv) root.append(unavailable("Spatial cross-validation metrics are unavailable."));
  else {
    const rows = Object.entries(cv).map(([metric, values]) => ({metric: readable(metric), ...values}));
    const gain = (result.holdout?.gain_lift_curve || []).map(row => (typeof row === "object" ? row : {}));
    root.append(panel("Spatially grouped cross-validation",
      metrics([["ROC-AUC mean ± SD", `${number(cv.roc_auc?.mean, 3)} ± ${number(cv.roc_auc?.std, 3)}`], ["PR-AUC mean", number(cv.pr_auc?.mean, 3)],
        ["Top 10% capture mean", percent(cv.top_10pct_capture?.mean)]]),
      para("These scores use screening labels. The separate temporal test and any independent reviewer assessment use different evaluation designs."),
      table(run.spatial_evidence?.baselines || []), table(rows), raw("Spatial validation design", result.spatial_validation_design),
      raw("Same-fold baseline and ablation results", result.model_comparisons),
      raw("Block-size sensitivity", result.block_size_sensitivity),
      detail("Held-out gain and lift", table(gain))));
  }
  root.append(panel("Temporal evaluation",
    para("Temporal comparisons use the saved date and feature eligibility rules. Review the leakage note and any limits on eligible training pairs."),
    raw("Saved temporal evaluation", data.temporal || result?.temporal_evaluation), raw("TOA stratification", data.toa)),
  panel("Independent reviewer validation",
    para(run.config.validation_status || "Independent validation status is unavailable."),
    raw("Saved reviewer report", data.review), links(link("Download reviewer guide", "/api/guide"))));
}

function method(run, signal, root) {
  root.append(panel("From satellite observations to field review",
    h("ol", {class: "method-list"},
      h("li", {}, "Define the Bannerghatta study area using the park boundary and the saved analysis mask. An official ESZ can be applied during live processing."),
      h("li", {}, "Build cloud-masked Sentinel-2 composites. Historical comparisons can broaden their date windows to improve clear-pixel coverage. Annual analysis uses January–April sidecars."),
      h("li", {}, "Compare saved vegetation and built-up indices and apply the project’s screening rules. Review imagery quality, season, and rainfall before interpreting candidates."),
      h("li", {}, "Train and evaluate the historical spatial rank model using screening labels. The separate forecast uses dated forest-to-built labels, held-out future cohorts, and probability calibration."),
      h("li", {}, "Inspect high-ranked areas and use the saved field outputs to plan checks. Field or official reference evidence is needed for a determination."))),
    panel("Available run provenance", run ? raw("Source and boundary metadata", {
      provenance: run.provenance, grid: run.config.grid, development: run.config.stats?.execution,
      source: run.config.compositing?.source, coverage: run.config.compositing?.annual_sr_toa_coverage,
      boundary: run.config.boundary, target: run.config.target, data_sources: run.config.data_sources,
    }) : unavailable("Select a saved run to inspect its provenance.")));
}

async function runPage(run, signal, root) {
  const data = await reports(run, signal, root, ["timing"]);
  if (signal.aborted) return;
  const timings = Array.isArray(data.timing) ? data.timing : (data.timing?.stages || []);
  root.append(panel("Processing stages", bars(timings, "stage", "seconds", "Seconds"),
    detail("Timing data", table(timings))),
    panel("Saved run configuration", raw("Configuration or completion manifest", run.config),
      table(listing(run.config.warnings), [["key", "Warning flag"], ["value", "Recorded value"]]),
      links(link("Browse artifacts", "#downloads"))),
    panel("Original Streamlit controls",
      para("For a fresh date pair, Earth Engine download, threshold recalculation, review sample or label submission, launch Streamlit from the project root."),
      h("pre", {}, ".\\.venv\\Scripts\\python.exe -m streamlit run app.py"),
      para("Use the Forecast results folder control there to open a precomputed forecast.")));
}

async function slackStatus(signal, root) {
  const descriptions = {
    enabled: "Delivery configured. The local Slack worker sends queued notifications.",
    disabled: "Slack delivery is off.",
    error: "Slack configuration needs attention. Run the offline Slack doctor from the project folder.",
  };
  const status = para("Checking Slack configuration…");
  root.append(panel("Slack notifications", status));
  try {
    const {slack} = await json("/api/health", signal);
    status.textContent = descriptions[slack] || "Slack status is unavailable.";
  } catch {
    if (!signal.aborted) status.textContent = "Slack status is unavailable.";
  }
}

function downloadPage(run, signal, root) {
  const groups = [
    ["Maps and satellite imagery", file => /\.(tif|geojson|npz)$/.test(file) && !file.startsWith("validation/")],
    ["Model evaluation and supporting evidence", file => /^(model|screening|validation|cause_evidence)\//.test(file)],
    ["Run metadata and input reports", () => true],
  ];
  const remaining = [...run.files];
  for (const [label, matches] of groups) {
    const files = remaining.filter(row => matches(row.file));
    for (const row of files) remaining.splice(remaining.indexOf(row), 1);
    if (files.length) root.append(panel(label, table(files, [
      ["file", "Artifact", name => h("a", {href: base(run) + "/download?file=" + encodeURIComponent(name)}, name)],
      ["bytes", "Source size (KiB)", bytes => number(bytes / 1024, 1)],
      ["sanitized", "Delivery", masked => masked ? "JSON with private fields removed" : "Saved file"],
    ])));
  }
  if (!run.files.length) root.append(unavailable("There are no downloadable files for this run."));
  root.append(panel("Field and reviewer exports", links(link("Open patrol exports", "#patrol"), link("Download reviewer guide", "/api/guide"))));
}

const renderers = {
  overview, historical, spectral, forecast, patrol: patrolPage, insights, validation, method, runs: runPage, downloads: downloadPage,
};

function eligible(track, params) {
  return state.runs.filter(run => run.kind === track && (params.get("demo") === "1" || run.provenance !== "SYNTHETIC")
    && !(route() === "validation" && track === "historical" && run.archive_screening));
}

function setYears(track, start, end) {
  const url = new URL(location.href);
  url.searchParams.set("workflow", track);
  if (start && end) {
    url.searchParams.set("start", start);
    url.searchParams.set("end", end);
  } else {
    url.searchParams.delete("start");
    url.searchParams.delete("end");
  }
  if (url.href !== location.href) history.replaceState(null, "", url);
}

async function refresh(notice = "") {
  if (!state.runs) return;
  state.aborted?.abort();
  state.aborted = new AbortController();
  const signal = state.aborted.signal;
  const page = route();
  const params = new URLSearchParams(location.search);
  const track = workflow(page, params);
  const evaluation = EVALUATION_WORKFLOWS.some(([key]) => key === params.get("evaluation"))
    ? params.get("evaluation") : "tree-to-built";
  const isExperiment = page === "validation" && evaluation === "tree-to-built";
  const yearPanel = ui["source-status"].closest("section");
  yearPanel.hidden = isExperiment;
  const [eyebrow, name, description] = PAGES[page];
  ui["end-year-label"].textContent = track === "forecast" ? "Forecast year" : "End year";
  for (const nav of document.querySelectorAll("nav a")) {
    if (nav.hash === `#${page}`) nav.setAttribute("aria-current", "page");
    else nav.removeAttribute("aria-current");
  }
  document.title = `${name} · Bannerghatta Forest Monitor`;
  ui.heading.replaceChildren(h("div", {class: "eyebrow"}, eyebrow), h("h1", {}, name), h("p", {class: "lede"}, description));

  const matching = eligible(track, params);
  const urlPair = [params.get("start"), params.get("end")];
  const requested = params.has("start") && params.has("end") && (!params.has("workflow") || params.get("workflow") === track)
    ? urlPair : state.selected[track];
  const exact = matching.find(run => run.years[0] === requested?.[0] && run.years[1] === requested[1]);
  const selection = exact || matching[0];
  const [start, end] = selection?.years || [];
  options(ui["start-year"], yearOptions(matching.map(run => run.years[0])), start);
  options(ui["end-year"], yearOptions(matching.filter(run => run.years[0] === start).map(run => run.years[1])), end);
  ui["source-status"].closest("section").classList.toggle("demo", selection?.provenance === "SYNTHETIC");
  const root = h("div");
  ui.view.replaceChildren(root);
  if (page === "validation") {
    root.append(choose("Evaluation workflow", EVALUATION_WORKFLOWS, evaluation, value => {
        const url = new URL(location.href);
        url.searchParams.set("evaluation", value);
        history.replaceState(null, "", url);
        refresh();
      }));
  }
  if (isExperiment) {
    const waiting = unavailable("Opening saved experiment results…");
    root.append(waiting);
    try {
      await experimentValidation(root, signal);
    } catch {
      if (!signal.aborted) root.append(unavailable("Saved tree-to-built experiment results are unavailable."));
    } finally {
      waiting.remove();
    }
    return;
  }
  if (page === "validation") {
    root.append(links(link("Open updated tree-to-built ROC-AUC and PR-AUC", validationHref("tree-to-built"))));
  }
  if (page === "runs") void slackStatus(signal, root);
  if (!selection) {
    ui["source-status"].textContent = track === "forecast" ? "No saved forecast years are available." : "No saved comparison years are available.";
    setYears(track);
    if (page === "method") method(null, signal, root);
    return;
  }
  if (requested && !exact) notice = `That pair is unavailable. Showing ${start} to ${end}.`;
  const source = selection.provenance === "SYNTHETIC" ? "Demo data"
    : track === "forecast" ? `${Number(end) - Number(start)}-year forecast horizon`
    : selection.archive_screening ? "January to April satellite observations" : `Observed ${selection.period.join(" to ")}`;
  ui["source-status"].textContent = [notice, source].filter(Boolean).join(" ");
  state.selected[track] = selection.years;
  setYears(track, start, end);

  const waiting = unavailable("Opening results…");
  root.append(waiting);
  try {
    const run = await json(base(selection), signal);
    if (signal.aborted) return;
    waiting.remove();
    if (run.errors.length) root.append(note("Some saved run metadata could not be read.", true));
    await renderers[page](run, signal, root);
  } catch (error) {
    if (!signal.aborted) {waiting.remove(); root.append(note(error.message, true));}
  }
}

ui["start-year"].addEventListener("change", () => {
  const params = new URLSearchParams(location.search);
  const track = workflow(route(), params);
  const start = ui["start-year"].value;
  const previous = ui["end-year"].value;
  const ends = eligible(track, params).filter(run => run.years[0] === start).map(run => run.years[1]);
  const end = ends.reduce((nearest, candidate) => {
    const gap = Math.abs(Number(candidate) - Number(previous));
    const best = Math.abs(Number(nearest) - Number(previous));
    return gap < best || (gap === best && candidate > nearest) ? candidate : nearest;
  });
  setYears(track, start, end);
  refresh(end === previous ? "" : `End year changed to ${end}.`);
});
ui["end-year"].addEventListener("change", () => {
  const track = workflow(route(), new URLSearchParams(location.search));
  setYears(track, ui["start-year"].value, ui["end-year"].value);
  refresh();
});
ui["mobile-toggle"].addEventListener("click", () => {
  const open = ui.sidebar.classList.toggle("open");
  ui["mobile-toggle"].setAttribute("aria-expanded", open);
});
ui.presentation.addEventListener("click", () => {
  const enabled = document.body.classList.toggle("present");
  ui.presentation.setAttribute("aria-pressed", enabled);
  ui.presentation.textContent = enabled ? "Exit presentation" : "Presentation view";
});
addEventListener("hashchange", () => {
  if (!Object.hasOwn(PAGES, location.hash.slice(1))) return;
  ui.sidebar.classList.remove("open");
  ui["mobile-toggle"].setAttribute("aria-expanded", "false");
  refresh();
  document.querySelector("main").focus({preventScroll: true});
  window.scrollTo(0, 0);
});

async function loadYears() {
  ui["source-status"].textContent = "Loading available years…";
  try {
    const catalog = await json("/api/runs");
    state.runs = catalog.runs.flatMap(run => {
      const years = run.period.map(value => String(value).slice(0, 4));
      return years.every(year => /^\d{4}$/.test(year)) && years[0] < years[1] ? [{...run, years}] : [];
    });
    await refresh();
  } catch (error) {
    ui["source-status"].textContent = "The available years could not be loaded.";
    ui.view.replaceChildren(note(error.message, true),
      h("button", {type: "button", onclick: loadYears}, "Retry"));
  }
}
await loadYears();
