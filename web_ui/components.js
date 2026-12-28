export function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.flat().filter(child => child != null));
  return node;
}

export const unavailable = (text = "This output is unavailable for the selected run.") =>
  element("p", {class: "empty"}, text);
export const note = (text, warning = false) => element("p", {class: warning ? "notice warn" : "notice"}, text);
export const title = text => element("h2", {}, text);
export const readable = key => String(key).replaceAll("_", " ").replaceAll("->", " → ");
export const number = (value, digits = 2) => typeof value === "number" && Number.isFinite(value)
  ? value.toLocaleString("en-IN", {maximumFractionDigits: digits}) : "Unavailable";
export const unit = (value, suffix, digits) => typeof value === "number" ? number(value, digits) + suffix : "Unavailable";
export const percent = (value, digits = 1) => typeof value === "number" ? unit(value * 100, "%", digits) : "Unavailable";
export const panel = (name, ...items) => element("section", {class: "panel"}, name ? title(name) : null, ...items);
export const link = (label, href, primary = false) => element("a", {class: primary ? "button primary" : "button", href}, label);

export function metrics(rows) {
  return element("dl", {class: "metrics"}, rows.map(([label, value]) =>
    element("div", {class: "metric"}, element("dt", {}, label), element("dd", {}, value))));
}

export function detail(label, ...items) {
  return element("details", {}, element("summary", {}, label), ...items);
}

export function format(value) {
  if (value == null) return "Unavailable";
  if (typeof value === "number") return number(value, 6);
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function raw(label, obj) {
  return detail(label, obj == null ? unavailable() : element("pre", {}, JSON.stringify(obj, null, 2)));
}

export function table(rows, columns = null, {pageSize = 20, selected = () => false} = {}) {
  if (!rows?.length) return unavailable("No rows are available for this selection.");
  const fields = columns || Object.keys(rows[0]).map(key => [key, readable(key)]);
  let page = 0;
  let by = null;
  let ascending = true;
  const body = element("tbody");
  const caption = element("span", {"aria-live": "polite"});
  const prev = element("button", {type: "button", onclick: () => {page--; draw();}}, "Previous");
  const next = element("button", {type: "button", onclick: () => {page++; draw();}}, "Next");
  const head = element("tr", {}, fields.map(([key, label]) => element("th", {scope: "col"},
    element("button", {type: "button", onclick: () => {
      ascending = by === key ? !ascending : true;
      by = key;
      page = 0;
      draw();
    }}, label))));
  function draw() {
    const sorted = by ? [...rows].sort((a, b) => {
      if (a[by] == null || b[by] == null) return a[by] == null ? (b[by] == null ? 0 : 1) : -1;
      const order = typeof a[by] === "number" && typeof b[by] === "number"
        ? a[by] - b[by] : String(a[by]).localeCompare(String(b[by]), undefined, {numeric: true});
      return ascending ? order : -order;
    }) : rows;
    fields.forEach(([key], index) => {
      if (key === by) head.children[index].setAttribute("aria-sort", ascending ? "ascending" : "descending");
      else head.children[index].removeAttribute("aria-sort");
    });
    body.replaceChildren(...sorted.slice(page * pageSize, (page + 1) * pageSize).map(row =>
      element("tr", {class: selected(row) ? "selected-row" : null}, fields.map(([key, , formatter]) => {
        const value = formatter ? formatter(row[key], row) : format(row[key]);
        return element("td", {}, value);
      }))));
    prev.disabled = page === 0;
    next.disabled = (page + 1) * pageSize >= rows.length;
    caption.textContent = `${page * pageSize + 1}–${Math.min(rows.length, (page + 1) * pageSize)} of ${rows.length}`;
  }
  draw();
  return element("div", {}, element("div", {class: "table-wrap", tabindex: "0", "aria-label": "Data table"},
    element("table", {}, element("thead", {}, head), body)),
    rows.length > pageSize ? element("div", {class: "table-tools"}, prev, next, caption) : null);
}

export function bars(rows, nameKey, valueKey, valueLabel) {
  const values = (rows || []).filter(row => Number.isFinite(row[valueKey]));
  if (!values.length) return unavailable();
  const scale = Math.max(1e-9, ...values.map(row => Math.abs(row[valueKey])));
  return element("div", {}, element("div", {class: "chart", "aria-label": valueLabel}, values.map(row => {
    const value = row[valueKey];
    return element("div", {class: "chart-row"}, element("span", {}, readable(row[nameKey])),
      element("span", {class: "chart-track", "aria-hidden": "true"},
        element("span", {class: value < 0 ? "chart-bar negative" : "chart-bar",
          style: `--bar-size:${100 * Math.abs(value) / scale}%`})), element("span", {}, number(value, 4)));
  })), detail("Chart values", table(values, [[nameKey, "Item"], [valueKey, valueLabel]])));
}

export async function request(url, signal) {
  const response = await fetch(url, {signal});
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || "The local viewer could not open the selected result.");
  }
  return response;
}

export async function json(url, signal) {
  return (await request(url, signal)).json();
}
