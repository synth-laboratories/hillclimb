"use strict";

const byId = (id) => document.getElementById(id);
const state = JSON.parse(byId("initial-state").textContent);
const live = state.live;
let current = state;
let selection = null;
let selectedMetric = null;
const rowElements = new Map();
const viewContainer = byId("panel-views");
const viewElements = new Map(Array.from(viewContainer.children, (item) => [item.dataset.view, item]));
let viewsSignature = "";
let evidenceChoicesSignature = "";
let detailSignature = "";
let chartSignature = "";
let temperSignature = "";
let sourceSignature = "";
let tableModel = null;

function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function svgElement(tag, attributes, text) {
  const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  if (text !== undefined) item.textContent = text;
  return item;
}

const rowKey = (row) => JSON.stringify(row.key);
const label = (name) => name.replaceAll("_", " ");
const present = (value) => value === undefined || value === null
  ? "—"
  : typeof value === "object" ? JSON.stringify(value) : String(value);
const currentRow = () => current.rows.find((row) => rowKey(row) === selection);
const hasView = (view) => current.views.includes(view);
const hasLinkedView = () => hasView("timeline") || hasView("evidence");

function choose(key) {
  selection = key;
  updateSelection();
  if (hasView("evidence")) renderDetails();
}

function selectionButton(text, key) {
  const button = element("button", text);
  button.type = "button";
  button.dataset.select = key;
  button.addEventListener("click", () => choose(key));
  return button;
}

function updateSelection() {
  if (selection !== null && hasView("evidence")) byId("evidence-row").value = selection;
  for (const node of document.querySelectorAll("[data-select]")) {
    const selected = node.dataset.select === selection;
    node.setAttribute("aria-pressed", selected);
    if (node.closest("tr")) node.closest("tr").dataset.selected = selected;
  }
}

function describeMeasurement(measurement) {
  const availability = measurement.availability ?? "observed";
  const source = [measurement.split, measurement.measurement_kind, measurement.cohort]
    .filter((value) => value !== undefined).join(" · ");
  return availability === "observed"
    ? `${present(measurement.value)} ${measurement.unit} · ${source}`
    : `${present(measurement.value)} ${measurement.unit} · ${source} · ${availability}`;
}

function detailFields(content, fields) {
  const list = element("dl");
  for (const [field, value] of Object.entries(fields)) {
    list.append(element("dt", label(field)), element("dd", present(value)));
  }
  content.append(list);
}

function renderDetails() {
  const row = currentRow();
  const signature = JSON.stringify(row);
  if (signature === detailSignature) return;
  detailSignature = signature;
  const content = byId("details");
  content.replaceChildren();
  byId("detail-selection").textContent = row ? row.row_id : "";
  byId("detail-byline").textContent = row ? `${row.stream_id} · #${row.cursor}` : "";
  if (!row) {
    content.append(element("p", "No rows available", "empty"));
    return;
  }
  const {artifact, diff_artifact: diffArtifact, measurements, ...fields} = row.fields;
  detailFields(content, fields);
  if (measurements?.length) {
    content.append(element("h3", "Measurements"));
    const list = element("ul");
    for (const point of measurements) {
      list.append(element("li", `${point.objective_id} · ${describeMeasurement(point)} · ${point.evidence_id}`));
    }
    content.append(list);
  }
  if (diffArtifact) renderArtifact(content, diffArtifact);
  if (artifact) renderArtifact(content, artifact);
  if (row.kind === "artifact") renderArtifact(content, row.fields);
}

function renderArtifact(content, artifact) {
  content.append(element("h3", artifact.title));
  content.append(element("p", [artifact.artifact_id, artifact.media_type, artifact.sha256].filter(Boolean).join(" · ")));
  if (!Object.hasOwn(artifact, "content")) return;
  const value = artifact.content;
  if (typeof value !== "string") {
    content.append(element("pre", JSON.stringify(value, null, 2)));
    return;
  }
  if (artifact.media_type !== "text/x-diff" && artifact.media_type !== "text/x-patch") {
    content.append(element("pre", value));
    return;
  }
  const body = element("pre");
  const lines = value.split("\n");
  for (const [index, line] of lines.entries()) {
    const style = line.startsWith("+") ? "diff-add" : line.startsWith("-") ? "diff-del" : "";
    body.append(element("span", index === lines.length - 1 ? line : `${line}\n`, style));
  }
  content.append(body);
}

function tableColumns(rows) {
  if (current.columns.length) return current.columns;
  return rows.some((row) => row.kind === "candidate")
    ? ["phase", "decision", "lane", "hypothesis"]
    : ["kind", "stream", "cursor"];
}

function rowCell(row, field) {
  if (field === "kind") return row.kind;
  if (field === "stream") return row.stream_id;
  if (field === "cursor") return row.cursor;
  return Object.hasOwn(row.fields, field) ? row.fields[field] : undefined;
}

function createTable(columns) {
  const table = element("table");
  const head = element("thead");
  const header = element("tr");
  for (const name of ["ID", ...columns]) {
    const cell = element("th", label(name));
    cell.scope = "col";
    header.append(cell);
  }
  const body = element("tbody");
  head.append(header);
  table.append(head, body);
  byId("rows").replaceChildren(table);
  rowElements.clear();
  return {columns, body};
}

function renderRows() {
  const rows = current.rows;
  byId("rows-title").textContent = rows.some((row) => row.kind === "candidate") ? "Candidates" : "Rows";
  byId("row-summary").textContent = `${rows.length} · ${current.panel_id}`;
  if (!rows.length) {
    byId("rows").replaceChildren(element("p", "No rows available", "empty"));
    tableModel = null;
    return;
  }
  const columns = tableColumns(rows);
  const rowControls = hasView("evidence") || hasView("measurements");
  if (!tableModel || JSON.stringify(columns) !== JSON.stringify(tableModel.columns)
      || rowControls !== tableModel.rowControls) {
    tableModel = {...createTable(columns), rowControls};
  }
  const retained = new Set(rows.map(rowKey));
  for (const [key, node] of rowElements) {
    if (!retained.has(key)) {
      node.remove();
      rowElements.delete(key);
    }
  }
  for (const [index, row] of rows.entries()) {
    const key = rowKey(row);
    let node = rowElements.get(key);
    if (!node) {
      node = element("tr");
      const identity = element("td");
      if (rowControls) identity.append(selectionButton(row.row_id, key));
      else identity.textContent = row.row_id;
      node.append(identity, ...columns.map(() => element("td")));
      rowElements.set(key, node);
    }
    for (const [column, name] of columns.entries()) {
      const cell = node.cells[column + 1];
      const value = present(rowCell(row, name));
      if (cell.textContent !== value) cell.textContent = value;
    }
    const placed = tableModel.body.rows[index];
    if (node !== placed) tableModel.body.insertBefore(node, placed ?? null);
  }
}

function timeline() {
  const rows = new Map(current.rows.map((row) => [rowKey(row), row]));
  const candidateEvents = current.events.filter((event) => event.kind === "candidate");
  const candidateRevision = new Map();
  const steps = new Map();
  for (const event of candidateEvents) {
    const payload = event.payload;
    const key = JSON.stringify([event.stream_id, event.kind, payload.candidate_id]);
    if (!steps.has(key)) steps.set(key, {label: payload.candidate_id, key, cursor: event.cursor});
  }
  const series = new Map();
  for (const event of current.events) {
    const {stream_id: streamId, event_id: eventId, kind, payload, cursor} = event;
    const candidateKey = JSON.stringify([streamId, "candidate", payload.candidate_id]);
    if (kind === "candidate") {
      candidateRevision.set(candidateKey, payload.candidate_revision);
      continue;
    }
    if (kind !== "measurement") continue;
    const row = rows.get(candidateKey);
    let key = JSON.stringify([streamId, kind, eventId]);
    let name = streamId;
    if (row) {
      // A chart click must resolve to the revision shown by the details pane.
      if (candidateRevision.get(candidateKey) !== row.fields.candidate_revision) continue;
      key = candidateKey;
      name = row.row_id;
    }
    const dimensions = [streamId, payload.objective_id, payload.split, payload.unit, payload.measurement_kind];
    if (payload.cohort !== undefined) dimensions.push(payload.cohort);
    const id = JSON.stringify(dimensions);
    if (!series.has(id)) series.set(id, {dimensions, points: []});
    const availability = payload.availability ?? "observed";
    series.get(id).points.push({
      cursor, key: rows.has(key) ? key : null, label: name, availability,
      value: availability === "observed" ? payload.value : null,
    });
  }
  return {steps: [...steps.values()], series};
}

function renderChart() {
  const {steps, series} = timeline();
  const metric = byId("metric");
  if (!series.has(selectedMetric)) selectedMetric = series.keys().next().value ?? null;
  const entry = series.get(selectedMetric);
  const linked = hasLinkedView();
  const signature = JSON.stringify([steps, [...series.keys()], entry, linked]);
  if (signature === chartSignature) return;
  chartSignature = signature;
  metric.replaceChildren();
  for (const [key, {dimensions}] of series) {
    const option = element("option", dimensions.join(" · "));
    option.value = key;
    metric.append(option);
  }
  if (selectedMetric !== null) metric.value = selectedMetric;
  byId("metric-control").hidden = !series.size;
  const observed = entry?.points.filter((point) => Number.isFinite(point.value)).length;
  byId("chart-summary").textContent = entry ? `${observed} observed · ${entry.points.length - observed} gaps` : "";
  const chart = byId("chart");
  chart.replaceChildren();
  if (entry) renderPlot(chart, entry.points);
  else chart.append(element("p", "No measurements available", "empty"));
  if (linked && steps.length) {
    const controls = element("div", undefined, "chart-step");
    for (const step of steps) controls.append(selectionButton(step.label, step.key));
    chart.append(controls);
  }
}

function renderPlot(container, points) {
  const scores = points.filter((point) => Number.isFinite(point.value));
  if (!scores.length) {
    container.append(element("p", "No observed scores", "empty"));
    return;
  }
  const xMin = points[0].cursor;
  const xSpan = points[points.length - 1].cursor - xMin;
  const yMin = Math.min(...scores.map((point) => point.value));
  const yMax = Math.max(...scores.map((point) => point.value));
  const valueScale = Math.max(Math.abs(yMin), Math.abs(yMax), 1);
  const ySpan = yMax / valueScale - yMin / valueScale;
  const x = (cursor) => xSpan ? 74 + 904 * ((cursor - xMin) / xSpan) : 526;
  const y = (value) => ySpan ? 194 - 164 * ((value / valueScale - yMin / valueScale) / ySpan) : 112;
  const svg = svgElement("svg", {viewBox: "0 0 1000 225", class: "chart-plot"});
  const levels = yMin === yMax ? [yMin] : [yMax, yMin / 2 + yMax / 2, yMin];
  for (const level of levels) {
    svg.append(svgElement("line", {x1: 74, x2: 978, y1: y(level), y2: y(level), class: "chart-grid"}));
    svg.append(svgElement("text", {x: 4, y: y(level) + 4, class: "chart-label"}, String(Number(level.toPrecision(6)))));
  }
  svg.append(svgElement("text", {x: 74, y: 215, class: "chart-label"}, `Cursor ${xMin}`));
  if (xSpan) {
    svg.append(svgElement("text", {x: 978, y: 215, class: "chart-label", "text-anchor": "end"}, String(points[points.length - 1].cursor)));
  }
  let path = "";
  let gap = true;
  for (const point of points) {
    if (!Number.isFinite(point.value)) {
      gap = true;
      continue;
    }
    path += `${gap ? "M" : " L"}${x(point.cursor)} ${y(point.value)}`;
    gap = false;
  }
  svg.append(svgElement("path", {d: path, class: "chart-line"}));
  for (const point of scores) {
    const pointLabel = `${point.label} · ${point.value} · #${point.cursor}`;
    const circle = svgElement("circle", {
      cx: x(point.cursor), cy: y(point.value), r: 5, class: "chart-point",
    });
    circle.append(svgElement("title", {}, pointLabel));
    if (point.key !== null && hasLinkedView()) {
      circle.dataset.select = point.key;
      circle.setAttribute("role", "button");
      circle.setAttribute("tabindex", "0");
      circle.setAttribute("aria-label", pointLabel);
      circle.addEventListener("click", () => choose(point.key));
      circle.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          choose(point.key);
        }
      });
    }
    svg.append(circle);
  }
  container.append(svg);
}

function temperValue(value) {
  if (!value || typeof value !== "object" || !Object.hasOwn(value, "availability")) {
    return present(value);
  }
  const score = value.value === null ? "—" : present(value.value);
  const count = value.pair_count === undefined ? null : `${value.pair_count} measured pairs`;
  return [value.name, score, value.unit, value.availability, count]
    .filter((value) => value !== undefined && value !== null)
    .join(" · ");
}

function renderTemper() {
  const boxes = current.temper_readings;
  const signature = JSON.stringify(boxes);
  if (signature === temperSignature) return;
  temperSignature = signature;
  const content = byId("temper");
  if (!boxes.length) {
    content.replaceChildren(element("p", "No Temper boxes", "empty"));
    return;
  }
  const table = element("table");
  const head = element("thead");
  const header = element("tr");
  for (const name of ["Box", "State", "Output", "Source"]) {
    const cell = element("th", name);
    cell.scope = "col";
    header.append(cell);
  }
  head.append(header);
  const body = element("tbody");
  for (const box of boxes) body.append(temperRow(box));
  table.append(head, body);
  content.replaceChildren(table);
}

function temperRow(box) {
  const row = element("tr");
  const {box_id: id, box_revision: revision, source_stream_id: source, source_cursor: cursor, error} = box.context;
  const identity = element("th", id);
  identity.scope = "row";
  identity.append(element("p", box.output_stream_id));
  const state = element("td", present(box.state));
  if (error !== undefined) state.append(element("p", error, "temper-error"));
  const output = element("td", box.has_output ? temperValue(box.output) : "—");
  row.append(identity, state, output, element("td", `rev ${revision} · ${source} #${cursor}`));
  return row;
}

function renderSources() {
  const sources = current.sources;
  const signature = JSON.stringify(sources);
  if (signature === sourceSignature) return;
  sourceSignature = signature;
  byId("sources-card").hidden = !sources.length;
  const content = byId("sources");
  content.replaceChildren();
  for (const source of sources) {
    const item = element("li");
    item.append(element("strong", source.stream_id));
    if (source.health === "unavailable") item.append(" · ", element("span", "Unavailable", "temper-error"));
    if (source.state !== undefined) item.append(` · ${source.state}`);
    const observedAt = new Date(source.observed_at * 1000);
    if (Number.isFinite(observedAt.getTime())) {
      const iso = observedAt.toISOString();
      const timestamp = element("time", `${iso.slice(0, 10)} ${iso.slice(11, 19)} UTC`);
      timestamp.dateTime = iso;
      timestamp.title = "Latest observation";
      item.append(" · ", timestamp);
    }
    content.append(item);
  }
}

function setStatus(text, degraded = false) {
  const status = byId("status");
  if (status.textContent !== text) status.textContent = text;
  status.dataset.degraded = degraded;
}

function applyViews() {
  const signature = JSON.stringify(current.views);
  if (signature === viewsSignature) return;
  viewsSignature = signature;
  for (const [name, item] of viewElements) item.hidden = !hasView(name);
  current.views.forEach((name, index) => {
    const item = viewElements.get(name);
    if (viewContainer.children[index] !== item) {
      viewContainer.insertBefore(item, viewContainer.children[index] ?? null);
    }
  });
  const timeline = current.views.indexOf("timeline");
  const evidence = current.views.indexOf("evidence");
  viewContainer.dataset.pair = timeline >= 0 && evidence >= 0 && Math.abs(timeline - evidence) === 1;
}

function renderEvidenceChoices() {
  const choices = current.rows.map((row) => [rowKey(row), row.row_id, row.stream_id]);
  byId("evidence-control").hidden = hasView("timeline") || current.rows.length < 2;
  const signature = JSON.stringify(choices);
  if (signature === evidenceChoicesSignature) return;
  evidenceChoicesSignature = signature;
  const select = byId("evidence-row");
  select.replaceChildren();
  for (const [key, name, source] of choices) {
    const option = element("option", `${name} · ${source}`);
    option.value = key;
    select.append(option);
  }
}

function render(payload) {
  current = payload;
  document.title = payload.title;
  byId("title").textContent = payload.title;
  if (!currentRow()) selection = payload.rows.length ? rowKey(payload.rows[0]) : null;
  applyViews();
  if (hasView("timeline")) renderRows();
  if (hasView("measurements")) renderChart();
  if (hasView("evidence")) {
    renderEvidenceChoices();
    renderDetails();
  }
  renderTemper();
  renderSources();
  updateSelection();
  setLiveStatus();
}

function setLiveStatus() {
  const windowLabel = current.truncated ? " · partial history" : "";
  setStatus(`${live ? "Live" : "Capture"} · rev ${current.revision} · #${current.cursor}${windowLabel}`);
}

byId("evidence-row").addEventListener("change", (event) => choose(event.target.value));
byId("metric").addEventListener("change", (event) => {
  selectedMetric = event.target.value;
  renderChart();
  updateSelection();
});
render(state);

async function refresh() {
  const request = new AbortController();
  const deadline = setTimeout(() => request.abort(), 8000);
  try {
    const query = new URLSearchParams({cursor: current.cursor, revision: current.revision});
    const response = await fetch(`./snapshot?${query}`, {cache: "no-store", signal: request.signal});
    if (response.status === 204) {
      setLiveStatus();
      return;
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    render(data);
  } catch (error) {
    const reason = request.signal.aborted ? "Panel request timed out" : error.message;
    setStatus(`Disconnected · ${reason}`, true);
  } finally {
    clearTimeout(deadline);
    setTimeout(refresh, 1500);
  }
}

if (live) setTimeout(refresh, 1500);
