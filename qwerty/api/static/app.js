// Demo page for the jobs API. All server text goes in through textContent: it is never parsed as HTML.
"use strict";

const form = document.getElementById("search");
const button = form.querySelector("button");
const statusLine = document.getElementById("status");
const errorBox = document.getElementById("error");
const ruler = document.getElementById("ruler");
const track = document.getElementById("track");
const ticks = document.getElementById("ticks");
const table = document.getElementById("incidents");
const rows = table.querySelector("tbody");
const tokenInput = document.getElementById("token");
const warningList = document.getElementById("warnings");

const FIELDS = ["prompt", "camera", "preset", "ref_hint", "zones"];
const POLL_MS = 1000;

let search = 0; // a newer search makes the older one stop updating the page
let blobUrls = [];

tokenInput.value = sessionStorage.getItem("qwerty-token") || "";
tokenInput.addEventListener("input", () => sessionStorage.setItem("qwerty-token", tokenInput.value));

function headers() {
  const token = tokenInput.value.trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function request(path, options = {}) {
  const response = await fetch(path, { ...options, headers: headers() });
  if (!response.ok) {
    throw new Error(`The server refused the request (${response.status})\n${await response.text()}`);
  }
  return response;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function timecode(seconds) {
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  return `${minutes}:${String(whole % 60).padStart(2, "0")}.${Math.floor((seconds - whole) * 10)}`;
}

function formData() {
  const data = new FormData();
  for (const name of ["video", "ref_image"]) {
    const file = form.elements[name].files[0];
    if (file) data.append(name, file);
  }
  for (const name of FIELDS) {
    const value = form.elements[name].value.trim();
    if (value) data.append(name, value);
  }
  if (form.elements.keep_rejected.checked) data.append("keep_rejected", "on");
  return data;
}

function clearResults() {
  blobUrls.forEach((url) => URL.revokeObjectURL(url));
  blobUrls = [];
  errorBox.hidden = true;
  errorBox.textContent = "";
  warningList.hidden = true;
  warningList.replaceChildren();
  table.hidden = true;
  ruler.hidden = true;
  rows.replaceChildren();
  track.replaceChildren();
  ticks.replaceChildren();
}

function drawRuler(duration, incidents) {
  const end = Math.max(duration, ...incidents.map((i) => i.end_sec), 1);
  for (const incident of incidents) {
    const checked = incident.verdict.verification_status === "vlm_verified";
    const span = element("div", undefined, checked ? "span checked" : "span");
    span.style.left = `${(incident.start_sec / end) * 100}%`;
    span.style.width = `${((incident.end_sec - incident.start_sec) / end) * 100}%`;
    track.append(span);
  }
  for (let i = 0; i <= 4; i += 1) ticks.append(element("span", timecode((end * i) / 4)));
  ruler.hidden = false;
}

function incidentRow(jobId, incident, id) {
  const verdict = incident.verdict;
  const row = document.createElement("tr");

  const shot = document.createElement("td");
  const paths = incident.snapshot_paths;
  if (paths.length) showSnapshot(shot, jobId, paths.find((p) => p.includes("during")) || paths[0], id);

  const times = element("td", undefined, "times");
  times.append(incident.peak_timestamp,
    element("span", `from ${incident.start_timestamp}`),
    element("span", `to ${incident.end_timestamp}`));

  const facts = element("td", undefined, "facts");
  facts.append(verdict.anomaly_type,
    element("span", `${verdict.severity} severity`),
    element("span", `${Math.round(verdict.confidence * 100)}% confidence`),
    element("span", verdict.mode.replace("_", " ")));

  const check = document.createElement("td");
  const checked = verdict.verification_status === "vlm_verified";
  // An alarm the VLM looked at and rejected is only listed when the user asked to keep those.
  const rejected = checked && verdict.is_anomaly === false;
  const [label, style] = rejected ? ["VLM disagrees", "badge rejected"]
    : checked ? ["Verified", "badge checked"] : ["Unverified", "badge unchecked"];
  check.append(element("span", label, style));
  check.firstChild.setAttribute("title", verdict.verification_status);

  row.append(shot, times, facts, check, element("td", verdict.reasoning, "why"));
  return row;
}

async function showSnapshot(cell, jobId, path, id) {
  const response = await request(`/jobs/${jobId}/files/${path.split("/").map(encodeURIComponent).join("/")}`);
  const blob = await response.blob();
  if (id !== search) return;
  const image = document.createElement("img");
  const url = URL.createObjectURL(blob);
  blobUrls.push(url);
  image.setAttribute("src", url);
  image.setAttribute("alt", "Frame at the moment of the incident");
  cell.append(image);
}

async function showResults(jobId, id) {
  const incidents = await (await request(`/jobs/${jobId}/incidents`)).json();
  let duration = 0;
  try {
    duration = (await (await request(`/jobs/${jobId}/files/summary.json`)).json()).duration_sec || 0;
  } catch {
    // without a summary the ruler ends at the last incident
  }
  if (id !== search) return;
  const count = incidents.length === 1 ? "1 incident" : `${incidents.length} incidents`;
  statusLine.textContent = incidents.length
    ? `Search finished: ${count}`
    : "Search finished: nothing found. Try other words, or check the camera type.";
  drawRuler(duration, incidents);
  table.hidden = incidents.length === 0;
  rows.append(...incidents.map((incident) => incidentRow(jobId, incident, id)));
}

// Anything that made the search weaker than asked (no VLM answer, a fallback plan), so it is never silent.
function showWarnings(warnings) {
  warningList.replaceChildren(...warnings.map((text) => element("li", text)));
  warningList.hidden = warnings.length === 0;
}

async function follow(jobId, id) {
  while (id === search) {
    const job = await (await request(`/jobs/${jobId}`)).json();
    if (id !== search) return;
    if (job.status === "done") {
      showWarnings(job.warnings || []);
      return showResults(jobId, id);
    }
    if (job.status === "failed") {
      statusLine.textContent = "Search failed";
      throw new Error(job.error || "The search stopped without a reason.");
    }
    statusLine.textContent = job.status === "queued"
      ? "Waiting for the search before this one"
      : `Searching: ${job.progress.frames} frames read`;
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  search += 1;
  const id = search;
  clearResults();
  button.disabled = true;
  statusLine.textContent = "Uploading the video";
  try {
    const job = await (await request("/jobs", { method: "POST", body: formData() })).json();
    button.disabled = false;
    await follow(job.job_id, id);
  } catch (error) {
    if (id !== search) return;
    if (statusLine.textContent !== "Search failed") statusLine.textContent = "Search not started";
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  } finally {
    if (id === search) button.disabled = false;
  }
});
