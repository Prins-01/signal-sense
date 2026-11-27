// SIGNAL-SENSE digital twin front end: draws what the server streams. No simulation logic lives here.
"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("map");
const ctx = canvas.getContext("2d");
const SIZE = { two_wheeler: [1.9, 0.8], auto: [2.8, 1.4], car: [4.0, 1.7], lcv: [5.5, 2.0],
  bus: [11, 2.5], truck: [9, 2.5], bicycle: [1.7, 0.65] };
const COLOR = { two_wheeler: "#f2a600", auto: "#00b894", car: "#e8e8ed", lcv: "#b0b0ff",
  bus: "#f47230", truck: "#6a8ef0", bicycle: "#5ad7d7" };
const SIGNAL = { G: "#30d158", y: "#ffb340", r: "#ff453a", f: "#ffb340" };
let geometry = null;
let state = null;
let view = { scale: 1, cx: 0, cy: 0, range: 125, ox: 0, oy: 0 };

async function api(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) { const e = await res.json().catch(() => ({})); alert(e.detail || res.statusText); }
  return res.json();
}

async function init() {
  const opts = await (await fetch("/api/options")).json();
  for (const c of opts.controllers) $("controller").add(new Option(c.label, c.id, false, c.id === "ua_mp_pcu"));
  for (const s of opts.scenarios) $("scenario").add(new Option(s, s, false, s === "drift"));
  $("start").onclick = async () => {
    const r = await api("/api/start", { controller: $("controller").value, scenario: $("scenario").value,
      seed: Number($("seed").value) });
    geometry = r.geometry;
    setOrigin();
  };
  $("pause").onclick = () => api("/api/pause");
  $("speed").oninput = (e) => { $("speedv").textContent = e.target.value + "×"; api("/api/speed/" + e.target.value); };
  document.querySelectorAll("[data-fault]").forEach((b) => {
    b.onclick = () => api("/api/fault", { approach: $("target").value, kind: b.dataset.fault, duration_s: 180,
      severity: 0.3 });
  });
  $("crash").onclick = () => api("/api/crash/60");
  $("surge").onclick = () => api("/api/surge", { approach: $("target").value === "ALL" ? "E" : $("target").value,
    vehicles: 40 });
  $("ped").onclick = () => api("/api/ped/" + ($("target").value === "ALL" ? "N" : $("target").value));
  $("clear").onclick = () => api("/api/clear_faults");
  const geo = await (await fetch("/api/geometry")).json();
  if (geo.lanes) { geometry = geo; setOrigin(); }
  connect();
  window.addEventListener("resize", resize);
  resize();
  requestAnimationFrame(draw);
}

function connect() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onmessage = (m) => { state = JSON.parse(m.data); renderPanel(); };
  ws.onclose = () => setTimeout(connect, 1000);
}

function resize() {
  const r = canvas.getBoundingClientRect();
  canvas.width = r.width * devicePixelRatio;
  canvas.height = r.height * devicePixelRatio;
  view.scale = Math.min(canvas.width, canvas.height) / (2 * view.range);
  view.cx = canvas.width / 2;
  view.cy = canvas.height / 2;
}

// SUMO shifts network coordinates; centre the view on the junction polygon's centroid.
function setOrigin() {
  if (!geometry || !geometry.junction) return;
  const j = geometry.junction;
  view.ox = j.reduce((s, p) => s + p[0], 0) / j.length;
  view.oy = j.reduce((s, p) => s + p[1], 0) / j.length;
}
const X = (x) => view.cx + (x - view.ox) * view.scale;
const Y = (y) => view.cy - (y - view.oy) * view.scale;

function drawRoads() {
  ctx.lineCap = "butt";
  for (const lane of geometry.lanes) {
    ctx.strokeStyle = "#2b2b30";
    ctx.lineWidth = lane.width * view.scale;
    ctx.beginPath();
    lane.shape.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.stroke();
  }
  ctx.fillStyle = "#26262b";
  ctx.beginPath();
  geometry.junction.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
  ctx.fill();
}

function inLanes(a) { return geometry.lanes.filter((l) => l.id.startsWith(a + "_in_")); }

function drawCameras() {
  if (!state || state.type !== "state") return;
  const fov = state.stats.fov_m;
  for (const ap of state.approaches) {
    const lanes = inLanes(ap.name);
    if (!lanes.length) continue;
    const pts = lanes.map((l) => l.shape);
    const end = pts.map((s) => s[s.length - 1]);
    const start = pts.map((s) => s[0]);
    const dx = end[0][0] - start[0][0], dy = end[0][1] - start[0][1];
    const len = Math.hypot(dx, dy), ux = dx / len, uy = dy / len;
    const half = lanes.reduce((w, l) => w + l.width, 0) / 2;
    const mid = [(end[0][0] + end[end.length - 1][0]) / 2, (end[0][1] + end[end.length - 1][1]) / 2];
    const nx = -uy, ny = ux;
    const corners = [
      [mid[0] + nx * half, mid[1] + ny * half], [mid[0] - nx * half, mid[1] - ny * half],
      [mid[0] - nx * half - ux * fov, mid[1] - ny * half - uy * fov],
      [mid[0] + nx * half - ux * fov, mid[1] + ny * half - uy * fov]];
    const bad = ap.health !== "ok";
    ctx.fillStyle = bad ? "rgba(255,69,58,.16)" : "rgba(41,151,255,.13)";
    ctx.strokeStyle = bad ? "rgba(255,69,58,.7)" : "rgba(41,151,255,.45)";
    ctx.lineWidth = 1.2 * devicePixelRatio;
    ctx.setLineDash(bad ? [6, 5] : []);
    ctx.beginPath();
    corners.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
    ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
    // signal head at the stop line
    const sx = X(mid[0] + nx * (half + 3)), sy = Y(mid[1] + ny * (half + 3));
    ctx.fillStyle = "#111"; ctx.beginPath(); ctx.arc(sx, sy, 9 * devicePixelRatio, 0, 7); ctx.fill();
    const blink = ap.signal === "f" && Math.floor(Date.now() / 500) % 2;
    ctx.fillStyle = blink ? "#333" : SIGNAL[ap.signal] || "#555";
    ctx.beginPath(); ctx.arc(sx, sy, 6.5 * devicePixelRatio, 0, 7); ctx.fill();
    // label + camera estimate
    const lx = X(mid[0] - ux * (fov + 14)), ly = Y(mid[1] - uy * (fov + 14));
    ctx.fillStyle = bad ? "#ff6961" : "#c7c7cc";
    ctx.font = `${12 * devicePixelRatio}px -apple-system, Inter, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText(`${ap.name} · cam ${bad ? ap.health.toUpperCase() : ap.est_pcu + " PCU"}`, lx, ly);
  }
}

function drawVehicles() {
  if (!state || state.type !== "state") return;
  for (const [x, y, ang, cls] of state.vehicles) {
    const [L, W] = SIZE[cls] || [4, 1.7];
    ctx.save();
    ctx.translate(X(x), Y(y));
    ctx.rotate((ang * Math.PI) / 180);
    ctx.fillStyle = COLOR[cls] || "#ddd";
    const w = Math.max(W * view.scale, 1.5), l = Math.max(L * view.scale, 2);
    ctx.beginPath();
    ctx.roundRect(-w / 2, 0, w, l, Math.min(w, l) * 0.25);
    ctx.fill();
    ctx.restore();
  }
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (geometry && geometry.lanes) { drawRoads(); drawCameras(); drawVehicles(); }
  else {
    ctx.fillStyle = "#9a9aa1"; ctx.font = `${16 * devicePixelRatio}px -apple-system, Inter, sans-serif`;
    ctx.textAlign = "center"; ctx.fillText("Choose a controller and press Start", canvas.width / 2, canvas.height / 2);
  }
  requestAnimationFrame(draw);
}

function renderPanel() {
  if (!state || state.type !== "state") { renderLog(state ? state.log : []); return; }
  const mm = Math.floor(state.t / 60), ss = String(state.t % 60).padStart(2, "0");
  $("t").textContent = `${mm}:${ss}`;
  const mode = $("mode"); mode.textContent = state.mode.replace("_", " "); mode.className = "pill " + state.mode;
  $("green").textContent = state.phase ? `${state.phase} · ${state.green_s}s` : state.interval.replace("_", "-");
  $("innet").textContent = state.stats.in_network;
  $("conflicts").textContent = state.stats.conflicts;
  const max = Math.max(20, ...state.approaches.map((a) => Math.max(a.est_pcu, a.true_pcu)));
  $("approaches").innerHTML = state.approaches.map((a) => {
    const healthCls = a.health === "ok" ? "" : a.health === "suspect" ? "warn" : "bad";
    return `<div class="appr">
      <div class="name"><span class="dot" style="background:${SIGNAL[a.signal]}"></span>${a.name}</div>
      <div class="bars">
        <div class="bar est" title="camera estimate"><span style="width:${(100 * a.est_pcu) / max}%"></span></div>
        <div class="bar true" title="ground truth (not seen by the controller)"><span style="width:${(100 * a.true_pcu) / max}%"></span></div>
      </div>
      <div class="meta">${a.est_pcu} / ${a.true_pcu}<br><span class="${healthCls}">${a.health}</span>
        ${a.censored ? "· beyond view" : ""} · red ${a.red_s}s</div></div>`;
  }).join("");
  renderLog(state.log);
}

function renderLog(log) {
  $("log").innerHTML = (log || []).map((e) => {
    const m = Math.floor(e.t / 60), s = String(e.t % 60).padStart(2, "0");
    return `<li class="${e.kind}"><b>${m}:${s}</b>${e.text}</li>`;
  }).join("");
}

init();
