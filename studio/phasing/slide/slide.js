// The notebook simulates, phases and compares. This file draws its maps, atoms and measurements.
const $ = (id) => document.getElementById(id);
const NAMES = ["slide", "frames", "volumes", "model", "observed", "predicted"];
const data = {};
const ARMS = ["measured", "shuffled"];
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const state = { cut: 2, arm: 0, t: 0, tilt: 4, yaw: 0.5, pitch: -0.25, spin: !reduced };
let S = null, playing = null, dirty = true;

function fit() {
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  $("stage").style.transform = `translate(${(innerWidth - 1920 * k) / 2}px, ${(innerHeight - 1080 * k) / 2}px) scale(${k})`;
}
addEventListener("resize", fit); fit();

const context = (c, w, h) => { c.width = w * 2; c.height = h * 2; const x = c.getContext("2d"); x.scale(2, 2); return x; };
const signed = (v) => (v > 0 ? `+${v}` : String(v).replace("-", "−"));

const VERT = `#version 300 es
in vec2 p; out vec2 uv; void main(){ uv = p; gl_Position = vec4(p, 0., 1.); }`;
// March through two neighbouring snapshots and shade the contour like a printed map.
const FRAG = `#version 300 es
precision highp float; precision highp sampler3D;
in vec2 uv; out vec4 o; uniform sampler3D A, B; uniform float mixAB, iso, aspect, zoom, n; uniform mat3 R;
float f(vec3 p){ vec3 q = p + .5; if (any(lessThan(q, vec3(0.))) || any(greaterThan(q, vec3(1.)))) return 0.;
  return mix(texture(A, q).r, texture(B, q).r, mixAB); }
vec3 grad(vec3 p){ float e = .9 / n; return vec3(f(p+vec3(e,0,0))-f(p-vec3(e,0,0)), f(p+vec3(0,e,0))-f(p-vec3(0,e,0)), f(p+vec3(0,0,e))-f(p-vec3(0,0,e))); }
void main(){
  vec3 dir = R * vec3(0, 0, -1), at = R * vec3(uv.x * aspect * zoom, uv.y * zoom, .87);
  float step = 1.74 / 130., prev = 0.; vec3 col = vec3(0.); float a = 0.;
  for (int i = 0; i < 130; i++) {
    vec3 p = at + dir * step * float(i); float v = f(p);
    if ((v - iso) * (prev - iso) < 0.) {
      vec3 q = p - dir * step * (v - iso) / (v - prev); vec3 g = normalize(grad(q) + 1e-6);
      float face = abs(dot(g, dir)); float rim = smoothstep(.42, .12, face);
      float light = .5 + .5 * dot(-g, R * normalize(vec3(-.5, .8, .7)));
      vec3 c = mix(mix(vec3(.55,.66,.80), vec3(.93,.96,1.), light), vec3(.10,.16,.24), rim);
      float w = mix(.24, .92, rim) * (1. - a); col += c * w; a += w;
      if (a > .97) break;
    }
    prev = v;
  }
  o = vec4(col, a);
}`;

function gl3d() {
  const c = $("map"); c.width = 1260; c.height = 1110;
  const gl = c.getContext("webgl2", { alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
  if (!gl) throw new Error("This slide needs WebGL 2 to draw the map.");
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog); gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const cache = new Map(), N = S.info.grid, size = N ** 3;
  const texture = (k) => {
    if (cache.has(k)) return cache.get(k);
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, t);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, N, N, N, 0, gl.RED, gl.UNSIGNED_BYTE, S.volumes.subarray(k * size, (k + 1) * size));
    for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D, p, v);
    cache.set(k, t); return t;
  };
  const u = (n) => gl.getUniformLocation(prog, n);
  gl.uniform1i(u("A"), 0); gl.uniform1i(u("B"), 1); gl.uniform1f(u("n"), N); gl.uniform1f(u("aspect"), 840 / 740); gl.uniform1f(u("zoom"), ZOOM);
  return (a, b, m, R) => {
    const ta = texture(a), tb = texture(b);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, ta); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, tb);
    gl.uniform1f(u("mixAB"), m); gl.uniform1f(u("iso"), (1.3 + 1) / 6);
    // Arrays are stored x, y, z with z fastest, so texture axes read z, y, x.
    gl.uniformMatrix3fv(u("R"), false, [R[2][0], R[1][0], R[0][0], R[2][1], R[1][1], R[0][1], R[2][2], R[1][2], R[0][2]]);
    gl.viewport(0, 0, 1260, 1110); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
}
const ZOOM = 0.5;

// Columns are the screen axes (right, up, toward the viewer) in model coordinates.
function rotation() {
  const [a, b] = [state.yaw, state.pitch], [ca, sa, cb, sb] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];
  return [[ca, sa * sb, sa * cb], [0, cb, -sb], [-sa, ca * sb, ca * cb]];
}

const COLORS = { C: "#7b858e", N: "#2b6fd6", O: "#e0393e", S: "#e2b400" };
function drawAtoms(R) {
  const c = S.atoms, k = 740 / 2 / ZOOM / S.info.side;
  c.clearRect(0, 0, 840, 740);
  const P = S.model.map((m) => [0, 1, 2].map((j) => m.p[0] * R[0][j] + m.p[1] * R[1][j] + m.p[2] * R[2][j]));
  const items = [...S.bonds.map(([i, j]) => ({ z: (P[i][2] + P[j][2]) / 2, i, j })), ...P.map((p, i) => ({ z: p[2] + 0.2, i }))].sort((x, y) => x.z - y.z);
  const X = (p) => 420 + p[0] * k, Y = (p) => 370 - p[1] * k;
  c.lineCap = "round";
  for (const { i, j } of items) {
    if (j !== undefined) {
      c.strokeStyle = "#5a646d"; c.lineWidth = 6; c.beginPath(); c.moveTo(X(P[i]), Y(P[i])); c.lineTo(X(P[j]), Y(P[j])); c.stroke();
    } else {
      c.fillStyle = COLORS[S.model[i].e] ?? "#999"; c.strokeStyle = "#26313a"; c.lineWidth = 1.5;
      c.beginPath(); c.arc(X(P[i]), Y(P[i]), S.model[i].e === "S" ? 9 : 7, 0, 7); c.fill(); c.stroke();
    }
  }
}

const lerp = (a, b, m) => a + (b - a) * m;
function position() {
  const x = (state.t / 1000) * (S.info.frames - 1), i = Math.min(Math.floor(x), S.info.frames - 2);
  return [i, x - i];
}
const block = () => (state.cut * 2 + state.arm) * S.info.frames;

function drawPaths() {
  const c = S.paths, i = state.tilt, change = S.obs[(state.cut * 2 + state.arm) * 5 + i], mrad = S.tilts[i];
  const ang = (mrad / 20) * 0.3, W = 330, cx = 165;
  c.clearRect(0, 0, W, 350);
  c.font = `500 18px ${S.font}`; c.textBaseline = "middle"; c.textAlign = "left";
  c.fillStyle = "#e3eaf4"; c.fillRect(20, 88, W - 40, 56); c.fillStyle = "#526170"; c.fillText("crystal", W - 84, 73);
  c.strokeStyle = "#c9d2da"; c.lineWidth = 2; c.setLineDash([5, 6]); c.beginPath(); c.moveTo(cx, 4); c.lineTo(cx, 296); c.stroke(); c.setLineDash([]);
  const line = (pts, color, w) => {
    c.strokeStyle = c.fillStyle = color; c.lineWidth = w; c.lineJoin = "round"; c.beginPath(); pts.forEach((p, q) => (q ? c.lineTo(...p) : c.moveTo(...p))); c.stroke();
    const [a, b] = pts.slice(-2), t = Math.atan2(b[1] - a[1], b[0] - a[0]);
    c.beginPath(); c.moveTo(b[0] + 3 * Math.cos(t), b[1] + 3 * Math.sin(t)); c.lineTo(b[0] - 14 * Math.cos(t - 0.4), b[1] - 14 * Math.sin(t - 0.4)); c.lineTo(b[0] - 14 * Math.cos(t + 0.4), b[1] - 14 * Math.sin(t + 0.4)); c.fill();
  };
  c.fillStyle = "#f4f6f8"; c.strokeStyle = "#aab5bf"; c.lineWidth = 1.5; c.beginPath(); c.ellipse(cx, 212, 135, 11, 0, 0, 7); c.fill(); c.stroke();
  c.fillStyle = "#526170"; c.fillText("lens", 34, 188);
  const r = 11 * Math.sqrt(Math.max(0.12, 1 + change / 100)), gx = 235, y = 296;
  line([[cx - Math.sin(ang) * 84, 88 - Math.cos(ang) * 84], [cx, 86]], "#14202b", 4);
  line([[cx, 88], [gx + 10, 212], [gx + 2, y - r - 5]], "#14202b", 4);
  line([[cx, 88], [cx - 34, 116], [gx - 32, 212], [gx - 3, y - r - 5]], "#11835f", 4);
  c.strokeStyle = "#526170"; c.lineWidth = 2; c.beginPath(); c.moveTo(20, y); c.lineTo(W - 20, y); c.stroke();
  for (const [x, rad, name] of [[85, 6, "h"], [cx, 9, "0"], [gx, r, "g"]]) {
    c.fillStyle = name === "g" ? "#14202b" : "#8e9aa5"; c.beginPath(); c.arc(x, y, rad, 0, 7); c.fill();
    c.fillStyle = "#14202b"; c.textAlign = "center"; c.fillText(name, x, y + 34);
  }
  c.textAlign = "left"; c.fillStyle = "#14202b"; c.fillText("direct", gx + 14, 172); c.fillStyle = "#11835f"; c.textAlign = "right"; c.fillText("detour", 154, 172);
}

function drawPlot() {
  const c = S.plot, at = (state.cut * 2 + state.arm), [f, m] = position();
  const x = (i) => 104 + i * 88, y = (v) => 150 - (Math.max(-105, Math.min(105, v)) / 100) * 120;
  c.clearRect(0, 0, 490, 350); c.font = `500 18px ${S.font}`; c.textBaseline = "middle";
  c.fillStyle = "#eef3f6"; c.fillRect(x(state.tilt) - 30, 18, 60, 264);
  for (const v of [-100, 0, 100]) {
    c.strokeStyle = v ? "#e2e8ec" : "#8e9aa5"; c.lineWidth = 1.5; c.beginPath(); c.moveTo(68, y(v)); c.lineTo(484, y(v)); c.stroke();
    c.fillStyle = "#526170"; c.textAlign = "right"; c.fillText(v ? `${signed(v)}%` : "0", 60, y(v));
  }
  c.textAlign = "center";
  for (let i = 0; i < 5; i++) c.fillText(signed(S.tilts[i]), x(i), 298);
  c.textAlign = "center"; c.fillText("beam tilt (mrad)", 280, 326);
  const pred = [0, 1, 2, 3, 4].map((i) => { const k = (at * S.info.frames + f) * 5 + i; return lerp(S.pred[k], S.pred[k + 5], m); });
  c.strokeStyle = "#d97a06"; c.lineWidth = 3.5; c.lineJoin = "round"; c.beginPath(); pred.forEach((v, i) => (i ? c.lineTo(x(i), y(v)) : c.moveTo(x(i), y(v)))); c.stroke();
  for (let i = 0; i < 5; i++) {
    const v = S.obs[at * 5 + i], e = S.err[at * 5 + i];
    c.strokeStyle = "#0e5c7a"; c.lineWidth = 2.5; c.beginPath(); c.moveTo(x(i), y(v - e)); c.lineTo(x(i), y(v + e)); c.stroke();
    c.save(); c.translate(x(i), y(v)); c.rotate(Math.PI / 4); c.fillStyle = "#1786b0"; c.fillRect(-8, -8, 16, 16); c.restore();
  }
  c.textAlign = "left"; c.fillStyle = "#1786b0"; c.fillText("◆ data (simulated)", 68, 10); c.fillStyle = "#b86200"; c.fillText("— predicted by the phases", 250, 10);
}

function draw() {
  const [f, m] = position(), b = block(), R = rotation();
  S.surface(b + f, b + f + 1, m, R);
  drawAtoms(R);
}
function refresh() {
  if (!S) return;
  const [f, m] = position(), b = block(), cc = lerp(S.cc[b + f], S.cc[b + f + 1], m), res = S.info.cutoffs[state.cut];
  $("cc").textContent = cc.toFixed(3).replace("-", "−");
  $("step").value = state.t; $("step-v").textContent = `${Math.round(state.t / 10)}%`;
  $("tilt").value = state.tilt; $("tilt-v").textContent = `${signed(S.tilts[state.tilt])} mrad`;
  $("shuffle").setAttribute("aria-pressed", String(!!state.arm));
  $("spot").textContent = `Brightness of spot (${S.info.spots[res].replaceAll("-", "−")})`;
  const count = `${S.info.reflections[res]} reflections`;
  $("status").textContent = state.t < 10 ? `${count}, every phase random` : state.t < 1000 ? `${count}, annealing`
    : state.arm ? `${count}. Changes swapped between tilts and crystals: no molecule.` : `${count}. No starting model used.`;
  drawPaths(); drawPlot(); dirty = true;
}
function play() {
  if (reduced) { state.t = 1000; return refresh(); }
  playing = { start: performance.now() + 500 }; state.t = 0; refresh();
}
function loop(now) {
  if (playing) {
    state.t = Math.round(Math.min(Math.max((now - playing.start) / 7000, 0), 1) * 1000);
    if (state.t >= 1000) playing = null;
    refresh();
  }
  if (state.spin) { state.yaw = 0.5 + 0.45 * Math.sin(now / 4200); dirty = true; }
  if (dirty) { dirty = false; draw(); }
  requestAnimationFrame(loop);
}

function setup() {
  const col = (t, n) => t.getChild(n).toArray(), info = data.slide;
  const el = col(data.model, "element"), xyz = ["x", "y", "z"].map((n) => col(data.model, n));
  const model = Array.from(el, (e, i) => ({ e, p: xyz.map((v) => v[i]) })), bonds = [];
  for (let i = 0; i < model.length; i++) for (let j = 0; j < i; j++) {
    const d = Math.hypot(...[0, 1, 2].map((q) => model[i].p[q] - model[j].p[q]));
    if (d < (model[i].e === "S" || model[j].e === "S" ? 1.95 : 1.7)) bonds.push([i, j]);
  }
  S = { info, model, bonds, font: getComputedStyle(document.body).fontFamily, volumes: col(data.volumes, "value"), cc: col(data.frames, "cc"),
    obs: col(data.observed, "change"), err: col(data.observed, "error"), pred: col(data.predicted, "change"), tilts: Array.from(col(data.observed, "tilt")).slice(0, 5),
    atoms: context($("atoms"), 840, 740), paths: context($("paths"), 330, 350), plot: context($("plot"), 490, 350) };
  S.surface = gl3d();
  info.cutoffs.forEach((v, i) => {
    const input = Object.assign(document.createElement("input"), { type: "radio", name: "res", id: `res-${v}`, checked: i === state.cut });
    const label = Object.assign(document.createElement("label"), { htmlFor: input.id, textContent: `${v} Å` });
    input.addEventListener("change", () => { state.cut = i; refresh(); });
    $("res").append(input, label);
  });
}
$("step").addEventListener("input", (e) => { playing = null; state.t = +e.target.value; refresh(); });
$("tilt").addEventListener("input", (e) => { state.tilt = +e.target.value; refresh(); });
$("play").addEventListener("click", () => S && play());
$("shuffle").addEventListener("click", () => { state.arm = 1 - state.arm; if (S) play(); });
$("plot").addEventListener("click", (e) => { const b = $("plot").getBoundingClientRect(); state.tilt = Math.max(0, Math.min(4, Math.round((((e.clientX - b.left) / b.width) * 490 - 104) / 88))); refresh(); });
let grab = null;
$("view").addEventListener("pointerdown", (e) => { state.spin = false; grab = [e.clientX, e.clientY, state.yaw, state.pitch]; $("view").setPointerCapture(e.pointerId); });
$("view").addEventListener("pointermove", (e) => { if (!grab) return; state.yaw = grab[2] - (e.clientX - grab[0]) / 160; state.pitch = Math.max(-1.5, Math.min(1.5, grab[3] - (e.clientY - grab[1]) / 160)); dirty = true; });
for (const n of ["pointerup", "pointercancel"]) $("view").addEventListener(n, () => { grab = null; });

function receive(name, value) {
  data[name] = value;
  if (S || !NAMES.every((n) => data[n] !== undefined)) return;
  $("stage").classList.add("ready"); $("stage").setAttribute("aria-busy", "false");
  try { setup(); } catch (error) { S = null; $("status").textContent = error.message; return; }
  window.slideReadyMs = Math.round(performance.now()); window.slideState = state; window.slideRefresh = refresh;
  play(); requestAnimationFrame(loop);
}
for (const name of NAMES) {
  const host = $(`d-${name}`);
  host.addEventListener("marimo-value-updated", (e) => receive(name, e.detail.value));
  host.addEventListener("marimo-value-error", (e) => { $("stage").classList.add("ready"); $("status").textContent = `Could not load ${name}: ${e.detail.message}`; });
  if (host.marimoValue !== undefined) receive(name, host.marimoValue);
}
