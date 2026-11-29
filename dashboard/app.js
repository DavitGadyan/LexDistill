/* LexDistill results dashboard — dependency-free SVG charts.
 * Data: dashboard_data.json (written by `lexdistill report`, or the SYNTHETIC
 * demo fixture via `lexdistill dashboard --demo`).
 * Colour encodes family (student = series-1, Claude = series-2, base/reported =
 * neutral); identity within a family is carried by marker shape + direct labels. */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const css = (v) => (v && !v.startsWith("--") ? v : getComputedStyle(document.documentElement).getPropertyValue(v).trim());  // tokens or literal colours
const COL = { student: "--series-1", claude: "--series-2", third: "--series-3", neutral: "--neutral-mark" };
const SHAPES = ["circle", "square", "diamond", "triangle"];
const EXP_ORDER = (v) => ({ E0: 0, E1: 1, E2: 2, E3: 3, E4: 4, low: 0, medium: 1, high: 2, xhigh: 3, max: 4 }[v] ?? 9);
const TASK_NAMES = {
  statute_qa: "Statute Q&A", eligibility_assessment: "Eligibility", document_checklist: "Doc checklist",
  status_transition: "Status change", deadline_calendar: "Deadlines", tax_computation: "Tax maths",
  issue_spotting_abstention: "Issue spotting / abstain",
};

let D = null;
const S = { split: "test", y: "score", x: "train_examples", scale: "linear", rows: "best", sort: { key: "score", asc: false },
  hidden: new Set(), mode: "no_think", cmp: [], train: 0 };

/* ------------------------------------------------------------ formatting */
const pct = (v, d = 1) => (v == null || isNaN(v) ? "—" : (100 * v).toFixed(d) + "%");
const num = (v, d = 2) => (v == null || isNaN(v) ? "—" : Number(v).toFixed(d));
const usd = (v) => (v == null || isNaN(v) ? "—" : v >= 100 ? "$" + v.toFixed(0) : v >= 1 ? "$" + v.toFixed(2) : v >= 0.01 ? "$" + v.toFixed(3) : "$" + v.toPrecision(2));
const int = (v) => (v == null || isNaN(v) ? "—" : Math.round(v).toLocaleString("en-US"));
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ------------------------------------------------------------ svg kit */
function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function linScale(d0, d1, r0, r1) { const f = (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0); f.inv = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0); f.d = [d0, d1]; return f; }
function logScale(d0, d1, r0, r1) { const a = Math.log10(d0), b = Math.log10(d1); const f = (v) => r0 + ((Math.log10(Math.max(v, 1e-12)) - a) / (b - a || 1)) * (r1 - r0); f.d = [d0, d1]; f.log = true; return f; }
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
}
function logTicks(lo, hi) { const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) { const v = 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); } return out; }

function frame(container, { h = 360, ml = 52, mr = 18, mt = 16, mb = 42 } = {}) {
  container.innerHTML = "";
  const w = Math.max(320, container.clientWidth || 600);
  const svg = svgEl("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, container);
  return { svg, w, h, x0: ml, x1: w - mr, y0: h - mb, y1: mt };
}
function axes(f, xs, ys, { xfmt = String, yfmt = String, xlabel = "", ylabel = "", xticks, yticks } = {}) {
  const g = svgEl("g", { class: "grid" }, f.svg);
  for (const t of yticks) { const y = ys(t); svgEl("line", { x1: f.x0, x2: f.x1, y1: y, y2: y }, g); const tx = svgEl("text", { x: f.x0 - 8, y: y + 4, "text-anchor": "end" }, f.svg); tx.textContent = yfmt(t); }
  for (const t of xticks) { const x = xs(t); const tx = svgEl("text", { x, y: f.y0 + 16, "text-anchor": "middle" }, f.svg); tx.textContent = xfmt(t); }
  svgEl("line", { x1: f.x0, x2: f.x1, y1: f.y0, y2: f.y0, class: "domain" }, f.svg);
  if (xlabel) svgEl("text", { x: (f.x0 + f.x1) / 2, y: f.h - 6, "text-anchor": "middle", class: "axis-label" }, f.svg).textContent = xlabel;
  if (ylabel) svgEl("text", { x: 12, y: (f.y0 + f.y1) / 2, transform: `rotate(-90 12 ${(f.y0 + f.y1) / 2})`, "text-anchor": "middle", class: "axis-label" }, f.svg).textContent = ylabel;
}
function marker(g, shape, x, y, r, fill, stroke, hollow = false) {
  const a = { fill: hollow ? css("--surface-1") : fill, stroke: hollow ? stroke : css("--surface-1"), "stroke-width": 2 };
  if (shape === "square") return svgEl("rect", { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, rx: 1.5, ...a }, g);
  if (shape === "diamond") return svgEl("path", { d: `M${x},${y - r * 1.25}L${x + r * 1.25},${y}L${x},${y + r * 1.25}L${x - r * 1.25},${y}Z`, ...a }, g);
  if (shape === "triangle") return svgEl("path", { d: `M${x},${y - r * 1.2}L${x + r * 1.15},${y + r * 0.9}L${x - r * 1.15},${y + r * 0.9}Z`, ...a }, g);
  return svgEl("circle", { cx: x, cy: y, r, ...a }, g);
}
function pathD(pts) { return pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(""); }
function line(g, pts, color, { dash, width = 2, opacity = 1 } = {}) { return svgEl("path", { d: pathD(pts), fill: "none", stroke: color, "stroke-width": width, "stroke-dasharray": dash, "stroke-linejoin": "round", "stroke-linecap": "round", opacity }, g); }
function legendKey(el, items) {
  el.innerHTML = items.map((it) => {
    const c = css(it.color);
    const sw = it.kind === "line" ? `<svg viewBox="0 0 22 12"><line x1="1" y1="6" x2="21" y2="6" stroke="${c}" stroke-width="2" ${it.dash ? `stroke-dasharray="${it.dash}"` : ""}/></svg>`
      : `<svg viewBox="0 0 22 12">${shapeSvg(it.shape || "circle", 11, 6, 4.5, c, it.hollow)}</svg>`;
    return `<span class="key"${it.series ? ` data-s="${esc(it.series)}"` : ""}>${sw}${esc(it.label)}</span>`;
  }).join("");
  el.querySelectorAll("[data-s]").forEach((k) => focusOn(k, k.dataset.s));
}
function shapeSvg(shape, x, y, r, c, hollow) {
  const a = hollow ? `fill="none" stroke="${c}" stroke-width="1.6"` : `fill="${c}"`;
  if (shape === "square") return `<rect x="${x - r * .9}" y="${y - r * .9}" width="${r * 1.8}" height="${r * 1.8}" rx="1" ${a}/>`;
  if (shape === "diamond") return `<path d="M${x},${y - r * 1.2}L${x + r * 1.2},${y}L${x},${y + r * 1.2}L${x - r * 1.2},${y}Z" ${a}/>`;
  if (shape === "triangle") return `<path d="M${x},${y - r * 1.1}L${x + r * 1.1},${y + r * .85}L${x - r * 1.1},${y + r * .85}Z" ${a}/>`;
  return `<circle cx="${x}" cy="${y}" r="${r}" ${a}/>`;
}
function empty(el, msg) { el.innerHTML = `<div class="empty">${esc(msg)}</div>`; }

/* ------------------------------------------------------------ tooltip */
const tip = () => $("#tip");
function showTip(ev, title, rows) {
  const t = tip();
  t.innerHTML = `<b>${esc(title)}</b>` + rows.map(([k, v]) => `<div class="row"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("");
  t.hidden = false;
  const pad = 14, bw = t.offsetWidth, bh = t.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + bw > innerWidth - 8) x = ev.clientX - bw - pad;
  if (y + bh > innerHeight - 8) y = ev.clientY - bh - pad;
  t.style.left = x + "px"; t.style.top = y + "px";
}
const hideTip = () => (tip().hidden = true);
function hit(g, x, y, r, title, rows) {
  const c = svgEl("circle", { cx: x, cy: y, r, fill: "transparent", style: "cursor:pointer" }, g);
  c.addEventListener("pointermove", (e) => showTip(e, title, rows));
  c.addEventListener("pointerleave", hideTip);
  return c;
}

/* hover focus: everything tagged data-s="<series>" (lines, markers, labels, legend keys, table rows) lights up
   together and every other series fades into the background */
function setFocus(s) {
  document.body.classList.toggle("has-focus", s != null);
  document.querySelectorAll("[data-s]").forEach((e) => e.classList.toggle("on", s != null && e.dataset.s === s));
}
function focusOn(el, s) { el.addEventListener("pointerenter", () => setFocus(s)); el.addEventListener("pointerleave", () => setFocus(null)); return el; }
function tag(el, s, cls) { el.dataset.s = s; if (cls) el.classList.add(cls); return el; }
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
function drawIn(p, delay = 0, dur = 900) {  // line draws itself left to right
  if (REDUCED || !p.getTotalLength) return p;
  const n = p.getTotalLength();
  p.style.strokeDasharray = n; p.style.strokeDashoffset = n; p.getBoundingClientRect();
  p.style.transition = `stroke-dashoffset ${dur}ms cubic-bezier(.4,0,.2,1) ${delay}ms`;
  p.style.strokeDashoffset = 0;
  setTimeout(() => { p.style.strokeDasharray = ""; p.style.strokeDashoffset = ""; p.style.transition = ""; }, dur + delay + 80);
  return p;
}
function pop(el, delay = 0) { el.classList.add("pop"); el.style.animationDelay = delay + "ms"; return el; }
function pill(g, x, y, text, color, end) {  // coloured name tag at the end of a line
  const gg = svgEl("g", { class: "pill", style: "cursor:pointer" }, g);
  const r = svgEl("rect", { rx: 3, fill: color }, gg);
  const t = svgEl("text", { x, y, "text-anchor": end ? "end" : "start" }, gg); t.textContent = text;
  const w = t.getComputedTextLength() + 10;
  r.setAttribute("x", end ? x - w + 5 : x - 5); r.setAttribute("y", y - 11); r.setAttribute("width", w); r.setAttribute("height", 15);
  return gg;
}

/* ------------------------------------------------------------ data helpers */
const runsIn = (split) => D.runs.filter((r) => r.split === split);
const seriesList = () => [...new Set(D.runs.map((r) => r.series))];
function seriesShape(series) {
  const fam = D.runs.find((r) => r.series === series)?.family;
  const same = seriesList().filter((s) => D.runs.find((r) => r.series === s)?.family === fam);
  return SHAPES[same.indexOf(series) % SHAPES.length];
}
const famColor = (fam) => css(fam === "claude" ? COL.claude : fam === "student" ? COL.student : COL.neutral);
function studentKwhPrice() { const v = parseFloat($("#k-kwh")?.value); return isNaN(v) ? null : v; }
function studentPowerW() { const v = parseFloat($("#k-w")?.value); return isNaN(v) ? D.economics?.student_power_w ?? null : v; }
function costPer1k(r) {
  if (r.family === "claude") return r.cost_per_1k_requests_usd;
  const p = studentKwhPrice(), w = studentPowerW();
  if (p == null || w == null || r.latency_p50_s == null) return null;
  return (w / 1000) * (r.latency_p50_s / 3600) * p * 1000;
}
function xVal(r) { return S.x === "cost" ? costPer1k(r) : S.x === "train_examples" ? (r.family !== "student" ? null : r.exp === "E0" ? 0 : trainRows(r)) : r[S.x]; }
const X_LABEL = { train_examples: "Training examples (0 = base model)", cost: "Cost per 1k requests (USD)", latency_p50_s: "Latency p50 (s)", output_tokens_mean: "Output tokens per request", peak_vram_gb: "Peak VRAM (GB)" };
const Y_LABEL = { score: "ES-ImmTax score", success_rate: "Success rate", schema_validity: "Schema validity", evidence_validity: "Evidence validity", "pass@4": "pass@4", "pass^4": "pass^4" };
function bestOf(rows, key = "score") { return rows.reduce((b, r) => (b == null || (r[key] ?? -1) > (b[key] ?? -1) ? r : b), null); }

/* ------------------------------------------------------------ 00 hero */
function renderHero() {
  const m = D.meta;
  $("#synthetic-banner").hidden = !m.synthetic;
  const rs = runsIn(S.split);
  const cur = rs.filter((r) => r.family === "student" && r.comparable !== false);
  const bn = (r) => r.base || "Qwen3-4B", bases = [...new Set(cur.map(bn))].sort();
  const cl = bestOf(rs.filter((r) => r.family === "claude"));
  const tiles = bases.flatMap((b) => {
    const b0 = b.replace(/ KD$/, "");  // KD student starts from the plain base checkpoint
    const e0 = bestOf(cur.filter((r) => r.exp === "E0" && bn(r) === b0)), d = bestOf(cur.filter((r) => r.exp !== "E0" && bn(r) === b));
    const baseTile = b0 === b ? [[pct(e0?.score), `${b} base`, e0 ? `n=${e0.n} · ${S.split}` : "not run"]] : [];
    return [...baseTile,
      [pct(d?.score), b0 === b ? `${b} distilled` : `${b0} + logit KD from distilled 8B`, d ? `${d.exp} · ${d.n} items` + (e0 ? ` · ${d.score >= e0.score ? "+" : ""}${Math.round((d.score - e0.score) * 100)} pp` : "") : "not run"]];
  });
  if (cl) tiles.push([pct(cl.score), "Best Claude", cl.display]);
  $("#hero-stats").innerHTML = tiles.map(([v, l, s]) => `<div class="stat"><div class="v">${v}</div><div class="l">${esc(l)}</div><div class="s">${esc(s)}</div></div>`).join("");
  const c = m.dataset_counts || {};
  $("#hero-meta").textContent = `${m.benchmark} · as of ${m.as_of_date} · dataset ${m.dataset_hash ?? "—"} · splits ${Object.entries(c).map(([k, v]) => `${k} ${v}`).join(", ") || "—"} · generated ${m.generated_at}${m.git_commit ? " · " + m.git_commit.slice(0, 7) : ""}`;
}

/* ------------------------------------------------------------ 01 scatter */
// students coloured by base checkpoint (same colours as 09 Scaling); Claude keeps its family colour
function seriesColor(r, token = false) { const v = r.family === "student" && BASE_COLORS[r.base || "Qwen3-4B"] || (r.family === "claude" ? COL.claude : COL.student); return token ? v : css(v); }
function renderScatter() {
  const el = $("#scatter");
  const TX = S.x === "train_examples";
  // old-split runs (different n) are not comparable on a performance curve; they stay hatched in the table
  const rs = runsIn(S.split).filter((r) => !S.hidden.has(r.series) && r[S.y] != null && r.comparable !== false);
  if (!rs.length) return empty(el, "No runs for this split yet. Run `lexdistill evaluate …` then `lexdistill report`.");
  const pts = rs.map((r) => ({ r, x: xVal(r), y: r[S.y] }));
  const known = pts.filter((p) => p.x != null && p.x > 0);
  const useLog = S.scale === "log" && S.x !== "train_examples"; // 0 rows (base) cannot sit on a log axis
  let lo = known.length ? Math.min(...known.map((p) => p.x)) : 0.01, hi = known.length ? Math.max(...known.map((p) => p.x)) : 1;
  let floorX = null;
  const unknown = pts.filter((p) => p.x == null || p.x <= 0);
  if (useLog) { lo = 10 ** Math.floor(Math.log10(lo)); hi = 10 ** Math.ceil(Math.log10(hi * 1.01)); if (lo === hi) hi = lo * 10; }
  else { lo = 0; hi = hi * 1.08 || 1; }
  if (TX) floorX = 0;
  if (unknown.length && S.x === "cost") { floorX = useLog ? lo / 10 : 0; if (useLog) lo = floorX; }
  const f = frame(el, { h: 420 });
  const xs = useLog ? logScale(lo, hi, f.x0 + 10, f.x1 - 125) : linScale(lo, hi, f.x0 + 10, f.x1 - 125);
  const ymax = Math.min(1, Math.max(...pts.map((p) => p.y)) + 0.08), ymin = Math.max(0, Math.min(...pts.map((p) => p.y)) - 0.08);
  const ys = linScale(ymin, ymax, f.y0, f.y1);
  const xfmt = S.x === "cost" ? (v) => (floorX != null && Math.abs(v - floorX) < 1e-12 ? "local" : usd(v)) : (v) => (v >= 1000 ? (v / 1000) + "k" : String(+v.toFixed(2)));
  axes(f, xs, ys, { xticks: useLog ? logTicks(lo, hi) : niceTicks(lo, hi), yticks: niceTicks(ymin, ymax), xfmt, yfmt: (v) => Math.round(v * 100) + "%", xlabel: X_LABEL[S.x] + (useLog ? " · log" : ""), ylabel: Y_LABEL[S.y] });
  if (floorX != null && !TX) {
    const x = xs(floorX);
    svgEl("line", { x1: x + 14, x2: x + 14, y1: f.y1, y2: f.y0, stroke: css("--grid"), "stroke-dasharray": "3 4" }, f.svg);
  }
  const place = (p) => [xs(p.x == null || p.x <= 0 ? floorX ?? lo : p.x), ys(p.y)];
  const plotted = pts.filter((p) => (p.x != null && p.x > 0) || (floorX != null && !(TX && p.x == null)));
  // Pareto frontier: best y for any x <= current
  const sorted = plotted.slice().sort((a, b) => place(a)[0] - place(b)[0]);
  const front = []; let best = -1;
  for (const p of sorted) if (p.y > best) { front.push(p); best = p.y; }
  if (front.length > 1 && !TX) {
    const fp = []; front.forEach((p, i) => { const [x, y] = place(p); if (i) fp.push([x, fp[fp.length - 1][1]]); fp.push([x, y]); });
    line(f.svg, fp, css("--text-muted"), { dash: "2 5", width: 1.5, opacity: 0.8 });
  }
  const gLines = svgEl("g", {}, f.svg), gPts = svgEl("g", {}, f.svg), gLab = svgEl("g", {}, f.svg), gHit = svgEl("g", {}, f.svg);
  const bySeries = {};
  for (const p of plotted) (bySeries[p.r.series] ??= []).push(p);
  // a logit-KD student starts from the plain base checkpoint, so its line starts at that base's E0 point
  for (const [series, ps] of Object.entries(bySeries)) {
    const e0 = / KD$/.test(series) && plotted.find((p) => p.r.exp === "E0" && p.r.series === series.replace(/ KD$/, ""));
    if (e0 && !ps.some((p) => p.r.exp === "E0")) ps.push(e0);
  }
  const labels = [];
  let si = 0;
  for (const [series, ps] of Object.entries(bySeries)) {
    const d0 = 70 * si++;
    ps.sort((a, b) => (TX ? a.x - b.x : 0) || EXP_ORDER(a.r.variant) - EXP_ORDER(b.r.variant));
    const color = seriesColor((ps.find((p) => p.r.series === series) || ps[0]).r), shape = seriesShape(series);
    if (ps.length > 1) {
      drawIn(tag(line(gLines, ps.map(place), color, { opacity: 0.55 }), series, "sline"), d0);
      focusOn(line(gHit, ps.map(place), "transparent", { width: 14 }), series);
    }
    ps.forEach((p, i) => {
      if (p.r.series !== series) return;  // borrowed base point: drawn by its own series
      const [x, y] = place(p);
      const unknownX = TX ? p.x == null : p.x == null || p.x <= 0;
      pop(tag(marker(gPts, shape, x, y, i === ps.length - 1 ? 6 : 4.5, color, color, unknownX), series), d0 + 250 + i * 220);
      const xs_ = TX ? int(p.x) : S.x === "cost" ? (unknownX ? "API $0 · electricity not set" : usd(p.x)) : num(p.x, 2);
      focusOn(hit(gHit, x, y, 12, p.r.display, [[Y_LABEL[S.y], pct(p.y)], [X_LABEL[S.x], xs_], ["Success", pct(p.r.success_rate)], ["Critical errors", pct(p.r.critical_error_rate)], ["n", p.r.n]]), series);
    });
    const [lx, ly] = place(ps[ps.length - 1]);
    labels.push({ x: lx + 14, y: ly + 4, text: series, color, delay: d0 + 700 });
  }
  labels.sort((a, b) => a.y - b.y);
  const placed = [];
  for (const l of labels) {
    let moved = true;
    while (moved) {
      moved = false;
      for (const p of placed) if (Math.abs(l.x - p.x) < 150 && Math.abs(l.y - p.y) < 18) { l.y = p.y + 18; moved = true; }
    }
    placed.push(l);
  }
  for (const l of labels) focusOn(pop(tag(pill(gLab, l.x, l.y, l.text, l.color, false), l.text), l.delay), l.text);
  const items = Object.keys(bySeries).map((s) => ({ label: s, series: s, color: seriesColor(D.runs.find((r) => r.series === s), true), shape: seriesShape(s) }));
  if (!TX) items.push({ label: "Pareto frontier", color: "--text-muted", kind: "line", dash: "2 5" });
  legendKey($("#scatter-legend"), items);
  const nUnknown = unknown.length;
  $("#scatter-note").textContent = S.x === "cost" && nUnknown
    ? `Local student runs have no API charge; their electricity cost is shown only when you enter $/kWh in 06 Economics (hollow markers sit on the "local" line until then).`
    : S.x === "peak_vram_gb" ? "Peak VRAM applies to local runs only."
    : TX ? "Each line is one base model and prompt: its untuned checkpoint at 0, then each distillation run (E1c → E2 → E3) at its training-set size."
    : S.x === "latency_p50_s" ? "Median wall-clock seconds per request on the RTX 4090 (4-bit NF4), same items for every run." : "";
}

/* ------------------------------------------------------------ 01 table */
const noncomp = (r) => r.comparable === false;
const COLS = [
  ["display", "Model", (r) => `<span class="sw" style="background:${css(seriesColor(r, true))}"></span>${esc(r.series)}<span class="var">${esc(r.variant ?? "")}</span>${noncomp(r) ? '<span class="badge" title="Scored on an older, smaller split; not comparable">old split</span>' : ""}`, "l"],
  ["n", "n", (r) => int(r.n)],
  ["score", "Score", (r) => `<span class="bar"><i style="width:${Math.round((r.score ?? 0) * 100)}%;background:${css(seriesColor(r, true))}"></i></span>${pct(r.score)}`], ["success_rate", "Success", (r) => pct(r.success_rate)],
  ["schema_validity", "Schema", (r) => pct(r.schema_validity)], ["evidence_validity", "Evidence", (r) => pct(r.evidence_validity)],
  ["hallucination_rate", "Halluc.", (r) => pct(r.hallucination_rate)], ["unsupported_citation_rate", "Unsupp. cite", (r) => pct(r.unsupported_citation_rate)],
  ["pass@4", "pass@4", (r) => pct(r["pass@4"])], ["pass^4", "pass^4", (r) => pct(r["pass^4"])], ["brier", "Brier", (r) => num(r.brier, 3)], ["critical_error_rate", "Crit. err", (r) => pct(r.critical_error_rate)],
  ["abstention_recall", "Abstain rec.", (r) => pct(r.abstention_recall)], ["ece", "ECE", (r) => num(r.ece, 3)],
  ["latency_p50_s", "p50 s", (r) => num(r.latency_p50_s, 1)], ["output_tokens_mean", "Out tok", (r) => int(r.output_tokens_mean)],
  ["cost1k", "$/1k", (r) => (r.family === "claude" ? usd(r.cost_per_1k_requests_usd) : costPer1k(r) == null ? "local" : usd(costPer1k(r)))],
  ["cost_per_success_usd", "$/success", (r) => (r.family === "claude" ? usd(r.cost_per_success_usd) : "—")],
];
function renderTable() {
  let rs = runsIn(S.split).filter((r) => !S.hidden.has(r.series));
  if (S.rows === "best") { const by = {}; for (const r of rs) if (!by[r.series] || r.score > by[r.series].score) by[r.series] = r; rs = Object.values(by); }
  const k = S.sort.key, val = (r) => (k === "cost1k" ? (r.family === "claude" ? r.cost_per_1k_requests_usd : costPer1k(r) ?? -1) : k === "display" ? r.display : r[k] ?? -Infinity);
  rs.sort((a, b) => { const va = val(a), vb = val(b); const c = typeof va === "string" ? va.localeCompare(vb) : va - vb; return S.sort.asc ? c : -c; });
  const head = "<thead><tr><th>#</th>" + COLS.map(([key, lab, , cls]) => `<th data-k="${key}" class="${cls || ""} ${S.sort.key === key ? "sorted" + (S.sort.asc ? " asc" : "") : ""}">${lab}</th>`).join("") + "</tr></thead>";
  const body = "<tbody>" + rs.map((r, i) => `<tr data-s="${esc(r.series)}" class="${noncomp(r) ? "noncomp" : ""}"><td>${i + 1}</td>` + COLS.map(([, , f, cls]) => `<td class="${cls || ""}">${f(r)}</td>`).join("") + "</tr>").join("") + "</tbody>";
  $("#lb").innerHTML = head + body;
  $("#lb").querySelectorAll("tr[data-s]").forEach((tr) => focusOn(tr, tr.dataset.s));
  $("#lb").querySelectorAll("th[data-k]").forEach((th) => th.addEventListener("click", () => {
    const key = th.dataset.k; S.sort = { key, asc: S.sort.key === key ? !S.sort.asc : key === "display" || /latency|ece|crit|halluc|cost|tok|unsupp|brier/.test(key) }; renderTable();
  }));
}
function renderPicker() {
  const all = seriesList();
  $("#picker-count").textContent = `Models ${all.length - S.hidden.size}/${all.length}`;
  $("#picker-list").innerHTML = all.map((s) => `<label><input type="checkbox" data-s="${esc(s)}" ${S.hidden.has(s) ? "" : "checked"}> ${esc(s)}</label>`).join("");
  $("#picker-list").querySelectorAll("input").forEach((cb) => cb.addEventListener("change", () => { cb.checked ? S.hidden.delete(cb.dataset.s) : S.hidden.add(cb.dataset.s); renderPicker(); renderScatter(); renderTable(); }));
}

/* ------------------------------------------------------------ 02 distillation */
function renderDelta() {
  const el = $("#delta");
  const rs = runsIn(S.split);
  // best distilled adapter vs the untuned checkpoint of the SAME base model
  // every student size: its untuned checkpoint and its best distilled adapter
  const st = rs.filter((r) => r.family === "student" && r.comparable !== false), bn = (r) => r.base || "Qwen3-4B";
  const cl = bestOf(rs.filter((r) => r.family === "claude"));
  const pairs = [...new Set(st.map(bn))].sort().map((b) => [st.find((r) => r.exp === "E0" && bn(r) === b), bestOf(st.filter((r) => r.exp !== "E0" && bn(r) === b))]);
  const [base, dist] = pairs.find(([a, z]) => a && z) || [];
  const groups = pairs.flatMap(([a, z]) => [a && [`${a.series} base`, a, "--neutral-mark"], z && [`${z.series} distilled (${z.exp})`, z, BASE_COLORS[bn(z)] || COL.student]]).concat(cl ? [[cl.display, cl, COL.claude]] : []).filter(Boolean);
  if (!groups.length) return empty(el, "No student/Claude runs for this split.");
  const tasks = Object.keys(TASK_NAMES).filter((t) => groups.some(([, r]) => r.per_task?.[t]));
  const rowH = 14 * groups.length + 16, f = frame(el, { h: 30 + rowH * tasks.length + 30, ml: 150, mr: 56, mb: 28, mt: 10 });
  const xs = linScale(0, 1, f.x0, f.x1);
  axes(f, xs, () => 0, { xticks: [0, 0.25, 0.5, 0.75, 1], yticks: [], xfmt: (v) => v * 100 + "%" });
  const g = svgEl("g", {}, f.svg);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) svgEl("line", { x1: xs(t), x2: xs(t), y1: f.y1, y2: f.y0, stroke: css("--grid") }, g);
  tasks.forEach((t, i) => {
    const y0 = f.y1 + 8 + i * rowH;
    svgEl("text", { x: f.x0 - 10, y: y0 + (rowH - 16) / 2 + 4, "text-anchor": "end" }, f.svg).textContent = TASK_NAMES[t];
    groups.forEach(([lab, r, col], j) => {
      const v = r.per_task?.[t]?.primary; if (v == null) return;
      const y = y0 + j * 14;
      svgEl("rect", { x: f.x0, y, width: Math.max(2, xs(v) - f.x0), height: 11, rx: 3, fill: css(col) }, g);
      hit(g, xs(v), y + 5, 9, `${TASK_NAMES[t]} · ${lab}`, [["Primary", pct(v)], ["Success", pct(r.per_task[t].success_rate)], ["n", r.per_task[t].n]]);
    });
    pairs.forEach(([a, z], pi) => {
      if (!a || !z || !a.per_task?.[t] || !z.per_task?.[t]) return;
      const d = z.per_task[t].primary - a.per_task[t].primary;
      svgEl("text", { x: f.x1 + 6, y: y0 + 14 * (2 * pi + 1) + 4, class: "direct", fill: css(BASE_COLORS[bn(z)] || COL.student) }, f.svg).textContent = (d >= 0 ? "+" : "") + Math.round(d * 100) + "pp";
    });
  });
  legendKey($("#delta-legend"), groups.map(([lab, , col]) => ({ label: lab, color: col, shape: "square" })).concat([{ label: "Δ = distilled − base", color: "--text-muted", kind: "line" }]));
}
function renderScaling() {
  const el = $("#scaling");
  const nOf = (r) => (r.exp === "E0" ? 0 : trainRows(r));
  const rs = runsIn(S.split).filter((r) => r.family === "student" && r.comparable !== false && nOf(r) != null);
  if (rs.length < 2) return empty(el, "Needs E0 plus at least one trained adapter with training metadata.");
  const sers = [...new Set(rs.map((r) => r.series))].sort();
  const xmax = Math.max(...rs.map(nOf)) * 1.08;
  const claudes = runsIn(S.split).filter((r) => r.family === "claude");
  const allY = rs.map((r) => r.score).concat(claudes.map((r) => r.score));
  const f = frame(el, { h: 340, mr: 92 });
  const xs = linScale(0, xmax, f.x0 + 6, f.x1), ys = linScale(Math.max(0, Math.min(...allY) - 0.05), Math.min(1, Math.max(...allY) + 0.05), f.y0, f.y1);
  axes(f, xs, ys, { xticks: niceTicks(0, xmax, 5), yticks: niceTicks(ys.d[0], ys.d[1], 5), xfmt: (v) => (v >= 1000 ? v / 1000 + "k" : v), yfmt: (v) => Math.round(v * 100) + "%", xlabel: "Accepted teacher examples used for SFT", ylabel: "ES-ImmTax score" });
  const best = {}; for (const c of claudes) if (!best[c.series] || c.score > best[c.series].score) best[c.series] = c;
  for (const c of Object.values(best)) {
    const y = ys(c.score); line(f.svg, [[f.x0, y], [f.x1, y]], css(COL.claude), { dash: "3 5", width: 1.2, opacity: 0.8 });
    svgEl("text", { x: f.x1 + 4, y: y + 4, class: "direct" }, f.svg).textContent = c.series;
  }
  const g = svgEl("g", {}, f.svg);
  const gH = svgEl("g", {}, f.svg);
  sers.forEach((sr, si) => {
    const ps = rs.filter((r) => r.series === sr).sort((a, b) => nOf(a) - nOf(b)), c = seriesColor(ps[0]);
    const xy = ps.map((r) => [xs(nOf(r)), ys(r.score)]);
    drawIn(tag(line(g, xy, c), sr, "sline"), 70 * si);
    if (ps.length > 1) focusOn(line(gH, xy, "transparent", { width: 14 }), sr);
    ps.forEach((r, i) => {
      pop(tag(marker(g, seriesShape(r.series), xy[i][0], xy[i][1], 4.5, c), sr), 70 * si + 250 + i * 220);
      focusOn(hit(gH, xy[i][0], xy[i][1], 10, r.display, [["Score", pct(r.score)], ["Train examples", int(nOf(r))]]), sr);
    });
  });
  legendKey($("#scaling-legend"), sers.map((sr) => ({ label: sr, series: sr, color: seriesColor(rs.find((r) => r.series === sr), true), kind: "line" })).concat(claudes.length ? [{ label: "Claude best (reference)", color: COL.claude, kind: "line", dash: "3 5" }] : []));
}

/* ------------------------------------------------------------ 03 reliability */
function defaultCmp() {
  const rs = runsIn(S.split);
  const st = rs.filter((r) => r.family === "student" && r.comparable !== false), b4 = (r) => (r.base || "Qwen3-4B") === "Qwen3-4B";
  return [st.find((r) => r.exp === "E0" && b4(r)), bestOf(st.filter((r) => r.exp !== "E0" && b4(r))),
    bestOf(st.filter((r) => r.exp !== "E0" && !b4(r))) || bestOf(rs.filter((r) => r.family === "claude"))].filter(Boolean).map((r) => r.label);
}
function cmpRuns() { const rs = runsIn(S.split); return S.cmp.map((l) => rs.find((r) => r.label === l)).filter(Boolean); }
function cmpColor(r, i) { return r.family === "claude" ? COL.claude : r.exp === "E0" ? COL.neutral : i === 2 ? COL.third : COL.student; }
function renderCmpControls() {
  const rs = runsIn(S.split);
  const opts = rs.map((r) => `<option value="${esc(r.label)}">${esc(r.display)}</option>`).join("");
  $("#cmp-controls").innerHTML = [0, 1, 2].map((i) => `<label>${["A", "B", "C"][i]} <select data-i="${i}"><option value="">—</option>${opts}</select></label>`).join("");
  $("#cmp-controls").querySelectorAll("select").forEach((s) => { s.value = S.cmp[+s.dataset.i] || ""; s.addEventListener("change", () => { S.cmp[+s.dataset.i] = s.value; S.cmp = S.cmp.slice(0, 3); renderReliability(); renderEfficiency(); }); });
}
function renderReliability() {
  const runs = cmpRuns();
  const el = $("#reliab");
  if (!runs.length) { empty(el, "Pick runs to compare."); empty($("#passk"), ""); return; }
  let f = frame(el, { h: 330 });
  let xs = linScale(0, 1, f.x0, f.x1), ys = linScale(0, 1, f.y0, f.y1);
  axes(f, xs, ys, { xticks: [0, .2, .4, .6, .8, 1], yticks: [0, .2, .4, .6, .8, 1], xfmt: (v) => v * 100 + "%", yfmt: (v) => v * 100 + "%", xlabel: "Stated confidence", ylabel: "Observed success" });
  line(f.svg, [[xs(0), ys(0)], [xs(1), ys(1)]], css("--axis"), { dash: "4 4", width: 1.2 });
  const g = svgEl("g", {}, f.svg);
  runs.forEach((r, i) => {
    const bins = (r.reliability || []).filter((b) => b.n > 0 && b.conf != null);
    const col = css(cmpColor(r, i));
    line(g, bins.map((b) => [xs(b.conf), ys(b.acc)]), col, { opacity: 0.85 });
    for (const b of bins) { marker(g, SHAPES[i], xs(b.conf), ys(b.acc), Math.min(7, 3 + Math.sqrt(b.n) / 1.5), col); hit(g, xs(b.conf), ys(b.acc), 10, r.display, [["Bin", `${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%`], ["Confidence", pct(b.conf)], ["Success", pct(b.acc)], ["n", b.n]]); }
  });
  legendKey($("#reliab-legend"), runs.map((r, i) => ({ label: `${r.display} · ECE ${num(r.ece, 3)}`, color: cmpColor(r, i), shape: SHAPES[i] })).concat([{ label: "perfect calibration", color: "--axis", kind: "line", dash: "4 4" }]));

  const pel = $("#passk");
  const ks = [1, 2, 4].filter((k) => runs.some((r) => r[`pass@${k}`] != null));
  if (!ks.length) { empty(pel, "Run evaluate with --passk to sample n answers per item."); $("#passk-legend").innerHTML = ""; }
  else {
    f = frame(pel, { h: 330 });
    xs = linScale(1, Math.max(...ks), f.x0 + 10, f.x1 - 10); ys = linScale(0, 1, f.y0, f.y1);
    axes(f, xs, ys, { xticks: ks, yticks: [0, .25, .5, .75, 1], yfmt: (v) => v * 100 + "%", xlabel: "k (attempts)", ylabel: "Probability" });
    const g2 = svgEl("g", {}, f.svg);
    runs.forEach((r, i) => {
      const col = css(cmpColor(r, i));
      for (const [kind, dash] of [["@", null], ["^", "6 4"]]) {
        const pts = ks.filter((k) => r[`pass${kind}${k}`] != null).map((k) => [xs(k), ys(r[`pass${kind}${k}`])]);
        line(g2, pts, col, { dash });
        ks.forEach((k) => { const v = r[`pass${kind}${k}`]; if (v == null) return; marker(g2, SHAPES[i], xs(k), ys(v), 4, col); hit(g2, xs(k), ys(v), 9, r.display, [[`pass${kind}${k}`, pct(v)], ["problems", r.passk_problems]]); });
      }
    });
    legendKey($("#passk-legend"), runs.map((r, i) => ({ label: r.display, color: cmpColor(r, i), shape: SHAPES[i] })).concat([{ label: "pass@k", color: "--text-muted", kind: "line" }, { label: "pass^k", color: "--text-muted", kind: "line", dash: "6 4" }]));
  }
  $("#rel-tiles").innerHTML = runs.map((r) => `<div class="stat"><div class="v">${num(r.brier, 3)}</div><div class="l">Brier · ${esc(r.display)}</div><div class="s">ECE ${num(r.ece, 3)} · abstain recall ${pct(r.abstention_recall)} · false abstain ${pct(r.false_abstention_rate)}</div></div>`).join("");
}

/* ------------------------------------------------------------ 04 efficiency */
function renderEfficiency() {
  const runs = cmpRuns().filter((r) => r.latency_cdf?.length);
  const el = $("#cdf");
  if (!runs.length) { empty(el, "No latency samples."); $("#eff-tiles").innerHTML = ""; return; }
  const all = runs.flatMap((r) => r.latency_cdf);
  const lo = Math.max(0.05, Math.min(...all)), hi = Math.max(...all);
  const f = frame(el, { h: 320 });
  const xs = logScale(10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi)), f.x0, f.x1), ys = linScale(0, 1, f.y0, f.y1);
  axes(f, xs, ys, { xticks: logTicks(xs.d[0], xs.d[1]), yticks: [0, .25, .5, .75, 1], xfmt: (v) => v + " s", yfmt: (v) => v * 100 + "%", xlabel: "Latency per request (s) · log", ylabel: "Share of requests" });
  const g = svgEl("g", {}, f.svg);
  runs.forEach((r, i) => {
    const v = r.latency_cdf.slice().sort((a, b) => a - b), n = v.length, pts = [];
    v.forEach((x, j) => { pts.push([xs(x), ys(j / n)]); pts.push([xs(x), ys((j + 1) / n)]); });
    line(g, pts, css(cmpColor(r, i)));
    hit(g, xs(r.latency_p50_s), ys(0.5), 10, r.display, [["p50", num(r.latency_p50_s, 2) + " s"], ["p95", num(r.latency_p95_s, 2) + " s"]]);
  });
  legendKey($("#cdf-legend"), runs.map((r, i) => ({ label: r.display, color: cmpColor(r, i), kind: "line" })));
  $("#eff-tiles").innerHTML = runs.map((r) => `<div class="stat"><div class="v">${num(r.latency_p50_s, 1)} s</div><div class="l">${esc(r.display)}</div><div class="s">p95 ${num(r.latency_p95_s, 1)} s · TTFT ${r.ttft_p50_s == null ? "n/a" : num(r.ttft_p50_s, 2) + " s"} · TPOT ${r.tpot_p50_ms == null ? "n/a" : num(r.tpot_p50_ms, 0) + " ms"} · ${num(r.tokens_per_s_p50, 0)} tok/s · VRAM ${r.peak_vram_gb == null ? "n/a" : num(r.peak_vram_gb, 1) + " GB"}</div></div>`).join("");
}

/* ------------------------------------------------------------ 05 training */
const RUN_COLORS = ["--series-1", "--series-2", "--series-3", "#8e6bd1", "#c8a21a", "#d6477f", "#2aa5b8"];
const runColor = (i) => { const v = RUN_COLORS[i % RUN_COLORS.length]; return v.startsWith("--") ? css(v) : v; };
const GA = 8; // gradient-accumulation factor that transformers 5 sums into the logged loss
function renderTraining() {
  const sel = $("#c-train"), T = D.training;
  const hide = (S.trHidden ||= new Set());
  if (!T.length) { for (const id of ["loss", "gradn", "lr", "vram"]) empty($("#" + id), "No training runs yet (lexdistill train)."); sel.innerHTML = ""; $("#train-tiles").innerHTML = ""; $("#loss-legend").innerHTML = ""; return; }
  if (!sel.options.length) { sel.innerHTML = T.map((t, i) => `<option value="${i}">${esc(t.experiment)} · ${esc(t.run_id)}</option>`).join(""); sel.value = S.train; }
  const vis = T.map((t, i) => [t, i]).filter(([t]) => !hide.has(t.run_id));
  const lg = $("#loss-legend");
  lg.innerHTML = T.map((t, i) => `<button type="button" class="key ${hide.has(t.run_id) ? "off" : ""}" data-r="${esc(t.run_id)}"><svg viewBox="0 0 22 12"><line x1="1" y1="6" x2="21" y2="6" stroke="${runColor(i)}" stroke-width="2.5"/></svg>${esc(t.experiment)}${t.base_name ? " · " + esc(t.base_name) : ""}</button>`).join("");
  lg.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { const r = b.dataset.r; hide.has(r) ? hide.delete(r) : hide.add(r); renderTraining(); }));
  const smax = Math.max(1, ...vis.flatMap(([t]) => t.curve.map((p) => p.step)));
  // generic multi-run line chart; get(p) returns y or null
  const multi = (id, get, { h = 240, ylabel = "", yfmt = (v) => v.toFixed(2), dashFn, zero = false, ref } = {}) => {
    const el = $("#" + id);
    const series = vis.map(([t, i]) => ({ t, i, pts: t.curve.map((p) => [p.step, get(p, t)]).filter((q) => q[1] != null && !isNaN(q[1])) }));
    const dashed = dashFn ? vis.map(([t, i]) => ({ t, i, pts: t.curve.map((p) => [p.step, dashFn(p)]).filter((q) => q[1] != null && !isNaN(q[1])) })) : [];
    const all = [...series, ...dashed].flatMap((s) => s.pts.map((q) => q[1]));
    if (!all.length) return empty(el, "No data logged for the selected runs.");
    let lo = zero ? 0 : Math.min(...all), hi = Math.max(...all, ref ?? -Infinity); const pad = (hi - lo) * 0.05 || 1; if (!zero) lo -= pad; hi += pad;
    const f = frame(el, { h, mb: 34 }), xs = linScale(0, smax, f.x0, f.x1), ys = linScale(lo, hi, f.y0, f.y1);
    axes(f, xs, ys, { xticks: niceTicks(0, smax), yticks: niceTicks(lo, hi), yfmt, xlabel: "Optimizer step", ylabel });
    if (ref != null) { line(f.svg, [[f.x0, ys(ref)], [f.x1, ys(ref)]], css("--critical"), { dash: "3 4", width: 1 }); svgEl("text", { x: f.x1 - 4, y: ys(ref) + 12, "text-anchor": "end" }, f.svg).textContent = ref + " GB card"; }
    for (const s of series) { const c = runColor(s.i); if (s.pts.length > 1) line(f.svg, s.pts.map((q) => [xs(q[0]), ys(q[1])]), c, { width: 1.8 }); for (const q of s.pts.length < 60 ? s.pts : []) { marker(f.svg, "circle", xs(q[0]), ys(q[1]), 2.5, c); hit(f.svg, xs(q[0]), ys(q[1]), 8, `${s.t.experiment} · step ${q[0]}`, [[ylabel || id, yfmt(q[1])]]); } }
    for (const s of dashed) { const c = runColor(s.i); line(f.svg, s.pts.map((q) => [xs(q[0]), ys(q[1])]), c, { dash: "6 4", width: 1.8 }); for (const q of s.pts) { marker(f.svg, "circle", xs(q[0]), ys(q[1]), 3.5, c); hit(f.svg, xs(q[0]), ys(q[1]), 9, `${s.t.experiment} · step ${q[0]}`, [["eval loss", q[1].toFixed(3)]]); } }
  };
  multi("loss", (p, t) => (p.loss != null ? p.loss / (t.loss_per_token ? 1 : GA) : null), { h: 300, ylabel: "Loss per token", dashFn: (p) => p.eval_loss });
  multi("gradn", (p) => p.grad_norm, { ylabel: "Grad norm" });
  multi("lr", (p) => p.learning_rate, { ylabel: "Learning rate", yfmt: (v) => v.toExponential(1) });
  multi("vram", (p) => p.max_reserved_gb, { ylabel: "GB", zero: true, yfmt: (v) => v.toFixed(0), ref: 16 });
  const t = T[S.train] || T[0];
  $("#train-tiles").innerHTML = [[int(t.train_examples), "train examples"], [t.runtime_s ? (t.runtime_s / 3600).toFixed(2) + " h" : "—", "runtime"],
    [t.vram?.max_reserved_gb != null ? num(t.vram.max_reserved_gb, 1) + " GB" : "—", "peak reserved VRAM"], [t.power?.avg_power_w != null ? Math.round(t.power.avg_power_w) + " W" : "—", "avg GPU power"],
    [(() => { const e = t.curve.filter((p) => p.eval_loss != null).pop(); return e ? num(e.eval_loss, 3) : "—"; })(), "final eval loss"]]
    .map(([v, l]) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");
}

/* ------------------------------------------------------------ 09 scaling */
const SPLITS3 = ["test", "gold", "ood"];
const BASE_COLORS = { "Qwen3-4B": "--series-1", "Qwen3-8B": "--series-3", "Qwen3-1.7B": "#7fa7e8", "Qwen3-14B": "#0f6b4f", "Qwen3-4B KD": "#8e6bd1", "Phi-4 14B": "#d6477f", "Mistral-Nemo 12B": "#e07b39", "Granite-3.3 8B": "#2aa5b8", "Granite-4.2 8B": "#167a8a", "Qwen3.5-9B": "#3d4fc4", "Gemma-4 12B": "#c9a227", "Ministral-3 8B": "#b85c1e", "DeepSeek-R1 8B": "#6b7fd6", "GLM-4 9B": "#7d8a2e" };
function trainRows(r) { const t = D.training.find((t) => t.experiment === r.exp && (t.base_name || "Qwen3-4B") === (r.base || "Qwen3-4B") && t.train_examples != null); return t?.train_examples ?? null; }
function renderScale() {
  const key = ($("#c-sm") || {}).value || "score", lab = { score: "Score", success_rate: "Success rate", critical_error_rate: "Critical-error rate" }[key];
  const grid = $("#scale-grid"); grid.innerHTML = "";
  const stud = D.runs.filter((r) => r.family === "student");
  const bases = [...new Set(stud.map((r) => r.base || "Qwen3-4B"))].sort();
  const worse = key === "critical_error_rate";
  const best = (rs) => rs.reduce((b, r) => (b == null || (worse ? r[key] < b[key] : r[key] > b[key]) ? r : b), null);
  for (const sp of SPLITS3) {
    const box = document.createElement("div"); box.innerHTML = `<h3>${sp}</h3><div class="chart"></div>`; grid.appendChild(box);
    const el = box.querySelector(".chart"), rs = stud.filter((r) => r.split === sp && r.comparable !== false && r[key] != null);
    const pts = {}; // base -> exp -> best run
    for (const r of rs.filter((r) => r.exp !== "E0")) { const n = trainRows(r); if (n == null) continue; const b = r.base || "Qwen3-4B"; const cur = pts[b]?.[r.exp]; if (!cur || best([cur.r, r]) === r) (pts[b] ||= {})[r.exp] = { r, n }; }
    const refs = {}; for (const b of bases) { const e0 = best(rs.filter((r) => r.exp === "E0" && (r.base || "Qwen3-4B") === b)); if (e0) refs[b] = e0; }
    const xsAll = Object.values(pts).flatMap((o) => Object.values(o).map((w) => w.n)), ysAll = [...Object.values(pts).flatMap((o) => Object.values(o).map((w) => w.r[key])), ...Object.values(refs).map((r) => r[key])];
    if (!xsAll.length && !ysAll.length) { empty(el, `No comparable ${sp} runs.`); continue; }
    const xmax = Math.max(...xsAll, 100) * 1.08, f = frame(el, { h: 260, mb: 38 });
    const xs = linScale(0, xmax, f.x0, f.x1), ys = linScale(0, 1, f.y0, f.y1);
    axes(f, xs, ys, { xticks: niceTicks(0, xmax, 4), yticks: [0, .25, .5, .75, 1], yfmt: (v) => Math.round(v * 100) + "%", xlabel: "Training examples", ylabel: lab });
    Object.entries(refs).forEach(([b, r], bi) => { const c = css(BASE_COLORS[b] || COL.neutral); line(f.svg, [[f.x0, ys(r[key])], [f.x1, ys(r[key])]], c, { dash: "5 4", width: 1.4, opacity: .8 }); svgEl("text", { x: f.x1 - 3 - bi * 90, y: ys(r[key]) - 4, "text-anchor": "end", fill: c }, f.svg).textContent = `${b} base`; });
    for (const [b, o] of Object.entries(pts)) { const c = css(BASE_COLORS[b] || COL.student), rows = Object.values(o).sort((a, z) => a.n - z.n); if (rows.length > 1) line(f.svg, rows.map((w) => [xs(w.n), ys(w.r[key])]), c);
      for (const { r, n } of rows) { marker(f.svg, "circle", xs(n), ys(r[key]), 4.5, c); hit(f.svg, xs(n), ys(r[key]), 10, `${b} ${r.exp}`, [[lab, pct(r[key])], ["train examples", int(n)], ["n eval", r.n]]); } }
  }
  legendKey($("#scale-legend"), [...bases.map((b) => ({ label: b + " distilled", color: BASE_COLORS[b] || COL.student, kind: "line" })), ...bases.map((b) => ({ label: b + " base (E0)", color: BASE_COLORS[b] || COL.student, kind: "line", dash: "5 4" }))]);
  // grouped bars: every model x split, for score / success / critical error
  const models = []; for (const r of stud) { const k = r.label; if (!models.find((m) => m.label === k)) models.push({ label: k, r }); }
  const groups = []; for (const sp of SPLITS3) for (const [m, name] of [["score", "Score"], ["success_rate", "Success"], ["critical_error_rate", "Crit. err"]]) groups.push({ sp, m, name });
  const bel = $("#bars");
  if (!models.length) { empty(bel, "No student runs."); return; }
  const f = frame(bel, { h: 340, mb: 60, ml: 46 }), xs = linScale(0, groups.length, f.x0, f.x1), ys = linScale(0, 1, f.y0, f.y1);
  axes(f, xs, ys, { xticks: [], yticks: [0, .25, .5, .75, 1], yfmt: (v) => Math.round(v * 100) + "%" });
  const gw = (f.x1 - f.x0) / groups.length, bw = Math.max(3, Math.min(18, (gw - 6) / models.length));
  const defs = svgEl("defs", {}, f.svg); const pat = svgEl("pattern", { id: "hatch", width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs); svgEl("rect", { width: 5, height: 5, fill: css("--bg") }, pat); svgEl("rect", { width: 2, height: 5, fill: css("--neutral-mark") }, pat);
  groups.forEach((g, gi) => {
    const gx = f.x0 + gi * gw + (gw - bw * models.length) / 2;
    models.forEach((md, mi) => {
      const r = D.runs.find((x) => x.label === md.label && x.split === g.sp); if (!r || r[g.m] == null) return;
      const c = runColor(mi), y = ys(r[g.m]), bad = noncomp(r);
      svgEl("rect", { x: gx + mi * bw, y, width: bw - 1, height: Math.max(0.5, f.y0 - y), fill: bad ? "url(#hatch)" : c, stroke: bad ? c : "none", "stroke-width": 1, opacity: g.m === "critical_error_rate" ? .7 : 1 }, f.svg);
      const hz = svgEl("rect", { x: gx + mi * bw, y: f.y1, width: bw - 1, height: f.y0 - f.y1, fill: "transparent" }, f.svg);
      hz.addEventListener("pointermove", (e) => showTip(e, r.display, [[`${g.sp} · ${g.name}`, pct(r[g.m])], ["n", r.n], ["comparable", bad ? "no (old split)" : "yes"]])); hz.addEventListener("pointerleave", hideTip);
    });
    svgEl("text", { x: f.x0 + gi * gw + gw / 2, y: f.y0 + 14, "text-anchor": "middle", style: "font-size:10.5px" }, f.svg).textContent = g.name;
    if (gi % 3 === 1) svgEl("text", { x: f.x0 + gi * gw + gw / 2, y: f.y0 + 32, "text-anchor": "middle", class: "axis-label" }, f.svg).textContent = g.sp.toUpperCase();
  });
  legendKey($("#bars-legend"), models.map((m, i) => ({ label: m.r.display + (D.runs.some((x) => x.label === m.label && noncomp(x)) ? " (old split, hatched)" : ""), color: runColor(i) , shape: "square" })).map((it, i) => (RUN_COLORS[i % RUN_COLORS.length].startsWith("--") ? it : { ...it, color: "--neutral-mark", _c: runColor(i) })));
  $("#bars-legend").querySelectorAll(".key svg").forEach((s, i) => { const el = s.querySelector("[fill]:not([fill='none'])"); if (el) el.setAttribute("fill", runColor(i)); });
  const old = D.runs.filter(noncomp).length;
  $("#scale-note").textContent = old ? `${old} run records were scored on an older, smaller split (n differs from the current split size) and are excluded from the curves. Qwen3-8B appears once its runs exist.` : "";
}

/* ------------------------------------------------------------ 10 heatmap */
function renderHeat() {
  const rs = runsIn(S.split).filter((r) => r.per_task);
  const tasks = Object.keys(TASK_NAMES).filter((t) => rs.some((r) => r.per_task?.[t]?.primary != null));
  if (!rs.length || !tasks.length) { $("#heat").innerHTML = ""; return; }
  const col = (v) => `color-mix(in srgb, ${css("--series-1")} ${Math.round(8 + 80 * v)}%, ${css("--surface-1")})`;
  const head = `<thead><tr><th class="l">Run (${esc(S.split)})</th>${tasks.map((t) => `<th class="v">${esc(TASK_NAMES[t])}</th>`).join("")}</tr></thead>`;
  const body = "<tbody>" + rs.slice().sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).map((r) => `<tr class="${noncomp(r) ? "noncomp" : ""}"><td class="l">${esc(r.display)}${noncomp(r) ? '<span class="badge">old split</span>' : ""}</td>` + tasks.map((t) => { const p = r.per_task[t]; const v = p?.primary; return v == null ? '<td class="cell">—</td>' : `<td class="cell" style="background:${noncomp(r) ? "transparent" : col(v)}" title="${esc(TASK_NAMES[t])}: n=${p.n}, success ${pct(p.success_rate)}">${Math.round(v * 100)}</td>`; }).join("") + "</tr>").join("") + "</tbody>";
  $("#heat").innerHTML = head + body;
}

/* ------------------------------------------------------------ 06 economics */
function initCalc() {
  const prices = D.meta.pricing_snapshot?.usd_per_million_tokens || {};
  $("#k-model").innerHTML = Object.keys(prices).map((m) => `<option>${m}</option>`).join("");
  if (prices["claude-opus-5-5"]) $("#k-model").value = "claude-opus-5-5";
  const dist = bestOf(runsIn("test").filter((r) => r.family === "student" && r.exp !== "E0" && r.comparable !== false));
  if (D.economics?.student_power_w != null) $("#k-w").value = Math.round(D.economics.student_power_w);
  if (dist?.latency_p50_s) $("#k-s").value = dist.latency_p50_s.toFixed(1);
  if (D.economics?.electricity_usd_per_kwh != null) $("#k-kwh").value = D.economics.electricity_usd_per_kwh;
  $("#k-otc").value = (D.economics?.one_time_teacher_cost_usd ?? 0).toFixed(2);
  $("#calc").addEventListener("input", () => { $("#k-fb-o").textContent = $("#k-fb").value + "%"; renderCalc(); renderScatter(); renderTable(); });
}
function renderCalc() {
  const prices = D.meta.pricing_snapshot?.usd_per_million_tokens || {};
  const p = prices[$("#k-model").value]; if (!p) return;
  const pt = +$("#k-pt").value, ct = +$("#k-ct").value, req = +$("#k-req").value, fb = +$("#k-fb").value / 100;
  const teacher = (pt / 1e6) * p.input + (ct / 1e6) * p.output;
  const w = parseFloat($("#k-w").value), s = parseFloat($("#k-s").value), kwh = parseFloat($("#k-kwh").value), otc = parseFloat($("#k-otc").value) || 0;
  const student = isNaN(w) || isNaN(s) || isNaN(kwh) ? null : (w / 1000) * (s / 3600) * kwh;
  const hybrid = student == null ? null : (1 - fb) * student + fb * (teacher + student);
  const be = hybrid != null && teacher - hybrid > 0 ? otc / (teacher - hybrid) : null;
  $("#calc-tiles").innerHTML = [
    [usd(teacher * 1000), "Teacher only / 1k req", $("#k-model").value],
    [student == null ? "set $/kWh" : usd(student * 1000), "Student only / 1k req", "electricity only"],
    [hybrid == null ? "—" : usd(hybrid * 1000), `Hybrid / 1k req`, `${Math.round(fb * 100)}% escalated`],
    [be == null ? "—" : int(be), "Break-even requests", be == null ? "needs positive saving" : `≈ ${(be / req).toFixed(1)} months at ${int(req)}/mo`],
  ].map(([v, l, s2]) => `<div class="stat"><div class="v">${v}</div><div class="l">${esc(l)}</div><div class="s">${esc(s2)}</div></div>`).join("");
  // monthly cost curves
  const el = $("#costcurve"), f = frame(el, { h: 260, mr: 70 });
  const xs = logScale(100, 1e6, f.x0, f.x1);
  const series = [["Teacher only", COL.claude, (n) => n * teacher, null], ["Hybrid", COL.third, hybrid == null ? null : (n) => n * hybrid + 0, "6 4"], ["Student only", COL.student, student == null ? null : (n) => n * student, null]].filter((x) => x[2]);
  const ymax = Math.max(...series.map(([, , fn]) => fn(1e6)), 1);
  const ys = linScale(0, ymax * 1.05, f.y0, f.y1);
  axes(f, xs, ys, { xticks: logTicks(100, 1e6), yticks: niceTicks(0, ymax * 1.05, 4), xfmt: (v) => (v >= 1e6 ? "1M" : v >= 1000 ? v / 1000 + "k" : v), yfmt: (v) => usd(v), xlabel: "Requests per month · log", ylabel: "USD / month" });
  for (const [lab, col, fn, dash] of series) {
    const pts = []; for (let e = 2; e <= 6.001; e += 0.1) pts.push([xs(10 ** e), ys(fn(10 ** e))]);
    line(f.svg, pts, css(col), { dash });
    svgEl("text", { x: f.x1 + 4, y: ys(fn(1e6)) + 4, class: "direct" }, f.svg).textContent = lab;
  }
  const xr = xs(req); svgEl("line", { x1: xr, x2: xr, y1: f.y1, y2: f.y0, stroke: css("--axis"), "stroke-dasharray": "2 3" }, f.svg);
  legendKey($("#cost-legend"), series.map(([lab, col, , dash]) => ({ label: lab, color: col, kind: "line", dash })).concat(student == null ? [{ label: "student lines appear once electricity price is set", color: "--text-muted", kind: "line", dash: "1 4" }] : []));
}
function renderSpend() {
  const s = D.api_spend || { rows: [], total_usd: 0 };
  $("#spend").innerHTML = `<thead><tr><th class="l">Stage</th><th class="l">Model</th><th>Status</th><th>Calls</th><th>Input tok</th><th>Output tok</th><th>Cost</th></tr></thead><tbody>` +
    s.rows.map((r) => `<tr><td class="l">${esc(r.stage)}</td><td class="l">${esc(r.model)}</td><td>${esc(r.status)}</td><td>${int(r.n)}</td><td>${int(r.input_tokens)}</td><td>${int(r.output_tokens)}</td><td>${usd(r.cost_usd)}</td></tr>`).join("") +
    `<tr><td class="l"><b>Total (API-reported usage)</b></td><td></td><td></td><td></td><td></td><td></td><td><b>${usd(s.total_usd)}</b></td></tr></tbody>`;
}

/* ------------------------------------------------------------ 07 general */
function renderGeneral() {
  const el = $("#general");
  const g = D.general || [], ref = D.reference || [];
  if (!g.length && !ref.length) { empty(el, "Run `lexdistill bench-general` / `bench-legalbench` for base and adapter."); return; }
  const benches = [...new Set(g.map((x) => x.benchmark).concat(ref.map((x) => x.benchmark)))];
  const labels = [...new Set(g.map((x) => x.label))].sort((a, b) => (a === "base" ? -1 : b === "base" ? 1 : a.localeCompare(b))).slice(0, 2);
  const rowH = 14 * labels.length + 18;
  const f = frame(el, { h: 30 + rowH * benches.length + 30, ml: 170, mr: 56, mb: 28, mt: 10 });
  const xs = linScale(0, 1, f.x0, f.x1);
  axes(f, xs, () => 0, { xticks: [0, .25, .5, .75, 1], yticks: [], xfmt: (v) => v * 100 + "%" });
  const gg = svgEl("g", {}, f.svg);
  for (const t of [0, .25, .5, .75, 1]) svgEl("line", { x1: xs(t), x2: xs(t), y1: f.y1, y2: f.y0, stroke: css("--grid") }, gg);
  benches.forEach((b, i) => {
    const y0 = f.y1 + 8 + i * rowH;
    svgEl("text", { x: f.x0 - 10, y: y0 + rowH / 2 - 2, "text-anchor": "end" }, f.svg).textContent = b;
    labels.forEach((lab, j) => {
      const v = g.find((x) => x.benchmark === b && x.label === lab)?.value; if (v == null) return;
      const col = lab === "base" ? COL.neutral : COL.student, y = y0 + j * 14;
      svgEl("rect", { x: f.x0, y, width: Math.max(2, xs(v) - f.x0), height: 11, rx: 3, fill: css(col) }, gg);
      hit(gg, xs(v), y + 5, 9, `${b} · ${lab}`, [["value", pct(v)], ["source", "measured"]]);
    });
    if (labels.length === 2) {
      const a = g.find((x) => x.benchmark === b && x.label === labels[0])?.value, c = g.find((x) => x.benchmark === b && x.label === labels[1])?.value;
      if (a != null && c != null) svgEl("text", { x: f.x1 + 6, y: y0 + 18, class: "direct" }, f.svg).textContent = (c - a >= 0 ? "+" : "") + ((c - a) * 100).toFixed(1) + "pp";
    }
    ref.filter((r) => r.benchmark === b).forEach((r) => { const x = xs(r.score), y = y0 + 6; marker(gg, "diamond", x, y, 5, css(COL.neutral), css("--text-secondary"), true); hit(gg, x, y, 9, r.model + " (reported)", [["score", pct(r.score)], ["source", r.source]]); });
  });
  legendKey($("#general-legend"), labels.map((l) => ({ label: l === "base" ? "Base Qwen3-4B" : l, color: l === "base" ? COL.neutral : COL.student, shape: "square" })).concat(ref.length ? [{ label: "reported (cited, not measured)", color: "--text-secondary", shape: "diamond", hollow: true }] : []));
}

/* ------------------------------------------------------------ 08 examples */
function highlight(src, evs) {
  const spans = [];
  for (const e of evs || []) { const i = src.indexOf(e.quote); if (i >= 0) spans.push([i, i + e.quote.length]); }
  spans.sort((a, b) => a[0] - b[0]);
  let out = "", pos = 0;
  for (const [a, b] of spans) { if (a < pos) continue; out += esc(src.slice(pos, a)) + "<mark>" + esc(src.slice(a, b)) + "</mark>"; pos = b; }
  return out + esc(src.slice(pos));
}
function allEvidence(o) { const out = []; (function walk(x) { if (Array.isArray(x)) x.forEach(walk); else if (x && typeof x === "object") { if ("quote" in x) out.push(x); Object.values(x).forEach(walk); } })(o); return out; }
function renderExamples() {
  const ex = D.examples || [];
  if (!ex.length) { $("#examples").innerHTML = `<div class="ex"><p class="fine">No examples yet.</p></div>`; return; }
  $("#examples").innerHTML = ex.map((e) => `<article class="ex">
    <div class="tag">${esc(TASK_NAMES[e.task_type] || e.task_type)} · ${esc(e.law_id)} · ${esc(e.model)} · <span class="${e.success ? "ok" : "bad"}">${e.success ? "✓ success" : "✗ failed"}</span></div>
    <h4>${esc(e.question)}</h4><p class="fine">${esc(e.scenario)}</p>
    <p><b>Model:</b> ${esc(e.prediction?.answer ?? "(unparseable output)")}</p>
    <p><b>Reference:</b> ${esc(e.reference?.answer ?? "")}</p>
    ${e.critical?.length ? `<p class="bad">Critical: ${esc(e.critical.join(", "))}</p>` : ""}
    <div class="src">${highlight(e.source_text || "", allEvidence(e.prediction))}</div></article>`).join("");
}

/* ------------------------------------------------------------ wiring */
function renderAll() {
  renderHero(); renderPicker(); renderScatter(); renderTable(); renderDelta(); renderScaling();
  renderReliability(); renderEfficiency(); renderTraining(); renderScale(); renderHeat(); renderCalc(); renderSpend(); renderGeneral(); renderExamples();
}
function bind() {
  const splits = [...new Set(D.runs.map((r) => r.split))];
  $("#c-split").innerHTML = (splits.length ? splits : ["test"]).map((s) => `<option>${s}</option>`).join("");
  S.split = splits.includes("test") ? "test" : splits[0] || "test";
  $("#c-split").value = S.split;
  const modes = [...new Set(D.runs.filter((r) => r.family === "student").map((r) => r.mode))];
  $("#c-mode").innerHTML = modes.map((m) => `<option value="${m}">${m.replace("_", "-")}</option>`).join("");
  S.mode = modes.includes("no_think") ? "no_think" : modes[0];
  $("#c-mode").value = S.mode;
  S.cmp = defaultCmp();
  $("#c-split").addEventListener("change", (e) => { S.split = e.target.value; S.cmp = defaultCmp(); renderCmpControls(); renderAll(); });
  $("#c-y").addEventListener("change", (e) => { S.y = e.target.value; renderScatter(); });
  // shareable view: ?x=train_examples&y=success_rate&split=ood&scale=log
  const q = new URLSearchParams(location.search);
  if (q.get("x") && X_LABEL[q.get("x")]) S.x = q.get("x");
  if (q.get("y") && Y_LABEL[q.get("y")]) S.y = q.get("y");
  if (q.get("split") && splits.includes(q.get("split"))) { S.split = q.get("split"); S.cmp = defaultCmp(); }
  if (q.get("scale") === "log" || q.get("scale") === "linear") S.scale = q.get("scale");
  $("#c-x").value = S.x; $("#c-y").value = S.y; $("#c-split").value = S.split;
  document.querySelectorAll("[data-scale]").forEach((x) => { x.classList.toggle("on", x.dataset.scale === S.scale); x.setAttribute("aria-checked", String(x.dataset.scale === S.scale)); });
  $("#c-x").addEventListener("change", (e) => { S.x = e.target.value; renderScatter(); });
  $("#c-mode").addEventListener("change", (e) => { S.mode = e.target.value; renderDelta(); });
  $("#c-train").addEventListener("change", (e) => { S.train = +e.target.value; renderTraining(); });
  $("#c-sm").addEventListener("change", renderScale);
  document.querySelectorAll("[data-scale]").forEach((b) => b.addEventListener("click", () => { S.scale = b.dataset.scale; document.querySelectorAll("[data-scale]").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); }); renderScatter(); }));
  document.querySelectorAll("[data-rows]").forEach((b) => b.addEventListener("click", () => { S.rows = b.dataset.rows; document.querySelectorAll("[data-rows]").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); }); renderTable(); }));
  $("#picker-reset").addEventListener("click", () => { S.hidden.clear(); renderPicker(); renderScatter(); renderTable(); });
  $("#theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
    try { localStorage.setItem("lexdistill-theme", document.documentElement.dataset.theme); } catch (_) {}
    renderAll();
  });
  let t; new ResizeObserver(() => { clearTimeout(t); t = setTimeout(renderAll, 120); }).observe(document.querySelector("main"));
}

(async function main() {
  try { const th = localStorage.getItem("lexdistill-theme"); if (th) document.documentElement.dataset.theme = th; } catch (_) {}
  try {
    const res = await fetch("dashboard_data.json", { cache: "no-store" });
    if (!res.ok) throw new Error(res.status);
    D = await res.json();
  } catch (e) {
    document.querySelector("main").innerHTML = `<section class="hero"><h1>No results yet</h1><p class="lede">dashboard_data.json not found. Run <code>lexdistill report</code> then <code>lexdistill dashboard</code> (or <code>lexdistill dashboard --demo</code> for synthetic UI data).</p></section>`;
    return;
  }
  D.runs ||= []; D.training ||= []; D.general ||= []; D.reference ||= []; D.examples ||= [];
  // Show only the production prompt (v2 key hint, thinking off). The v1 pilot prompt and the full-schema
  // baseline stay in reports/ but are hidden here; the mode suffix is dropped since every student run shares it.
  const MODE = "no_think_promptv2", strip = (v) => (typeof v === "string" ? v.replace(/ · no_think_promptv2| \(no_think_promptv2\)|@no_think_promptv2/g, "") : v);
  D.runs = D.runs.filter((r) => r.family !== "student" || r.mode === MODE);
  for (const r of D.runs) for (const k of ["series", "display", "label"]) r[k] = strip(r[k]);
  for (const x of D.examples) x.model = strip(x.model);
  D.training = D.training.filter((t) => t.experiment !== "SMOKE");
  bind(); initCalc(); renderCmpControls(); renderAll();
})();
