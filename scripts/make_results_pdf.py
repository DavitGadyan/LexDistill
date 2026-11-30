"""Build reports/sft_distillation_results.pdf from reports/dashboard_data.json.

HTML + inline matplotlib SVG charts, printed to PDF with headless Chrome.
Usage: python scripts/make_results_pdf.py
"""
import io, json, subprocess, html, shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = json.load(open(ROOT / "reports/dashboard_data.json"))
OUT_HTML = ROOT / "reports/sft_distillation_results.html"
OUT_PDF = ROOT / "reports/sft_distillation_results.pdf"
SPLITS = ["test", "gold", "ood"]
MODE = "no_think_promptv2"
BLUE, GREY, ORANGE = "#2a6fdb", "#b8bec8", "#e8833a"

runs = [r for r in D["runs"] if r.get("comparable", True)]
meta = D["meta"]

def pct(x):
    return "—" if x is None else f"{x*100:.1f}%"

def num(x, f="{:.2f}"):
    return "—" if x is None else f.format(x)

def svg(fig):
    b = io.StringIO()
    fig.savefig(b, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = b.getvalue()
    return s[s.index("<svg"):]

import re
def name(r):
    return re.sub(r" E\d\w* \(.*\)$", "", r["display"])

def is_kd(r): return "KD" in r["display"]

def get(family, exp, split, mode=MODE):
    for r in runs:
        if name(r) == family and r["exp"] == exp and r["split"] == split and r["mode"] == mode:
            return r

def mean_split(family, exp):
    v = [get(family, exp, s) for s in SPLITS]
    return None if any(x is None for x in v) else sum(x["score"] for x in v) / 3

families = sorted({name(r) for r in runs if r["exp"] == "E3" and not is_kd(r)},
                  key=lambda f: -(mean_split(f, "E3") or 0))

# ---------- Chart 1: base vs SFT per family per split ----------
fams = []
for f in families:
    if all(get(f, "E0", s) and get(f, "E3", s) for s in SPLITS):
        fams.append(f)

def sft(f, s):
    return get(f, "E3", s)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
for ax, s in zip(axes, SPLITS):
    xs = range(len(fams))
    b = [get(f, "E0", s)["score"] * 100 for f in fams]
    t = [sft(f, s)["score"] * 100 for f in fams]
    ax.bar([x - 0.2 for x in xs], b, 0.4, color=GREY, label="Base (E0)")
    ax.bar([x + 0.2 for x in xs], t, 0.4, color=BLUE, label="SFT-distilled (E3)")
    ax.set_xticks(list(xs)); ax.set_xticklabels(fams, rotation=35, ha="right", fontsize=8)
    ax.set_title(f"{s} (n={get(fams[0],'E0',s)['n']})", fontsize=10)
    ax.grid(axis="y", alpha=.3); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Score (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.06))
chart_uplift = svg(fig)

# ---------- Chart 2: Qwen3-4B progression ----------
def q4(label, s):
    for r in runs:
        if r["split"] != s or r["mode"] != MODE or not name(r).startswith("Qwen3-4B"): continue
        if label == "KD E3" and is_kd(r): return r
        if label != "KD E3" and r["exp"] == label and not is_kd(r): return r
fig, ax = plt.subplots(figsize=(7.5, 3.2))
labels = ["E0", "E1c", "E2", "E3", "KD E3"] + [e for e in ("E4", "E5", "E6") if q4(e, "test")]
ex = {"E0": "0 ex.", "E1c": "200 ex.", "E2": "404 ex.", "E3": "826 ex.", "KD E3": "826 ex.", "E4": "RFT", "E5": "DPO", "E6": "GRPO"}
for s, c, m in zip(SPLITS, [BLUE, ORANGE, "#3aa676"], ["o", "s", "^"]):
    ys = [(q4(l, s) or {}).get("score") for l in labels]
    ax.plot(labels, [y * 100 if y is not None else None for y in ys], marker=m, color=c, label=s)
ax.set_ylabel("Score (%)"); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
ax.set_xticks(range(len(labels))); ax.set_xticklabels([f"{l}\n({ex[l]})" for l in labels], fontsize=8)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
chart_prog = svg(fig)

# ---------- Chart 3: per-task heatmap (test, E3) ----------
e3_test = sorted([r for r in runs if r["split"] == "test" and r["exp"] == "E3" and r["mode"] == MODE],
                 key=lambda r: -r["score"])
tasks = sorted({t for r in e3_test for t in r["per_task"]})
import numpy as np
M = np.array([[r["per_task"].get(t, {}).get("primary", np.nan) * 100 for t in tasks] for r in e3_test])
fig, ax = plt.subplots(figsize=(9, 0.42 * len(e3_test) + 1.4))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(tasks))); ax.set_xticklabels([t.replace("_", " ") for t in tasks], rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(e3_test))); ax.set_yticklabels([r["display"].split(" (")[0] for r in e3_test], fontsize=8)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 60 else "black")
ntask = {t: e3_test[0]["per_task"].get(t, {}).get("n") for t in tasks}
ax.set_title("Per-task primary score on test, SFT E3 students (n per task: " +
             ", ".join(f"{t.split('_')[0]}={n}" for t, n in ntask.items()) + ")", fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.025)
chart_task = svg(fig)

# ---------- Tables ----------
COLS = [("Model", lambda r: html.escape(r["display"].replace(f" ({MODE})", ""))),
        ("n", lambda r: r["n"]), ("Score", lambda r: pct(r["score"])), ("Success", lambda r: pct(r["success_rate"])),
        ("Schema", lambda r: pct(r["schema_validity"])), ("Evidence", lambda r: pct(r["evidence_validity"])),
        ("Unsupp. cit.", lambda r: pct(r["unsupported_citation_rate"])), ("Critical err", lambda r: pct(r["critical_error_rate"])),
        ("Abstain rec.", lambda r: pct(r["abstention_recall"])), ("ECE", lambda r: num(r["ece"], "{:.3f}")),
        ("p50 s", lambda r: num(r["latency_p50_s"]))]

def table(rows, hl=lambda r: False):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c, _ in COLS) + "</tr>"
    for r in rows:
        cls = ' class="sft"' if hl(r) else ""
        h += f"<tr{cls}>" + "".join(f"<td>{f(r)}</td>" for _, f in COLS) + "</tr>"
    return h + "</table>"

split_tables = ""
for s in SPLITS:
    rows = sorted([r for r in runs if r["split"] == s and r["mode"] == MODE], key=lambda r: -r["score"])
    split_tables += f"<h3>Split: {s}</h3>" + table(rows, hl=lambda r: r["exp"] != "E0")

# Uplift table
up = "<table><tr><th>Student</th>" + "".join(f"<th>{s}: base → SFT</th>" for s in SPLITS) + "<th>Mean Δ</th></tr>"
for f in fams:
    cells, ds = "", []
    for s in SPLITS:
        b, t = get(f, "E0", s)["score"], sft(f, s)["score"]
        ds.append(t - b)
        cells += f"<td>{b*100:.1f} → <b>{t*100:.1f}</b> <span class='d'>({(t-b)*100:+.1f})</span></td>"
    up += f"<tr><td>{f}</td>{cells}<td><b>{sum(ds)/3*100:+.1f} pp</b></td></tr>"
up += "</table>"

# Training table
tr = "<table><tr><th>Run</th><th>Base model</th><th>Exp</th><th>Train ex.</th><th>Runtime</th><th>Peak VRAM</th><th>Energy</th><th>Final loss</th></tr>"
for t in D["training"]:
    if t["experiment"] == "SMOKE": continue
    losses = [c["loss"] for c in t.get("curve", []) if "loss" in c]
    loss = losses[-1] if losses else None
    tr += (f"<tr><td>{t['run_id']}</td><td>{t['base']}</td><td>{t['experiment']}</td><td>{t['train_examples']}</td>"
           f"<td>{t['runtime_s']/60:.0f} min</td><td>{t['vram']['max_reserved_gb']:.1f} GB</td>"
           f"<td>{t['power']['energy_kwh']:.3f} kWh</td><td>{num(loss, '{:.3f}')}</td></tr>")
tr += "</table>"

sp = "<table><tr><th>Stage</th><th>Model</th><th>Items</th><th>Input tok</th><th>Output tok</th></tr>"
for r in D["api_spend"]["rows"]:
    sp += f"<tr><td>{r['stage']}</td><td>{r['model']}</td><td>{r['n']}</td><td>{r['input_tokens']:,}</td><td>{r['output_tokens']:,}</td></tr>"
sp += "</table>"

# Headline numbers
best = {s: max((r for r in runs if r["split"] == s and r["mode"] == MODE), key=lambda r: r["score"]) for s in SPLITS}
mean_up = {f: sum(sft(f, s)["score"] - get(f, "E0", s)["score"] for s in SPLITS) / 3 for f in fams}
top_up = max(mean_up, key=mean_up.get)
unsup_base = [get(f, "E0", s)["unsupported_citation_rate"] for f in fams for s in SPLITS]
unsup_sft = [sft(f, s)["unsupported_citation_rate"] for f in fams for s in SPLITS]
dc = meta["dataset_counts"]
cells = [(f, s, sft(f, s)["score"] - get(f, "E0", s)["score"]) for f in fams for s in SPLITS]
regress = [c for c in cells if c[2] < 0]
n_up = len(cells) - len(regress)
reg_txt = "; ".join(f"{f} on {s} ({d*100:+.1f} pp)" for f, s, d in regress) or "none"
ece_cells = [(sft(f, s)["ece"], get(f, "E0", s)["ece"]) for f in fams for s in SPLITS]
ece_cells = [(a, b) for a, b in ece_cells if a is not None and b is not None]  # ECE undefined when a run has no scorable confidences
ece_drop = sum(a < b for a, b in ece_cells)

tiles = "".join(f"<div class='tile'><div class='k'>Best on {s}</div><div class='v'>{pct(best[s]['score'])}</div>"
                f"<div class='s'>{html.escape(best[s]['display'].replace(f' ({MODE})',''))}</div></div>" for s in SPLITS)
tiles += (f"<div class='tile'><div class='k'>Largest mean uplift</div><div class='v'>{mean_up[top_up]*100:+.1f} pp</div>"
          f"<div class='s'>{top_up}, base → SFT</div></div>")

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>LexDistill SFT Results</title>
<style>
@page {{ size: A4; margin: 14mm 12mm; }}
body {{ font-family: 'DejaVu Sans', Helvetica, Arial, sans-serif; color:#1d2330; font-size:9.5pt; line-height:1.4; }}
h1 {{ font-size:20pt; margin:0 0 2px; }} h2 {{ font-size:13pt; border-bottom:2px solid {BLUE}; padding-bottom:2px; margin-top:20px; }}
h3 {{ font-size:10.5pt; margin:12px 0 4px; }} h2, h3 {{ break-after:avoid; page-break-after:avoid; }}
.meta {{ color:#5b6474; font-size:8.5pt; }}
table {{ border-collapse:collapse; width:100%; font-size:7.6pt; margin:4px 0 8px; page-break-inside:auto; }}
th {{ background:#eef2f8; text-align:left; padding:3px 4px; }} td {{ padding:2.5px 4px; border-bottom:1px solid #e4e7ec; }}
tr {{ page-break-inside:avoid; }} tr.sft td {{ background:#f4f8ff; }}
.d {{ color:#2f8a4f; }} .tiles {{ display:flex; gap:8px; margin:10px 0; }}
.tile {{ flex:1; border:1px solid #dfe4ec; border-radius:6px; padding:8px; }}
.tile .k {{ font-size:7.5pt; color:#5b6474; text-transform:uppercase; }} .tile .v {{ font-size:17pt; font-weight:bold; color:{BLUE}; }}
.tile .s {{ font-size:7.5pt; }} svg {{ max-width:100%; height:auto; }} .pb {{ page-break-before:always; }}
ul {{ margin:4px 0; padding-left:18px; }} .note {{ font-size:8pt; color:#5b6474; }}
</style></head><body>
<h1>LexDistill — SFT Distillation Results</h1>
<div class="meta">Benchmark: {meta['benchmark']} · generated {meta['generated_at']} · commit <code>{meta['git_commit'][:7]}</code> ·
dataset <code>{meta['dataset_hash']}</code> · legal as-of {meta['as_of_date']}<br>
Splits: train {dc['train']} · validation {dc['validation']} · test {dc['test']} · gold {dc['gold']} · OOD {dc['ood']}.
All numbers measured by this repository; prompt mode <code>{MODE}</code> unless noted. Not legal advice.</div>

<div class="tiles">{tiles}</div>

<h2>Summary</h2>
<ul>
<li>QLoRA SFT on Claude-teacher answers (E3, ~730–830 examples) raised the score in {n_up} of {len(cells)} student × split cells. Mean gain over the base model, averaged across the three splits, runs from {min(mean_up.values())*100:+.1f} to {max(mean_up.values())*100:+.1f} pp per student.</li>
<li>Regressions: {reg_txt}. Both are on gold (n=23), where one item is worth about 4 pp.</li>
<li>The best test-split student is <b>{html.escape(best['test']['display'].replace(f' ({MODE})',''))}</b> at {pct(best['test']['score'])} (success {pct(best['test']['success_rate'])}, critical errors {pct(best['test']['critical_error_rate'])}).</li>
<li>Unsupported-citation rate falls from a mean of {sum(unsup_base)/len(unsup_base)*100:.1f}% in base models to {sum(unsup_sft)/len(unsup_sft)*100:.1f}% after SFT. Schema validity is 95–100% for every E3 student.</li>
<li>The biggest gains come from the students whose base models mostly failed the output format (Qwen3-1.7B, Granite-3.3 8B, Mistral-Nemo 12B: base schema validity 26–80%). SFT brings their schema validity to 95–100%.</li>
<li>Calibration: ECE is lower after SFT in {ece_drop} of {len(ece_cells)} cells with ECE defined.</li>
<li>Caveat: the eval sets are small (test 51, gold 23, OOD 42), so differences of a few points between E3 students are within noise.</li>
</ul>

<h2>Base vs SFT-distilled, per student</h2>
{up}
{chart_uplift}

<h2>Qwen3-4B: data-scale and recipe progression</h2>
<p class="note">E1/E1b were early recipes. E1 (no-think prompt) and E1b score near zero on test and are omitted from the chart; they appear in the full tables.
"KD E3" is the 4B student trained with teacher-logit knowledge distillation on the same E3 data.</p>
{chart_prog}

<h2>Per-task breakdown (test)</h2>
{chart_task}

<h2 class="pb">Full results by split</h2>
<p class="note">Blue-tinted rows are fine-tuned students; plain rows are base models (E0). Score is the task-weighted primary metric; success is the strict per-item pass rate.</p>
{split_tables}

<h2 class="pb">Training runs (QLoRA, single 16 GB GPU)</h2>
{tr}

<h2>Teacher data generation (Claude API)</h2>
{sp}
<p class="note">Recorded API cost in the ledger: ${D['api_spend']['total_usd']}. "oracle-code" rows are answers computed deterministically, with no API call.</p>
</body></html>"""

OUT_HTML.write_text(page)
chrome = shutil.which("google-chrome") or shutil.which("chromium")
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True, capture_output=True)
print(OUT_PDF)
