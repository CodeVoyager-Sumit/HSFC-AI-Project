"""Build a self-contained HTML dashboard (charts + candidate explorer) from the pipeline outputs."""
import base64, io, json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from mission_engine import PARAMS, INTERVENTIONS, THR

D = os.path.join(os.path.dirname(__file__), "..", "data"); O = os.path.join(os.path.dirname(__file__), "..", "outputs")
R = pd.read_csv(f"{O}/candidate_screening_and_mission_risk.csv")
M = pd.read_csv(f"{O}/baseline_model_metrics.csv"); IV = pd.read_csv(f"{O}/intervention_effects_iss.csv")
SE = pd.read_csv(f"{O}/sensitivity_iss.csv"); PL = pd.read_csv(f"{O}/plausibility_check.csv")
PC = pd.read_csv(f"{O}/intervention_effect_per_candidate_iss.csv", index_col=0)
C = pd.read_csv(f"{D}/astronaut_candidate_pool_synthetic.csv")

INK, MUTE, BLUE, ORG, GRN, RED, GREY = "#1b2430", "#6b7684", "#2f6fb3", "#d9822b", "#2e8b57", "#c0392b", "#c9d1da"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False})

def img(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

TIERS = ["Fit", "Conditional", "Optimise first", "Not suitable (screening)"]
TCOL = {"Fit": GRN, "Conditional": "#e0b43c", "Optimise first": ORG, "Not suitable (screening)": RED}
SC = [("short", "Short LEO (7 d)"), ("iss", "ISS-type (180 d)"), ("long", "Long (365 d)")]

# 1 tiers per scenario
fig, ax = plt.subplots(figsize=(6.4, 2.6)); left = np.zeros(3)
for t in TIERS:
    v = np.array([(R[f"tier_{k}"] == t).mean()*100 for k, _ in SC])
    ax.barh([n for _, n in SC], v, left=left, color=TCOL[t], label=t)
    for i, (x, w) in enumerate(zip(left, v)):
        if w > 4: ax.text(x+w/2, i, f"{w:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    left += v
ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("% of the 15,000 synthetic candidates"); ax.legend(ncol=2, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.35))
img_tiers = img(fig)

# 2 mission risks pool mean with 5-95
RK = [("sms", "Space motion sickness"), ("backpain", "Back pain"), ("bone_t1", "New bone loss to T <= -1 (0 if already below)"),
      ("hypercalciuria", "Urinary Ca above limit"), ("sans", "Optic disc oedema (SANS)"), ("anaemia", "Anaemia at landing"),
      ("stone", "Kidney stone event"), ("cardiac", "Cardiac event")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [3, 1]})
cols = [BLUE, ORG, GRN]; w = .26
for j, (k, nm) in enumerate(SC):
    mean = [R[f"{k}_p_{r}"].mean()*100 for r, _ in RK[:6]]
    axs[0].barh(np.arange(6)+(j-1)*w, mean, height=w, color=cols[j], label=nm)
axs[0].set_yticks(range(6)); axs[0].set_yticklabels([n for _, n in RK[:6]]); axs[0].invert_yaxis()
axs[0].set_xlabel("Average probability across the pool (%)"); axs[0].legend(fontsize=7.5, frameon=False)
for j, (k, nm) in enumerate(SC):
    mean = [R[f"{k}_p_{r}"].mean()*100 for r, _ in RK[6:]]
    axs[1].barh(np.arange(2)+(j-1)*w, mean, height=w, color=cols[j])
axs[1].set_yticks(range(2)); axs[1].set_yticklabels([n for _, n in RK[6:]]); axs[1].invert_yaxis(); axs[1].set_xlabel("Probability (%)")
fig.tight_layout(); img_risks = img(fig)

# 3 baseline models
met = M[M.split == "held-out states"].copy()
fig, axs = plt.subplots(1, 4, figsize=(9, 2.6), sharey=True)
order = ["Age+sex+BMI only (reference)", "Logistic regression", "Random forest", "Gradient boosting", "Oracle (true risk, ceiling)"]
short = ["ref", "LR", "RF", "GBM", "oracle"]
for ax, t in zip(axs, ["Metabolic syndrome", "Diabetes (undiagnosed)", "Hypertension", "CVD event (10-yr)"]):
    ms = order if t.startswith("CVD") else order[:4]; sh = short if t.startswith("CVD") else short[:4]
    s = met[met.task == t].set_index("model").reindex(ms)["auroc"]
    ax.bar(range(len(ms)), s.fillna(0), color=[GREY, BLUE, BLUE, BLUE, ORG][:len(ms)])
    for i, v in enumerate(s):
        if not np.isnan(v): ax.text(i, v+.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(sh, fontsize=7.5); ax.set_title(t, fontsize=8.5); ax.set_ylim(.5, 1.0)
axs[0].set_ylabel("AUROC on 6 unseen states")
fig.tight_layout(); img_models = img(fig)

# 4 sensitivity tornado
nm = {"ca_ratio": "Urine Ca rise in flight", "sms": "Motion-sickness rate", "bp": "Back-pain rate", "ode": "Optic disc oedema rate",
      "eff": "Exercise countermeasure efficacy", "hb_drop": "Hb fall", "bone_rate": "Bone loss rate", "stone6": "Stone rate (6 mo)",
      "stress": "Cardiac stress multiplier", "sms_or": "Motion-sickness history OR", "bp_or": "Back-pain history OR",
      "or_vol": "Low-fluid OR", "or_ca": "Hypercalciuria OR", "or_ua": "Uric acid OR", "or_hx": "Prior stone OR"}
te = SE.pivot(index="parameter", columns="setting", values="d_exp_conditions")
te["span"] = te.abs().max(axis=1); te = te.sort_values("span", ascending=False).head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(range(len(te)), te["low (p5)"], color=BLUE, label="parameter at 5th percentile"); ax.barh(range(len(te)), te["high (p95)"], color=ORG, label="parameter at 95th percentile")
ax.set_yticks(range(len(te))); ax.set_yticklabels([nm.get(i, i) for i in te.index]); ax.axvline(0, color=INK, lw=.6)
ax.set_xlabel("Change in expected conditions per candidate (180-day mission)"); ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.4, -.25), ncol=2)
fig.tight_layout(); img_sens = img(fig)

# 5 interventions
iv = IV.copy(); iv["short"] = ["Vitamin D", "Hydration", "Iron", "Weight/fitness", "Bone loading", "Low sodium/protein"]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
axs[0].barh(iv.short, iv.reduction_expected_conditions_affected, color=GRN); axs[0].invert_yaxis()
axs[0].set_xlabel("Fewer expected conditions\n(per affected candidate)", fontsize=8)
axs[1].barh(iv.short, iv.rel_reduction_serious_event_pct_affected, color=BLUE)
axs[1].set_xlabel("Lower serious-event risk, %\n(stone or cardiac, affected)", fontsize=8)
fig.tight_layout(); img_iv = img(fig)

# 6 zone table
Z = R.groupby("zone").agg(n=("id", "size"), fit=("tier_iss", lambda s: (s == "Fit").mean()*100),
        cond=("tier_iss", lambda s: (s == "Conditional").mean()*100), opt=("tier_iss", lambda s: (s == "Optimise first").mean()*100),
        ns=("tier_iss", lambda s: (s == "Not suitable (screening)").mean()*100)).round(1).reset_index()

# explorer data
rng = np.random.default_rng(3); pick = []
for t in TIERS:
    ids = R.index[R.tier_iss == t]; pick += list(rng.choice(ids, min(60, len(ids)), replace=False))
FL = {c: c.replace("hard_", "").replace("opt_", "").replace("_", " ") for c in R.columns if c.startswith(("hard_", "opt_"))}
ex = []
for i in pick:
    r = R.iloc[i]; c = C.iloc[i]; d = {"id": r.id, "state": r.state, "sex": r.sex, "age": int(r.age), "bg": r.background,
        "tiers": {k: r[f"tier_{k}"] for k, _ in SC}, "hard": [FL[k] for k in FL if k.startswith("hard_") and r[k]],
        "opt": [FL[k] for k in FL if k.startswith("opt_") and r[k]],
        "meas": {"BMI": round(c.bmi, 1), "BP": f"{int(c.sbp)}/{int(c.dbp)}", "FPG": None if pd.isna(c.fpg) else round(c.fpg), "Hb": None if pd.isna(c.hb) else c.hb,
                 "Vit D": None if pd.isna(c.vitd) else round(c.vitd, 1), "Hip T": None if pd.isna(c.hip_t) else c.hip_t,
                 "Urine L/d": None if pd.isna(c.urine_vol_l) else round(c.urine_vol_l, 1)}, "cvd10": round(float(r.cvd_risk10)*100, 2), "risk": {}}
    for k, _ in SC:
        d["risk"][k] = {rk: [round(float(r[f"{k}_p_{rk}"])*100, 2), round(float(r[f"{k}_p_{rk}_lo"])*100, 2), round(float(r[f"{k}_p_{rk}_hi"])*100, 2)] for rk, _ in RK}
    ivs = PC.loc[r.id].sort_values(ascending=False); d["iv"] = [[n, round(float(v), 3)] for n, v in ivs.head(3).items() if v > 0.001]
    ex.append(d)
js_data = json.dumps(ex)

def table(df, cls=""):
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    b = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f"<div class='tw'><table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"

n_t = {t: int((R.tier_iss == t).sum()) for t in TIERS}
param_tbl = table(pd.DataFrame(PARAMS, columns=["Parameter", "Value / distribution", "Source"]))
plaus = table(PL.rename(columns={"quantity": "Quantity", "published": "Published", "model": "This model"}))
zt = table(Z.rename(columns={"zone": "Zone", "n": "Candidates", "fit": "Fit %", "cond": "Conditional %", "opt": "Optimise first %", "ns": "Not suitable %"}))
mt = M[(M.split == "held-out states")][["task", "model", "auroc", "pr_auc", "brier", "ece"]].rename(columns={"task": "Task", "model": "Model", "auroc": "AUROC", "pr_auc": "PR-AUC", "brier": "Brier", "ece": "Calib. error"})
mtab = table(mt)

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Astronaut Health Risk Dashboard</title>
<style>
:root{{--bg:#f6f8fa;--card:#fff;--ink:#1b2430;--mute:#6b7684;--line:#dfe5ec;--accent:#2f6fb3;--warn:#fff5e6;--warnb:#e8c48a}}
@media(prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#12171d;--card:#1a2129;--ink:#e8edf2;--mute:#9aa6b4;--line:#2b343f;--accent:#6fa8e0;--warn:#2b2418;--warnb:#6b5426}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:20px 16px 60px}}h1{{font-size:24px;margin:8px 0 2px}}h2{{font-size:18px;margin:34px 0 8px}}h3{{font-size:15px;margin:0 0 6px}}
.sub{{color:var(--mute);margin:0 0 14px}}.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}}
.warn{{background:var(--warn);border:1px solid var(--warnb);border-radius:10px;padding:12px 14px;margin:12px 0;font-size:14px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}.k{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}}
.k b{{display:block;font-size:22px}}.k span{{color:var(--mute);font-size:12.5px}}img{{max-width:100%;height:auto}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}}th{{color:var(--mute);font-weight:600}}
select{{font:inherit;padding:6px 8px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink);max-width:100%}}
.bar{{height:10px;background:var(--line);border-radius:5px;position:relative;margin:3px 0 8px}}.bar i{{position:absolute;top:0;bottom:0;border-radius:5px;background:var(--accent)}}.bar u{{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}}
.pill{{display:inline-block;padding:2px 9px;border-radius:12px;color:#fff;font-size:12.5px;font-weight:600}}.g2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}
.tag{{display:inline-block;border:1px solid var(--line);border-radius:10px;padding:1px 8px;margin:2px 3px 2px 0;font-size:12.5px}}
</style></head><body><main>
<h1>AI-Powered Health Risk Assessment: Indian Astronaut Candidates</h1>
<p class="sub">Synthetic proof-of-concept · 15,000 candidates · baseline ML risk models + literature-anchored mission simulation + intervention what-ifs</p>
<div class="warn"><b>Read this first.</b> All people here are synthetic. Only six prevalences are calibrated to real published figures (ICMR-INDIAB 2023). Mission risks come from published spaceflight rates; person-level modifiers marked [A] are assumptions. Screening thresholds are illustrative: the official Indian selection criteria are not public. This is a decision-support prototype, not a medical or selection tool.</div>
<div class="kpis"><div class="k"><b>15,000</b><span>synthetic candidates (age 25–40)</span></div>
<div class="k"><b>{n_t['Fit']/150:.1f}%</b><span>Fit (180-day mission)</span></div><div class="k"><b>{n_t['Conditional']/150:.1f}%</b><span>Conditional</span></div>
<div class="k"><b>{n_t['Optimise first']/150:.1f}%</b><span>Optimise first</span></div><div class="k"><b>{n_t['Not suitable (screening)']/150:.1f}%</b><span>Not suitable at screening</span></div></div>
<h2>1. Screening tiers by mission type</h2><div class="card"><img src="{img_tiers}" alt="Tier distribution by mission"><p class="sub">Most candidates fall in "Optimise first" or "Conditional" because of common, correctable findings in the Indian baseline: vitamin D below 20 ng/mL, low haemoglobin (mostly women), borderline BP, weight and lipids.</p></div>
<h2>2. Mission risks (pool average)</h2><div class="card"><img src="{img_risks}" alt="Mission risks"><p class="sub">Averages across candidates; each candidate also has a 5th–95th percentile range from 200 draws of the uncertain parameters (see explorer).</p></div>
<h2>3. Candidate explorer</h2><div class="card"><label for="sel">Pick a synthetic candidate (sampled across tiers): </label><select id="sel"></select>
<div id="out" style="margin-top:12px"></div></div>
<h2>4. Baseline health-risk models (trained on the synthetic adult population)</h2><div class="card"><img src="{img_models}" alt="Model AUROC"><p class="sub">Tested on six states never used in training. On the CVD panel the orange bar is the best any model could do given random outcomes (the "oracle"); it is below 1.0 by design. Defining measurements (e.g. glucose for diabetes) are removed from the inputs. Simple age+sex+BMI is already a strong reference, so the added value of ML here is modest.</p>{mtab}</div>
<h2>5. Does the simulation match published numbers?</h2><div class="card">{plaus}</div>
<h2>6. Which assumptions matter most?</h2><div class="g2"><div class="card"><h3>Sensitivity (one parameter at a time)</h3><img src="{img_sens}" alt="Sensitivity"></div>
<div class="card"><h3>Intervention what-ifs (180-day mission)</h3><img src="{img_iv}" alt="Interventions"><p class="sub">Effect sizes of the interventions are assumptions; the chart shows modelled direction and relative size.</p></div></div>
<h2>7. By region (screening tier, 180-day mission)</h2><div class="card">{zt}<p class="sub">Regional differences come from assumed state-level shifts around calibrated national prevalences, so treat them as illustrative.</p></div>
<h2>8. Parameter table and sources</h2><div class="card">{param_tbl}</div>
<h2>9. Limitations</h2><div class="card"><ul><li>No real astronaut or candidate records exist in this project; nothing here is validated against real mission outcomes.</li>
<li>Mission-risk modifiers for individuals (odds ratios, countermeasure efficacy, time courses) are assumptions; sensitivity analysis shows how much they matter.</li>
<li>Selection thresholds are illustrative; NASA's standard (OCHMO-STD-100.1A) lists tests but, in the part we could read, few numeric cut-offs, and Indian criteria are not public.</li>
<li>Psychological, vision, hearing, fitness-test and other selection domains are not modelled.</li></ul></div>
</main>
<script>
const DATA={js_data};
const RK={json.dumps(RK)};const SC={json.dumps(SC)};
const COL={json.dumps(TCOL)};
const sel=document.getElementById('sel');
DATA.forEach((d,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=d.id+' · '+d.sex+', '+d.age+' · '+d.state+' · '+d.tiers.iss;sel.appendChild(o)}});
function bar(v){{const [m,lo,hi]=v;const mx=Math.max(hi*1.15,1);return `<div class="bar"><i style="left:${{lo/mx*100}}%;width:${{Math.max((hi-lo)/mx*100,1)}}%"></i><u style="left:${{m/mx*100}}%"></u></div>`}}
function render(){{const d=DATA[sel.value];let h=`<div class="g2"><div><h3>Profile</h3><p>${{d.id}} · ${{d.sex}}, ${{d.age}} · ${{d.state}} · ${{d.bg}}</p>`;
for(const [k,v] of Object.entries(d.meas))h+=`<span class="tag">${{k}}: ${{v===null?'missing':v}}</span>`;
h+=`<span class="tag">10-yr CVD risk: ${{d.cvd10}}%</span><h3 style="margin-top:12px">Findings</h3>`;
h+=d.hard.length?d.hard.map(x=>`<span class="tag" style="border-color:#c0392b">${{x}}</span>`).join(''):'';
h+=d.opt.length?d.opt.map(x=>`<span class="tag">${{x}}</span>`).join(''):(d.hard.length?'':'<span class="tag">none flagged</span>');
h+=`<h3 style="margin-top:12px">Tier by mission</h3>`;
SC.forEach(([k,n])=>{{h+=`<p style="margin:4px 0">${{n}}: <span class="pill" style="background:${{COL[d.tiers[k]]}}">${{d.tiers[k]}}</span></p>`}});
h+=`<h3 style="margin-top:12px">Best interventions (180 d)</h3>`;
h+=d.iv.length?d.iv.map(x=>`<p style="margin:3px 0">${{x[0]}}<br><span style="color:var(--mute)">−${{x[1]}} expected conditions</span></p>`).join(''):'<p style="color:var(--mute)">No modelled gain for this profile.</p>';
h+=`</div><div><h3>Mission risk, 180 days (dot = mean, bar = 5th–95th percentile)</h3>`;
RK.forEach(([k,n])=>{{const v=d.risk.iss[k];h+=`<div style="font-size:13px">${{n}}: <b>${{v[0]}}%</b> <span style="color:var(--mute)">(${{v[1]}}–${{v[2]}})</span></div>${{bar(v)}}`}});
h+=`<p style="color:var(--mute);font-size:12.5px">Short mission: SMS ${{d.risk.short.sms[0]}}%, anaemia ${{d.risk.short.anaemia[0]}}%, SANS ${{d.risk.short.sans[0]}}%.</p></div></div>`;
document.getElementById('out').innerHTML=h}}
sel.addEventListener('change',render);render();
</script></body></html>"""
open(f"{O}/dashboard.html", "w", encoding="utf-8").write(html)
print("dashboard", len(html)//1024, "KB; explorer candidates", len(ex))