"""Streamlit app: enter a candidate's data, choose a mission, get tier, risks and recommendations.
Run from the src folder:   streamlit run app.py
"""
import io
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from app_core import (STATES, SCENARIOS, RISKS, ADVICE, REQUIRED, LAB_COLS, FLAG_COLS, train_models, assess,
                      validate_upload, assess_batch, row_to_profile, template_csv)
from llm_recommend import recommend, order_flags
from report import build_report

st.set_page_config(page_title="Astronaut Health Risk Assessment", layout="wide")
st.title("Astronaut candidate health risk assessment")
st.caption("Research prototype built on synthetic data. Not a medical or selection tool: risks combine published spaceflight rates with "
           "assumed person-level modifiers, and screening thresholds are illustrative.")


@st.cache_resource(show_spinner="Training baseline models on the synthetic population (first run only, ~20 s)...")
def get_models():
    return train_models()


def table(df, **kw):
    """st.dataframe at full width across Streamlit versions."""
    try: st.dataframe(df, hide_index=True, width="stretch", **kw)
    except Exception: st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def wrap_table(df, right=()):
    """Table whose cells wrap onto several lines (st.dataframe cuts long text off at the cell edge).
    Rendered as a Markdown table, so it works in every Streamlit version."""
    esc = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    head = "| " + " | ".join(esc(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---:" if c in right else "---" for c in df.columns) + " |"
    rows = ["| " + " | ".join(esc(v) for v in r) + " |" for r in df.itertuples(index=False)]
    st.markdown("\n".join([head, sep] + rows))


models = get_models()
TIERS = ["Fit", "Conditional", "Optimise first", "Not suitable (screening)"]


def make_out(p, days, label=None):
    """Assess one candidate profile and package everything the result screens need."""
    with st.spinner("Running mission simulation..."):
        R = assess(models, p, days)
    with st.spinner("Preparing recommendations..."):
        rec = recommend(R, days)
    sbp, dbp, fpg, a1c = p["sbp"], p["dbp"], p["fpg"], p["hba1c"]
    bpc = "stage-2 range" if (sbp >= 160 or dbp >= 100) else "hypertension range" if (sbp >= 140 or dbp >= 90) else "below 140/90"
    msgs = [f"BP {sbp:.0f}/{dbp:.0f}: {bpc}" + (" (on treatment)" if p["htn_treated"] else "")]
    if fpg is not None: msgs.append(f"fasting glucose {fpg:.0f}: " + ("diabetes range" if fpg >= 126 else "borderline (100-125)" if fpg >= 100 else "normal"))
    if a1c is not None: msgs.append(f"HbA1c {a1c:.1f}%: " + ("diabetes range" if a1c >= 6.5 else "prediabetes range (not used for the tier)" if a1c >= 5.7 else "normal"))
    provisional = bool(R["missing"]) and R["tier"] in ("Fit", "Conditional")      # missing data can only add flags, never remove them
    iv = R["interventions"].copy(); iv = iv[iv.score > 0.005]                      # hide effects too small to mean anything
    return dict(R=R, rec=rec, days=days, p=p, measured="; ".join(msgs), iv=iv, label=label,
                tier_label=R["tier"] + (" (provisional)" if provisional else ""))


def open_in_single(cid):
    """Button callback: send one candidate from the batch results to the single-candidate view."""
    b = st.session_state.get("batch")
    if not b: return
    row = b["clean"][b["clean"].id == cid].iloc[0]
    st.session_state["pending"] = dict(p=row_to_profile(row), days=b["days"], label=cid)
    st.session_state["mode"] = "Single candidate"


def render_batch():
    st.subheader("Assess many candidates from a CSV file")
    st.caption(f"Every row goes through the same steps as the single-candidate form: baseline models, screening tier, "
               f"{days}-day mission simulation and best intervention. Change the mission in the sidebar.")
    with st.expander("Which columns does the CSV need?"):
        st.markdown("**Required:** " + ", ".join(f"`{c}`" for c in REQUIRED) + ".  \n"
                    "**Optional flags** (1/0 or yes/no; blank means no, `urban` blank means yes): " + ", ".join(f"`{c}`" for c in FLAG_COLS) + ".  \n"
                    "**Optional labs and measurements** (a blank cell means *not measured*): " + ", ".join(f"`{c}`" for c in LAB_COLS) + ".  \n"
                    "**Also accepted:** `id` (otherwise the row number is used), `background`, and `activity` (0/1/2 or Low/Moderate/High; blank means Moderate). "
                    "Column names are not case-sensitive and extra columns are ignored, so the synthetic candidate-pool CSV works as it is.")
        st.download_button("Download CSV template", template_csv(), file_name="candidate_template.csv", mime="text/csv")
    up = st.file_uploader("Upload candidate CSV", type=["csv"])
    with_iv = st.checkbox("Also find the best intervention for each candidate (slower)", True)
    if up is None:
        st.info("Upload a CSV to begin. To try it, download the template above or use data/astronaut_candidate_pool_synthetic.csv.")
        return
    data = up.getvalue() if hasattr(up, "getvalue") else up.read()
    raw = None
    for enc in ("utf-8-sig", "latin-1"):                     # Excel often saves CSV in a Windows code page, not UTF-8
        try: raw = pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python"); break      # sep=None: comma or semicolon
        except Exception as e: err = e
    if raw is None:
        st.error(f"Could not read the file as CSV ({err})."); return
    if raw.empty:
        st.error("The file has no rows."); return
    try: clean, rejected, notes = validate_upload(raw)
    except ValueError as e:
        st.error(str(e) + ". Download the template above to see the expected columns."); return
    st.write(f"**{len(raw):,}** rows read: **{len(clean):,}** usable, **{len(rejected):,}** rejected.")
    if notes:
        with st.expander(f"Notes on the file ({len(notes)})"):
            for n in notes: st.markdown(f"- {n}")
    if len(rejected):
        with st.expander(f"Rejected rows ({len(rejected):,}) and why"):
            table(rejected)
            st.download_button("Download rejected rows", rejected.to_csv(index=False), file_name="rejected_rows.csv", mime="text/csv")
    if clean.empty:
        st.error("No usable rows. Fix the problems listed above and upload again."); return
    if len(clean) > 5000:
        st.warning(f"{len(clean):,} candidates will take about {len(clean)//400 + 1} seconds or more.")
    sig = (up.name, up.size, days, with_iv)
    if st.button("Assess all candidates", type="primary"):
        bar = st.progress(0.0)
        with st.spinner(f"Assessing {len(clean):,} candidates for a {days}-day mission..."):
            res = assess_batch(models, clean, days, interventions=with_iv, progress=lambda f: bar.progress(float(min(max(f, 0.0), 1.0))))
        bar.empty()
        st.session_state["batch"] = dict(res=res, clean=clean, days=days, sig=sig, name=up.name)
    b = st.session_state.get("batch")
    if not b or b["sig"] != sig:
        if b: st.info("Press 'Assess all candidates' to update the results for this file and these settings.")
        return
    res = b["res"]; n = len(res)
    counts = res.tier.value_counts().reindex(TIERS).fillna(0).astype(int)
    st.subheader(f"Results for {b['name']}: {b['days']}-day mission")
    cols = st.columns(5); cols[0].metric("Candidates", f"{n:,}")
    for c, t in zip(cols[1:], TIERS): c.metric(f"{t} ({counts[t]:,})", f"{counts[t]/n*100:.1f}%")
    if int(res.provisional.sum()):
        st.caption(f"{int(res.provisional.sum()):,} 'Fit' or 'Conditional' results are provisional: some labs are not measured, and the tier could only get worse once they are.")
    t1, t2, t3 = st.tabs(["Results table", "Group summary", "Open one candidate"])
    with t1:
        sel = st.multiselect("Show tiers", TIERS, default=TIERS)
        table(res[res.tier.isin(sel)].round(2))
        st.download_button("Download all results (CSV)", res.round(4).to_csv(index=False), file_name="batch_assessment.csv", mime="text/csv")
    with t2:
        st.subheader("Tier distribution"); st.bar_chart(counts)
        st.subheader("Average risk across the file")
        mc = [nm + " (%)" for _, nm in RISKS] + ["serious_event_%", "cvd_10yr_%", "metabolic_syndrome_%", "undiagnosed_diabetes_%", "hypertension_%", "expected_conditions"]
        table(pd.DataFrame({"Measure": mc, "Mean": res[mc].mean().values, "Median": res[mc].median().values, "Highest": res[mc].max().values}).round(2))
        fc = res.findings.str.split("; ").explode(); fc = fc[fc.notna() & (fc != "")].value_counts()
        st.subheader("Most common screening findings")
        if fc.empty: st.write("No screening findings in this file.")
        else: table(pd.DataFrame({"Finding": fc.index, "Candidates": fc.values, "% of file": (fc.values/n*100).round(1)}))
        if "best_intervention" in res.columns:
            bi = res.best_intervention.value_counts()
            st.subheader("Best intervention per candidate")
            table(pd.DataFrame({"Intervention": bi.index, "Candidates": bi.values, "% of file": (bi.values/n*100).round(1)}))
    with t3:
        cid = st.selectbox("Candidate", res.id.tolist())
        row = res[res.id == cid].iloc[0]
        st.markdown(f"**{cid}**: {row.tier}" + (" (provisional)" if row.provisional else "") + (f". Findings: {row.findings}." if row.findings else ". No screening findings."))
        st.button("Open the full assessment in the single-candidate view", on_click=open_in_single, args=(cid,))
        st.caption("This runs the full single-candidate analysis (charts, recommendations, report download) for the selected row.")


with st.sidebar:
    mode = st.radio("Mode", ["Single candidate", "CSV batch"], key="mode")
    st.header("Mission")
    preset = st.selectbox("Mission type", list(SCENARIOS) + ["Custom"], index=1)
    days = SCENARIOS[preset] if preset != "Custom" else st.slider("Mission length (days)", 1, 730, 180)
    st.caption(f"Mission length used: {days} days")

if mode == "CSV batch":
    render_batch(); st.stop()
if st.session_state.get("pending"):
    pend = st.session_state.pop("pending")
    st.session_state["out"] = make_out(pend["p"], pend["days"], pend["label"])
out = st.session_state.get("out")

st.caption("Tick 'not measured' on any lab you do not have; the model then uses population-typical values for that item.")
with st.expander("Candidate data", expanded=out is None):
  with st.form("profile"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Person")
        sex = st.selectbox("Sex", ["M", "F"]); age = st.number_input("Age (years)", 20, 60, 30)
        state = st.selectbox("State / UT", sorted(STATES), index=sorted(STATES).index("Delhi"))
        urban = st.checkbox("Urban residence", True)
        background = st.selectbox("Background", ["Pilot/Military", "Engineer", "Medical", "Scientist", "Other"], index=1)
        activity = st.selectbox("Physical activity", [0, 1, 2], index=2, format_func=lambda v: ["Low", "Moderate", "High"][v])
        tobacco = st.checkbox("Current tobacco use"); alcohol = st.checkbox("Current alcohol use")
        vegetarian = st.checkbox("Vegetarian"); family = st.checkbox("Family history of heart disease")
        ms = st.checkbox("History of motion sickness"); bp_h = st.checkbox("History of low-back pain"); stone = st.checkbox("Past kidney stone")
        htn_t = st.checkbox("On blood-pressure medication")
    with c2:
        st.subheader("Body and heart")
        height = st.number_input("Height (cm)", 130.0, 210.0, 172.0); weight = st.number_input("Weight (kg)", 35.0, 160.0, 68.0)
        waist = st.number_input("Waist (cm)", 50.0, 150.0, 82.0)
        sbp = st.number_input("Systolic BP (mmHg)", 80, 220, 118); dbp = st.number_input("Diastolic BP (mmHg)", 40, 140, 76)
        def opt(label, lo, hi, val, key, step=None):
            na = st.checkbox(f"{label}: not measured", key=key+"_na")
            v = st.number_input(label, lo, hi, val, step=step, key=key)
            return None if na else v
        hr = opt("Resting heart rate (bpm)", 35.0, 130.0, 64.0, "hr")
        vo2 = opt("VO2 max (ml/kg/min)", 15.0, 80.0, 46.0, "vo2")
        hip = opt("Hip bone density T-score", -4.0, 4.0, 0.0, "hip", 0.1)
        st.caption("Resting heart rate and VO2 max feed the baseline models only; they have no screening threshold.")
    with c3:
        st.subheader("Blood and urine")
        fpg = opt("Fasting glucose (mg/dL)", 50.0, 400.0, 90.0, "fpg")
        a1c = opt("HbA1c (%)", 3.5, 15.0, 5.4, "a1c", 0.1)
        ldl = opt("LDL cholesterol (mg/dL)", 30.0, 300.0, 100.0, "ldl")
        hdl = opt("HDL cholesterol (mg/dL)", 15.0, 120.0, 48.0, "hdl")
        tg = opt("Triglycerides (mg/dL)", 30.0, 800.0, 110.0, "tg")
        hb = opt("Haemoglobin (g/dL)", 6.0, 20.0, 14.0, "hb", 0.1)
        vitd = opt("Vitamin D, 25-OH (ng/mL)", 3.0, 100.0, 24.0, "vitd")
        ua = opt("Uric acid (mg/dL)", 2.0, 12.0, 5.5, "ua", 0.1)
        cr = opt("Creatinine (mg/dL)", 0.3, 3.0, 0.9, "cr", 0.01)
        uv = opt("Urine volume (L/day)", 0.3, 5.0, 1.8, "uv", 0.1)
        uca = opt("Urinary calcium (mg/day)", 20.0, 600.0, 170.0, "uca")
    go = st.form_submit_button("Assess candidate", type="primary")

if go:
    p = dict(sex=sex, age=int(age), state=state, urban=urban, background=background, activity=activity, tobacco=tobacco,
             alcohol=alcohol, vegetarian=vegetarian, family_hx_cvd=family, motion_sickness_hx=ms, back_pain_hx=bp_h,
             kidney_stone_hx=stone, htn_treated=htn_t, height_cm=height, weight_kg=weight, waist_cm=waist, sbp=sbp, dbp=dbp,
             rest_hr=hr, vo2max=vo2, hip_t=hip, fpg=fpg, hba1c=a1c, ldl=ldl, hdl=hdl, tg=tg, hb=hb, vitd=vitd, uric_acid=ua,
             creatinine=cr, urine_vol_l=uv, urine_ca_mg=uca)
    out = make_out(p, days)
    st.session_state["out"] = out

if out:
    R, rec, d = out["R"], out["rec"], out["rec"]["data"]
    if out["days"] != days:
        st.info(f"The result below is for a {out['days']}-day mission. Press 'Assess candidate' to update it for {days} days.")
    MEANING = {"Fit": "No screening flags and mission risks within the illustrative limits.",
               "Conditional": "Minor findings or an elevated mission risk to address.",
               "Optimise first": "Correctable cardiometabolic or skeletal findings to address before further consideration.",
               "Not suitable (screening)": "At least one hard screening flag; medical evaluation is needed."}
    banner = {"Fit": st.success, "Conditional": st.warning, "Optimise first": st.warning, "Not suitable (screening)": st.error}[R["tier"]]
    if out.get("label"): st.caption(f"Candidate from the CSV batch: {out['label']}")
    banner(f"**{out['tier_label']}.** {MEANING[R['tier']]}")
    if R["missing"]:
        st.caption("Not measured: " + ", ".join(R["missing"]) + ". Mission risks use population-typical values for these, and the tier could only get worse once they are measured.")

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Mission risks", "Recommendations", "Interventions"])

    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("BMI", f"{R['bmi']:.1f}"); k2.metric("Mission length", f"{out['days']} days")
        k3.metric("Serious event (stone or cardiac)", f"{R['risk']['p_serious']*100:.2f}%")
        k4.metric("Expected conditions", f"{R['risk']['exp_conditions']:.2f}")
        st.subheader("Baseline health risk")
        bl = R["baseline"]; x1, x2, x3, x4 = st.columns(4)
        for col, lab, val in [(x1, "10-year CVD event risk", f"{bl.cvd_risk10*100:.1f}%"), (x2, "Metabolic syndrome (estimate)", f"{bl.p_mets*100:.0f}%"),
                              (x3, "Undiagnosed diabetes (estimate)", f"{bl.p_dm*100:.0f}%"), (x4, "Hypertension (estimate)", f"{bl.p_htn*100:.0f}%")]:
            with col.container(border=True): st.metric(lab, val)
        st.caption("Estimates are made without glucose and blood pressure, so they do not change with those entries. Measured: " + out["measured"] + ".")
        st.subheader("Screening findings")
        if not R["flags"]:
            st.success("No screening flags.")
        else:
            fl = pd.DataFrame([dict(Severity="Hard flag" if f.startswith("hard_") else "To optimise", Finding=ADVICE[f][0], Guidance=ADVICE[f][1])
                               for f in order_flags(R["flags"])])
            wrap_table(fl)

    with tab2:
        st.subheader(f"Mission risks for {out['days']} days")
        rows = [dict(Risk=nm, Mean=R["risk"][k]*100, Low=R["risk"][k+"_lo"]*100, High=R["risk"][k+"_hi"]*100) for k, nm in RISKS]
        rd = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(7, 3.4)); y = range(len(rd))
        ax.barh(list(y), rd.Mean, color="#2f6fb3", xerr=[rd.Mean-rd.Low, rd.High-rd.Mean], ecolor="#6b7684", capsize=3)
        ax.set_yticks(list(y)); ax.set_yticklabels(rd.Risk); ax.invert_yaxis(); ax.set_xlabel("Probability (%), mean with 5th-95th percentile")
        ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); st.pyplot(fig)
        table(rd.round(1).rename(columns={"Mean": "Mean %", "Low": "5th %", "High": "95th %"}))
        st.caption(f"Expected number of mission-related conditions: {R['risk']['exp_conditions']:.2f} "
                   f"({R['risk']['exp_conditions_lo']:.2f}-{R['risk']['exp_conditions_hi']:.2f}).")
        with st.expander("How to read these risks"):
            st.markdown("- **Hip T-score at or below -1.0 at landing** includes people who start below -1.0; the tier uses the extra chance of crossing -1.0 during the mission.\n"
                        "- **Anaemia at landing** follows the published pattern (5 of 13 crew clinically anaemic 4 days after a 6-month mission, Trudel et al. 2022), so high values after long missions are expected even for a healthy candidate.\n"
                        "- **Ranges** come from 1,000 random draws of the uncertain parameters.")

    with tab3:
        if d["summary"]: st.info(d["summary"])
        if d["incomplete"]: st.warning(d["incomplete"])
        st.subheader("Priority actions")
        if not d["actions"]:
            st.write("No priority actions. Keep current habits and review the mission risks.")
        for a in d["actions"]:
            with st.container(border=True):
                l, r = st.columns([1, 2])
                l.markdown(f"**{a['n']}. {a['area']}**"); l.caption(a["finding"])
                r.markdown(a["action"])
                r.caption("Modelled effect: " + a["effect"] + ("   |   Sources: " + ", ".join(f"[{n}]" for n in a["src"]) if a["src"] else ""))
        m, s = st.columns(2)
        with m:
            st.subheader("Monitor during the mission")
            if d["monitoring"]: wrap_table(pd.DataFrame(d["monitoring"]).rename(columns={"item": "What", "when": "When", "reason": "Why"}))
        with s:
            st.subheader("See a doctor if")
            for x in d["see_doctor"]: st.markdown(f"- {x}")
        if d["limits"]: st.caption("Limits of this assessment: " + d["limits"])
        if d["sources"]:
            with st.expander("Sources"):
                for n, nm in d["sources"]: st.markdown(f"{n}. {nm}")
        if rec["source"] == "ai": st.caption("Drafted by AI from the computed results and a fixed evidence list; general guidance, not medical advice.")
        elif rec["error"] and "No Gemini key" not in rec["error"]:
            with st.expander("Why standard guidance is shown"): st.caption(rec["error"])

    with tab4:
        st.subheader("Interventions ranked by modelled benefit")
        iv = out["iv"]
        if iv.empty:
            st.write("No intervention gives a meaningful modelled gain for this profile.")
        else:
            t = iv.rename(columns={"intervention": "Intervention", "d_expected_conditions": "Fewer expected conditions"}).copy()
            t["Lower serious-event probability (pp)"] = (iv["d_p_serious"]*100).round(3)
            wrap_table(t[["Intervention", "Fewer expected conditions", "Lower serious-event probability (pp)"]].round(3),
                       right=("Fewer expected conditions", "Lower serious-event probability (pp)"))
        st.caption("Effect sizes are assumptions of this project, not study results.")

    st.download_button("Download report (Markdown)", build_report(out), file_name="candidate_assessment.md", mime="text/markdown")
    st.caption("General guidance only, not medical advice. Sources: NASA OCHMO technical briefs and standards, NASA renal stone model, Trudel et al. 2022, SANS reviews.")