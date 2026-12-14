"""Plain-text (Markdown) report for download from the app."""
import datetime
import pandas as pd
from app_core import RISKS


def build_report(out):
    R, rec, days, prof = out["R"], out["rec"], out["days"], out["p"]
    d = rec["data"]; risk = R["risk"]; bl = R["baseline"]
    L = ["# Astronaut candidate health risk assessment", "",
         f"Generated {datetime.date.today().isoformat()} | Synthetic-data research prototype, not a medical or selection tool.", "",
         f"**Candidate:** {prof['sex']}, {prof['age']} years, {prof['state']} | BMI {R['bmi']:.1f}",
         f"**Mission length:** {days} days", f"**Screening tier (illustrative):** {out['tier_label']}", ""]
    if R["missing"]: L += [f"Not measured: {', '.join(R['missing'])}.", ""]
    L += ["## Baseline health risk", "",
          f"- 10-year CVD event risk: {bl.cvd_risk10*100:.1f}%", f"- Metabolic syndrome (estimate): {bl.p_mets*100:.0f}%",
          f"- Undiagnosed diabetes (estimate): {bl.p_dm*100:.0f}%", f"- Hypertension (estimate): {bl.p_htn*100:.0f}%", "",
          "## Mission risks (mean, 5th-95th percentile)", "", "| Risk | Mean % | 5th % | 95th % |", "| --- | --- | --- | --- |"]
    for k, nm in RISKS:
        L.append(f"| {nm} | {risk[k]*100:.1f} | {risk[k+'_lo']*100:.1f} | {risk[k+'_hi']*100:.1f} |")
    L += ["", f"Chance of a serious event (stone or cardiac): {risk['p_serious']*100:.2f}%", "", "## Recommendations", ""]
    if d["summary"]: L += [d["summary"], ""]
    if d["incomplete"]: L += [f"*{d['incomplete']}*", ""]
    if d["actions"]:
        L += ["### Priority actions", ""]
        for a in d["actions"]:
            s = (" [" + ", ".join(map(str, a["src"])) + "]") if a["src"] else ""
            L += [f"{a['n']}. **{a['area']}** - {a['finding']}. {a['action']} Modelled effect: {a['effect']}.{s}"]
        L += [""]
    if d["monitoring"]:
        L += ["### Monitor during the mission", ""] + [f"- **{m['item']}** ({m['when']}): {m['reason']}" for m in d["monitoring"]] + [""]
    if d["see_doctor"]:
        L += ["### See a doctor if", ""] + [f"- {x}" for x in d["see_doctor"]] + [""]
    if d["limits"]: L += ["### Limits of this assessment", "", d["limits"], ""]
    iv = out["iv"]
    if len(iv):
        L += ["## Interventions ranked by modelled benefit (effect sizes are assumptions)", "", "| Intervention | Fewer expected conditions | Lower serious-event probability |", "| --- | --- | --- |"]
        for r in iv.itertuples(): L.append(f"| {r.intervention} | {r.d_expected_conditions:.3f} | {r.d_p_serious*100:.3f} pp |")
        L.append("")
    if d["sources"]: L += ["## Sources", ""] + [f"{n}. {nm}" for n, nm in d["sources"]] + [""]
    L += ["General guidance only, not medical advice."]
    return "\n".join(L)