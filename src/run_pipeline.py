"""Run layers 4-7 on the candidate pool: tiers, mission risks (3 scenarios), interventions, sensitivity, plausibility."""
import json, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from mission_engine import *

D = os.path.join(os.path.dirname(__file__), "..", "data"); O = os.path.join(os.path.dirname(__file__), "..", "outputs")
cand = pd.read_csv(f"{D}/astronaut_candidate_pool_synthetic.csv")
pred = pd.read_csv(f"{O}/candidate_baseline_predictions.csv")
cvd_model, cvd_feats = pickle.load(open(f"{O}/cvd_model.pkl", "rb"))
K = 200; TH = draw_params(K, seed=11)
ISS = "ISS-type (180 days)"

def design(df):
    X = df.copy(); X["sex_M"] = (X.sex == "M").astype(int)
    for z in ["North", "South", "East", "West", "Central", "North-East"]: X[f"zone_{z}"] = (X.zone == z).astype(int)
    return X

def run(df, cvd10, days, th=TH, chunk=3000):
    parts = []
    for i in range(0, len(df), chunk):
        r = mission_risk(df.iloc[i:i+chunk].reset_index(drop=True), cvd10[i:i+chunk], days, th)
        parts.append(pd.DataFrame(r))
    return pd.concat(parts, ignore_index=True)

# ---- mission risks per scenario + tiers --------------------------------------------------------
flags = screening(cand, pred)
res = {}
for name, d in SCENARIOS.items():
    res[name] = run(cand, pred.cvd_risk10.values, d)
tiers = {name: tier(flags, res[name], THR) for name in SCENARIOS}
out = cand[["id", "state", "zone", "sex", "age", "background", "urban"]].copy()
for name in SCENARIOS:
    tag = {"Short LEO (7 days)": "short", "ISS-type (180 days)": "iss", "Long (365 days)": "long"}[name]
    r = res[name]
    for c in r.columns: out[f"{tag}_{c}"] = r[c].round(4)
    out[f"tier_{tag}"] = tiers[name]
out["cvd_risk10"] = pred.cvd_risk10.round(4); out["n_hard_flags"] = flags.n_hard; out["n_major_flags"] = flags.n_major; out["n_flags"] = flags.n_opt
out = pd.concat([out, flags.drop(columns=["n_hard", "n_opt", "n_major"]).astype(int)], axis=1)
out.to_csv(f"{O}/candidate_screening_and_mission_risk.csv", index=False)

# ---- interventions (ISS-type mission) -----------------------------------------------------------
base = res[ISS]; irows = []; per_cand = {}
rank = {"Not suitable (screening)": 0, "Optimise first": 1, "Conditional": 2, "Fit": 3}
for iv in INTERVENTIONS:
    d2 = apply_intervention(cand, iv)
    cols = ["vitd", "urine_vol_l", "hb", "bmi", "waist_cm", "sbp", "fpg", "hip_t", "urine_ca_mg", "uric_acid"]
    aff = ((d2[cols].fillna(-1) != cand[cols].fillna(-1)).any(axis=1)).values
    cvd2 = cvd_model.predict_proba(design(d2)[cvd_feats])[:, 1] if "Weight" in iv else pred.cvd_risk10.values
    r2 = run(d2, cvd2, SCENARIOS[ISS])
    f2 = screening(d2, pd.DataFrame({"cvd_risk10": cvd2})); t2 = tier(f2, r2, THR)
    delta = (base.exp_conditions - r2.exp_conditions); per_cand[iv] = delta.values
    ser_rel = ((base.p_serious - r2.p_serious)/base.p_serious.clip(lower=1e-9))[aff].mean()*100 if aff.any() else 0
    better = (t2.map(rank) > tiers[ISS].map(rank))
    irows.append(dict(intervention=iv, n_affected=int(aff.sum()), pct_pool_affected=round(aff.mean()*100, 1),
        reduction_expected_conditions_affected=round(float(delta[aff].mean()), 3) if aff.any() else 0,
        reduction_p_bone_affected=round(float((base.p_bone_t1 - r2.p_bone_t1)[aff].mean()), 3) if aff.any() else 0,
        reduction_p_anaemia_affected=round(float((base.p_anaemia - r2.p_anaemia)[aff].mean()), 3) if aff.any() else 0,
        reduction_p_hypercalciuria_affected=round(float((base.p_hypercalciuria - r2.p_hypercalciuria)[aff].mean()), 3) if aff.any() else 0,
        rel_reduction_serious_event_pct_affected=round(float(ser_rel), 1),
        pct_affected_moving_to_better_tier=round(float(better[aff].mean()*100), 1) if aff.any() else 0))
pd.DataFrame(irows).to_csv(f"{O}/intervention_effects_iss.csv", index=False)
pd.DataFrame(per_cand, index=cand.id).round(4).to_csv(f"{O}/intervention_effect_per_candidate_iss.csv")

# ---- sensitivity (one-at-a-time, ISS-type, pool mean) -----------------------------------------
big = draw_params(4000, seed=5)
med = {k: float(np.median(v)) for k, v in big.items()}
def pool_mean(th1):
    sub = cand.sample(3000, random_state=0).reset_index(drop=True)
    th = {k: np.array([v]) for k, v in th1.items()}
    r = mission_risk(sub, pred.cvd_risk10.values[sub.index.values] if False else pred.set_index("id").loc[sub.id].cvd_risk10.values, SCENARIOS[ISS], th)
    return {k: float(np.mean(r[k])) for k in ["exp_conditions", "p_bone_t1", "p_hypercalciuria", "p_stone", "p_anaemia", "p_sans"]}
base_m = pool_mean(med); srows = []
for k in big:
    lo, hi = np.percentile(big[k], 5), np.percentile(big[k], 95)
    for lab, v in [("low (p5)", lo), ("high (p95)", hi)]:
        t = dict(med); t[k] = v; m = pool_mean(t)
        srows.append(dict(parameter=k, setting=lab, **{f"d_{a}": round(m[a]-base_m[a], 5) for a in m}))
pd.DataFrame(srows).to_csv(f"{O}/sensitivity_iss.csv", index=False)

# ---- plausibility check against published figures ----------------------------------------------
pl = [("Space motion sickness (any scenario)", "40-70%", f"{res[ISS].p_sms.mean()*100:.0f}%"),
      ("In-flight back pain", "~53%", f"{res[ISS].p_backpain.mean()*100:.0f}%"),
      ("Optic disc oedema, 6 months", "~15%", f"{res[ISS].p_sans.mean()*100:.0f}%"),
      ("Optic disc oedema, 7 days", "~0% (0/12 short missions)", f"{res['Short LEO (7 days)'].p_sans.mean()*100:.1f}%"),
      ("Stone event, 6 months (average candidate)", "0.07-0.18%", f"{res[ISS].p_stone.mean()*100:.2f}% (higher: our pool has more risk factors than the NASA average)"),
      ("Hb fall at 6 months (mean)", "8.8%", "8.8% by construction (input)"),
      ("Hip BMD loss at 6 months, with countermeasure", "NASA requires <=5%", f"{res[ISS].bone_loss_pct.mean():.1f}% (assumed countermeasure efficacy)"),
      ("Hypercalciuria baseline vs in-flight", "20.8% -> 38.9% (shuttle, post-flight)", f"{res['Short LEO (7 days)'].p_hypercalciuria.mean()*100:.0f}% (7 d) -> {res[ISS].p_hypercalciuria.mean()*100:.0f}% (180 d)")]
pd.DataFrame(pl, columns=["quantity", "published", "model"]).to_csv(f"{O}/plausibility_check.csv", index=False)

# ---- summary ----
summ = {"tiers": {n: tiers[n].value_counts().to_dict() for n in SCENARIOS}, "n": len(cand)}
json.dump(summ, open(f"{O}/summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1)); print(pd.DataFrame(irows).to_string(index=False)); print(pd.DataFrame(pl, columns=["q", "pub", "model"]).to_string(index=False))
sd = pd.DataFrame(srows); sd["abs"] = sd["d_exp_conditions"].abs()
print(sd.sort_values("abs", ascending=False).head(10)[["parameter", "setting", "d_exp_conditions", "d_p_bone_t1", "d_p_anaemia"]].to_string(index=False))
print(flags.drop(columns=["n_hard", "n_opt", "n_major"]).mean().round(3).to_string())
