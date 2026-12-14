"""
Layers 4-6: screening tiers, mission-risk Monte Carlo, intervention what-if.

Mission risk = published spaceflight rates (L0, see PARAMS) x candidate-specific modifiers.
It is a literature-anchored SIMULATION, not a model trained on astronaut outcomes (none are public).
Uncertainty: K draws of the uncertain parameters (probabilistic sensitivity analysis). For each draw we
compute every candidate's event probability analytically; the mean over draws is the reported risk and the
5th-95th percentile is the uncertainty range. Person-level modifiers marked [A] are ASSUMPTIONS.
"""
import numpy as np, pandas as pd
from scipy.stats import norm

SCENARIOS = {"Short LEO (7 days)": 7, "ISS-type (180 days)": 180, "Long (365 days)": 365}

# ---- L0: parameter table: name -> (description, value/dist, source) --------------------------
PARAMS = [
 ("Space motion sickness, any severity", "Beta(mean 0.55, range ~0.40-0.70)",
  "~40% (shuttle STS-1..94 data mining, NASA NTRS 20110020471); ~70% (NASA NTRS 20040089364)"),
 ("Motion-sickness history odds ratio", "LogNormal(ln 1.5, 0.25) [A]", "Assumption; direction plausible, size not sourced"),
 ("In-flight back pain", "Beta(mean 0.53, sd 0.06)", "53% of US astronauts, retrospective review (NASA NTRS 20090019566)"),
 ("Back-pain history odds ratio", "LogNormal(ln 1.6, 0.25) [A]", "Assumption"),
 ("Hip BMD loss without countermeasure", "Normal(1.2 %/month, sd 0.25)",
  "~1-1.5 %/month in long-duration crew (Lang et al. 2004, from memory - verify before citing)"),
 ("Exercise-countermeasure efficacy", "Beta(mean 0.6, sd 0.1) [A]",
  "Assumption. NASA only requires hip/spine >=95% and femoral neck >=90% of pre-flight BMD (OCHMO TB-030)"),
 ("1 T-score unit", "= 12% of BMD [A]", "Approximation (SD of young-adult BMD ~ 12% of mean)"),
 ("Vitamin D <20 / 20-34 ng/mL bone-loss multiplier", "x1.15 / x1.07 [A]", "Assumption; NASA treats vit D <35 as needing repletion (OCHMO TB-030)"),
 ("Kidney-stone event, 6-month ISS mission", "Uniform(0.07%, 0.18%)",
  "NASA renal stone model, Goodenow-Gavrilov et al. (NTRS 20170004709), Table 5"),
 ("Urinary calcium rise in flight", "LogNormal(ln 1.28, 0.15); person sd 0.25",
  "Shuttle urine Ca 183 -> 234 mg/d post-flight, hypercalciuria 20.8% -> 38.9% (same source)"),
 ("Stone modifiers: urine <1.5 L/d / hypercalciuria / high uric acid / prior stone", "OR 1.8 / 1.6 / 1.3 / 3.0 [A]",
  "Assumption; risk <1.5 L/d and target 2.5-3 L/d from the NASA model (same source)"),
 ("Optic disc oedema (SANS), 6 months", "Beta(mean 0.15, sd 0.04)",
  "~15% clinically significant ODE after long-duration flight (review, Tarver personal comm., PMC7005826); 0/12 after short missions"),
 ("SANS time course", "1-exp(-d/90), scaled to 1 at 180 d, capped 1.4 [A]", "Assumption"),
 ("Hb fall after 6 months", "Mean Normal(8.8%, sd 1.0); person sd 4%", "Trudel et al. 2022 Nat Med: Hb -8.8%, 5/13 anaemic at +4 days (PMC8799460)"),
 ("Anaemia time course", "1-exp(-d/40), scaled to 1 at 167 d, capped 1.3 [A]", "Hemolysis +54% by ~day 5 (same source); curve is an assumption"),
 ("Anaemia threshold", "Hb <13 (men), <12 (women) g/dL", "WHO adult cut-offs"),
 ("Spaceflight cardiovascular stress multiplier", "LogNormal(ln 1.5, 0.4) [A]", "Assumption: no quantified population rate"),
 ("Baseline 10-year CVD risk", "From trained model (Layer 3)", "This project"),
]

# ---- screening (illustrative thresholds; configurable) ---------------------------------------
def screening(df, pred):
    """df: recorded profile; pred: baseline predictions. Returns DataFrame of flags and tier."""
    f = pd.DataFrame(index=df.index)
    male = (df.sex == "M")
    fpg, a1c = df.fpg, df.hba1c
    f["hard_diabetes"] = (fpg >= 126) | (a1c >= 6.5)
    f["hard_htn2"] = (df.sbp >= 160) | (df.dbp >= 100)
    f["hard_osteoporosis"] = df.hip_t <= -2.5                      # NASA selection T-score limit (OCHMO TB-030)
    f["hard_anaemia_severe"] = df.hb < np.where(male, 10.0, 9.0)
    f["hard_bmi"] = df.bmi >= 35
    f["hard_cvd"] = pred.cvd_risk10 >= 0.075
    f["opt_prediabetes"] = (fpg >= 100) & (fpg < 126)
    f["opt_bp"] = ((df.sbp >= 140) | (df.dbp >= 90)) & ~f.hard_htn2           # stage-1 hypertension range
    abd = df.waist_cm >= np.where(male, 90, 80)
    f["opt_weight"] = ((df.bmi >= 27.5) | ((df.bmi >= 25) & abd)) & ~f.hard_bmi
    f["opt_lipids"] = (df.ldl >= 160) | (df.tg >= 250)
    f["opt_vitd"] = df.vitd < 20
    f["opt_anaemia"] = (df.hb < np.where(male, 13.0, 12.0)) & ~f.hard_anaemia_severe
    f["opt_bone"] = (df.hip_t <= -1.0) & ~f.hard_osteoporosis
    f["opt_uric"] = df.uric_acid > np.where(male, 7.0, 6.0)
    f["opt_fluid"] = df.urine_vol_l < 1.5
    f["opt_hypercalciuria"] = df.urine_ca_mg > np.where(male, 300, 250)
    f["opt_bp_treated"] = df.htn_treated == 1                      # pool eligibility already excludes treated hypertension
    f["opt_underweight"] = df.bmi < 18.5                          # pool eligibility is BMI 18.5-32
    hard = [c for c in f if c.startswith("hard_")]; opt = [c for c in f if c.startswith("opt_")]
    major = ["opt_prediabetes", "opt_bp", "opt_weight", "opt_lipids", "opt_bone", "opt_bp_treated"]   # cardiometabolic / skeletal
    f["n_hard"] = f[hard].sum(axis=1); f["n_opt"] = f[opt].sum(axis=1); f["n_major"] = f[major].sum(axis=1)
    return f

def tier(f, risk, thr):
    t = np.where(f.n_hard > 0, "Not suitable (screening)",
        np.where(f.n_major > 0, "Optimise first",
        np.where((f.n_opt > 0) | (risk["p_bone_t1"] > thr["bone"]) | (risk["p_hypercalciuria"] > thr["hypercalciuria"]), "Conditional", "Fit")))
    return pd.Series(t, index=f.index)

THR = {"hypercalciuria": .45, "bone": .12}   # illustrative mission-risk limits for 'Conditional'

# ---- L5: mission risk Monte Carlo -------------------------------------------------------------
def lognorm(r, mean_ln, sd, K): return np.exp(r.normal(mean_ln, sd, K))
def beta_ms(r, m, sd, K):
    k = m*(1-m)/sd**2 - 1; return r.beta(m*k, (1-m)*k, K)

def draw_params(K, seed=0):
    r = np.random.default_rng(seed)
    return dict(
        sms=beta_ms(r, .55, .08, K), sms_or=lognorm(r, np.log(1.5), .25, K),
        bp=beta_ms(r, .53, .06, K), bp_or=lognorm(r, np.log(1.6), .25, K),
        bone_rate=np.clip(r.normal(1.2, .25, K), .4, None), eff=np.clip(beta_ms(r, .6, .10, K), .2, .95),
        stone6=r.uniform(.0007, .0018, K), ca_ratio=lognorm(r, np.log(1.28), .15, K),
        or_vol=lognorm(r, np.log(1.8), .3, K), or_ca=lognorm(r, np.log(1.6), .3, K),
        or_ua=lognorm(r, np.log(1.3), .2, K), or_hx=lognorm(r, np.log(3.0), .3, K),
        ode=np.clip(beta_ms(r, .15, .04, K), .02, .5),
        hb_drop=np.clip(r.normal(8.8, 1.0, K), 5, 13), stress=lognorm(r, np.log(1.5), .4, K))

def lg(p): return np.log(p/(1-p))
def sg(x): return 1/(1+np.exp(-x))

def mission_risk(df, cvd10, days, th, keep_draws=False, extra=False):
    """df: profile (needs columns used below); cvd10: baseline 10-yr CVD risk array; th: params from draw_params.
    Returns dict risk -> (mean, p05, p95) arrays, optionally the raw K x N arrays."""
    N = len(df); K = len(th["sms"]); mo = days/30.4
    male = (df.sex == "M").values
    msh = df.motion_sickness_hx.values; lbp = df.back_pain_hx.values; hx = df.kidney_stone_hx.values
    mv = df.vitd.median(); mh = df.hip_t.median()
    vit = df.vitd.fillna(17.0 if np.isnan(mv) else mv).values; hip = df.hip_t.fillna(-0.5 if np.isnan(mh) else mh).values
    hb = np.where(df.hb.isna(), np.where(male, 13.9, 12.0), df.hb)
    uv = df.urine_vol_l.fillna(1.7).values; uca = df.urine_ca_mg.fillna(172).values
    ua = np.where(df.uric_acid.isna(), np.where(male, 5.8, 4.4), df.uric_acid)
    out = {}
    # centred on the assumed population prevalence of the history flag (0.20 motion sickness, 0.22 back pain),
    # so the average candidate gets the published rate and a flag moves the risk up or down
    out["p_sms"] = sg(lg(th["sms"])[:, None] + np.log(th["sms_or"])[:, None]*(msh[None, :]-0.20))
    out["p_backpain"] = sg(lg(th["bp"])[:, None] + np.log(th["bp_or"])[:, None]*(lbp[None, :]-0.22))
    # bone: loss over mission in % of BMD; probability that hip T-score ends <= -1.0
    vmul = np.where(vit < 20, 1.15, np.where(vit < 35, 1.07, 1.0))
    net_rate = th["bone_rate"][:, None]*(1-th["eff"][:, None])*vmul[None, :]          # % per month
    loss_pct = net_rate*mo
    dT = loss_pct/12.0
    out["bone_loss_pct"] = loss_pct
    s_final = np.sqrt((.35*dT)**2 + .2**2)                                                # person spread + baseline DXA error
    out["p_bone_t1"] = np.clip(norm.cdf((-1.0 - (hip[None, :] - dT))/s_final)
                               - norm.cdf((-1.0 - hip[None, :])/.2), 0, 1)                  # extra P(hip T falls to <= -1.0)
    # absolute probability that hip T is <= -1.0 at landing (includes people already below -1.0); used by the app only
    out["p_bone_abs"] = np.clip(norm.cdf((-1.0 - (hip[None, :] - dT))/s_final), 0, 1)
    # hypercalciuria in flight
    ramp = min(1.0, days/10)
    ratio = 1 + (th["ca_ratio"][:, None]-1)*ramp
    thr_ca = np.where(male, 300, 250)
    out["p_hypercalciuria"] = 1 - norm.cdf((np.log(thr_ca)[None, :] - np.log(uca)[None, :] - np.log(ratio))/.25)
    # stone event
    lam = -np.log(1-th["stone6"])/6.0
    mult = (np.exp(np.log(th["or_vol"])[:, None]*(uv < 1.5)[None, :]) * np.exp(np.log(th["or_ca"])[:, None]*(uca > thr_ca)[None, :])
            * np.exp(np.log(th["or_ua"])[:, None]*(ua > np.where(male, 7, 6))[None, :]) * np.exp(np.log(th["or_hx"])[:, None]*hx[None, :]))
    out["p_stone"] = 1 - np.exp(-lam[:, None]*mult*mo)
    # SANS
    f = min(1.4, (1-np.exp(-days/90))/(1-np.exp(-2.0)))
    out["p_sans"] = np.repeat((th["ode"]*f)[:, None], N, axis=1)
    # anaemia
    g = min(1.3, (1-np.exp(-days/40))/(1-np.exp(-167/40)))
    drop = th["hb_drop"][:, None]*g/100.0
    thr_hb = np.where(male, 13.0, 12.0)
    post = hb[None, :]*(1-drop)
    sd_hb = np.sqrt((hb[None, :]*.04*g)**2 + .3**2)
    out["p_anaemia"] = norm.cdf((thr_hb[None, :]-post)/sd_hb)
    # cardiometabolic event during mission
    haz = -np.log(1-np.clip(cvd10, 1e-6, .99))/10.0
    out["p_cardiac"] = 1 - np.exp(-haz[None, :]*th["stress"][:, None]*days/365.0)
    names = ["p_sms", "p_backpain", "p_bone_t1", "p_hypercalciuria", "p_stone", "p_sans", "p_anaemia", "p_cardiac"]
    res = {}
    for k in names:
        a = out[k]; res[k] = a.mean(0); res[k+"_lo"] = np.percentile(a, 5, axis=0); res[k+"_hi"] = np.percentile(a, 95, axis=0)
    res["bone_loss_pct"] = out["bone_loss_pct"].mean(0)
    if extra:
        a = out["p_bone_abs"]; res["p_bone_abs"] = a.mean(0); res["p_bone_abs_lo"] = np.percentile(a, 5, axis=0); res["p_bone_abs_hi"] = np.percentile(a, 95, axis=0)
        ea = sum(out[k] for k in ["p_sms", "p_backpain", "p_bone_abs", "p_hypercalciuria", "p_sans", "p_anaemia"])
        res["exp_conditions_abs"] = ea.mean(0); res["exp_conditions_abs_lo"] = np.percentile(ea, 5, axis=0); res["exp_conditions_abs_hi"] = np.percentile(ea, 95, axis=0)
    # expected number of mission-relevant conditions (stone/cardiac excluded: counted separately as 'serious')
    exp_cond = sum(out[k] for k in ["p_sms", "p_backpain", "p_bone_t1", "p_hypercalciuria", "p_sans", "p_anaemia"])
    res["exp_conditions"] = exp_cond.mean(0); res["exp_conditions_lo"] = np.percentile(exp_cond, 5, axis=0)
    res["exp_conditions_hi"] = np.percentile(exp_cond, 95, axis=0)
    ser = 1 - (1-out["p_stone"])*(1-out["p_cardiac"])
    res["p_serious"] = ser.mean(0)
    return (res, out) if keep_draws else res

# ---- L6: interventions (counterfactual profile edits; effect sizes are ASSUMPTIONS) -----------
def apply_intervention(df, name):
    d = df.copy()
    if name == "Vitamin D repletion (to >=35 ng/mL)":
        low = d.vitd.fillna(15) < 35; d.loc[low, "vitd"] = 38.0              # NASA repletion protocol target (OCHMO TB-030)
    elif name == "Hydration target (2.5 L urine/day)":
        low = d.urine_vol_l.fillna(1.7) < 2.0; d.loc[low, "urine_vol_l"] = 2.5  # NASA model target 2.5-3 L/day
    elif name == "Iron / anaemia correction (+1.0 g/dL if low)":
        low = d.hb < np.where(d.sex == "M", 13.0, 12.0); d.loc[low, "hb"] = d.loc[low, "hb"] + 1.0
    elif name == "Weight and fitness programme (BMI -2, waist -5 cm, SBP -4)":
        over = d.bmi >= 24; d.loc[over, "bmi"] -= 2.0; d.loc[over, "waist_cm"] -= 5.0; d.loc[over, "sbp"] -= 4.0
        d["fpg"] = d.fpg - np.where(over, 3.0, 0.0)
    elif name == "Bone-loading resistance training (+0.3 T-score)":
        mh = d.hip_t.median(); d["hip_t"] = d.hip_t.fillna(-0.5 if np.isnan(mh) else mh) + 0.3
    elif name == "Lower sodium / protein diet (urine Ca -10%, uric acid -0.5)":
        d["urine_ca_mg"] = d.urine_ca_mg*.9; d["uric_acid"] = d.uric_acid-.5
    return d

INTERVENTIONS = ["Vitamin D repletion (to >=35 ng/mL)", "Hydration target (2.5 L urine/day)",
                 "Iron / anaemia correction (+1.0 g/dL if low)", "Weight and fitness programme (BMI -2, waist -5 cm, SBP -4)",
                 "Bone-loading resistance training (+0.3 T-score)", "Lower sodium / protein diet (urine Ca -10%, uric acid -0.5)"]