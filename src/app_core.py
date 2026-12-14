"""Back-end for the Streamlit app: train baseline models once, then assess one candidate for one mission."""
import os, warnings
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from mission_engine import (SCENARIOS, THR, INTERVENTIONS, screening, tier, mission_risk, draw_params, apply_intervention)
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
POP_CSV = os.path.join(HERE, "..", "data", "indian_adult_population_synthetic.csv")
ZONES = ["North", "South", "East", "West", "Central", "North-East"]
STATES = {"Andhra Pradesh": "South", "Assam": "North-East", "Bihar": "East", "Chandigarh": "North", "Chhattisgarh": "Central",
          "Delhi": "North", "Goa": "West", "Gujarat": "West", "Haryana": "North", "Himachal Pradesh": "North",
          "Jammu & Kashmir": "North", "Jharkhand": "East", "Karnataka": "South", "Kerala": "South", "Madhya Pradesh": "Central",
          "Maharashtra": "West", "Manipur": "North-East", "Meghalaya": "North-East", "Odisha": "East", "Punjab": "North",
          "Rajasthan": "North", "Tamil Nadu": "South", "Telangana": "South", "Tripura": "North-East",
          "Uttar Pradesh": "North", "Uttarakhand": "North", "West Bengal": "East"}
BASE = ["age", "sex_M", "urban", "activity", "tobacco", "alcohol", "vegetarian", "family_hx_cvd", "bmi", "rest_hr", "vo2max",
        "uric_acid", "hb", "vitd", "egfr"] + [f"zone_{z}" for z in ZONES]
TASKS = {"p_mets": ("lbl_mets", BASE + ["ldl"]),
         "p_dm": ("lbl_dm", BASE + ["waist_cm", "sbp", "dbp", "ldl", "hdl", "tg"]),
         "p_htn": ("lbl_htn", BASE + ["waist_cm", "fpg", "ldl", "hdl", "tg"]),
         "cvd_risk10": ("lbl_cvd10", BASE + ["waist_cm", "sbp", "dbp", "fpg", "ldl", "hdl", "tg", "htn_treated"])}


def design(df):
    X = df.copy(); X["sex_M"] = (X.sex == "M").astype(int)
    for z in ZONES: X[f"zone_{z}"] = (X.zone == z).astype(int)
    return X


def train_models():
    """Train the four baseline models on the synthetic adult population (about 10-20 seconds)."""
    pop = design(pd.read_csv(POP_CSV)); models = {}
    for key, (lab, feats) in TASKS.items():
        m = CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=4, learning_rate=.06, max_iter=250,
                                   min_samples_leaf=40, l2_regularization=1.0, random_state=0), method="isotonic", cv=3)
        m.fit(pop[feats], pop[lab]); models[key] = (m, feats)
    return models


def egfr_ckdepi2021(creat, age, male):
    k = .9 if male else .7; a = -.302 if male else -.241
    return 142*min(creat/k, 1)**a*max(creat/k, 1)**-1.2*.9938**age*(1 if male else 1.012)


def profile_frame(p):
    """p: dict from the form. Unknown optional values should be None -> NaN."""
    nan = lambda k: np.nan if p.get(k) is None else p[k]
    male = p["sex"] == "M"
    bmi = p["weight_kg"]/(p["height_cm"]/100)**2
    egfr = egfr_ckdepi2021(p["creatinine"], p["age"], male) if p.get("creatinine") else np.nan
    row = dict(id="USER", state=p["state"], zone=STATES[p["state"]], urban=int(p["urban"]), sex=p["sex"], age=p["age"],
               background=p.get("background", "Other"), tobacco=int(p["tobacco"]), alcohol=int(p["alcohol"]),
               vegetarian=int(p["vegetarian"]), activity=int(p["activity"]), family_hx_cvd=int(p["family_hx_cvd"]),
               motion_sickness_hx=int(p["motion_sickness_hx"]), back_pain_hx=int(p["back_pain_hx"]),
               kidney_stone_hx=int(p["kidney_stone_hx"]), height_cm=p["height_cm"], weight_kg=p["weight_kg"], bmi=bmi,
               waist_cm=p["waist_cm"], sbp=p["sbp"], dbp=p["dbp"], htn_treated=int(p.get("htn_treated", 0)),
               fpg=nan("fpg"), hba1c=nan("hba1c"), ldl=nan("ldl"), hdl=nan("hdl"), tg=nan("tg"), hb=nan("hb"), vitd=nan("vitd"),
               uric_acid=nan("uric_acid"), egfr=egfr, rest_hr=nan("rest_hr"), vo2max=nan("vo2max"),
               urine_vol_l=nan("urine_vol_l"), urine_ca_mg=nan("urine_ca_mg"), hip_t=nan("hip_t"))
    return pd.DataFrame([row])


ADVICE = {  # flag -> (label, plain advice). General guidance only; not medical advice.
 "hard_diabetes": ("Diabetes-range glucose", "Fasting glucose >= 126 mg/dL or HbA1c >= 6.5%: needs medical confirmation and treatment; not suitable at screening under the illustrative criteria."),
 "hard_htn2": ("Stage-2 range blood pressure", "BP >= 160/100: needs medical assessment and control before any further consideration."),
 "hard_osteoporosis": ("Very low bone density", "Hip T-score <= -2.5 is the NASA selection limit for bone density."),
 "hard_anaemia_severe": ("Severe anaemia", "Hb < 10 (men) / < 9 (women) g/dL: investigate the cause and treat first."),
 "hard_bmi": ("BMI >= 35", "Weight reduction needed before screening."),
 "hard_cvd": ("High 10-year cardiovascular risk", "Model-estimated 10-year risk >= 7.5%: clinical cardiology work-up recommended."),
 "opt_prediabetes": ("Borderline glucose", "Fasting glucose 100-125 mg/dL: reduce refined carbohydrates, lose weight if overweight, exercise 150+ min/week; recheck in 3 months."),
 "opt_bp": ("Raised blood pressure", "BP >= 140/90: cut salt, lose weight, exercise; confirm with repeated readings and medical review."),
 "opt_weight": ("Excess weight", "Asian cut-offs: BMI >= 25 with a large waist, or BMI >= 27.5. Structured diet plus exercise; the model assumes BMI -2 and waist -5 cm."),
 "opt_lipids": ("High LDL or triglycerides", "LDL >= 160 or TG >= 250 mg/dL: dietary changes, exercise, and medical review."),
 "opt_vitd": ("Low vitamin D", "Below 20 ng/mL: NASA's protocol is 50,000 IU weekly (or 5,000 IU daily) for 6-9 weeks, then maintenance, with a recheck in 3 months; target 35-90 ng/mL. Confirm dosing with a doctor."),
 "opt_anaemia": ("Low haemoglobin", "Below WHO cut-off (13 men / 12 women g/dL): check iron stores and treat the cause (diet, iron supplements as advised)."),
 "opt_bone": ("Low-normal bone density", "Hip T-score <= -1.0: weight-bearing and resistance training, adequate calcium and vitamin D."),
 "opt_uric": ("High uric acid", "Raised uric acid adds to kidney-stone risk: more fluids, less red meat and alcohol."),
 "opt_fluid": ("Low urine volume", "Below 1.5 L/day raises stone risk; NASA's model target is 2.5-3 L/day."),
 "opt_bp_treated": ("On blood-pressure medication", "Treated hypertension is outside the pool's illustrative eligibility rules: the underlying condition needs medical review and stable control before further consideration."),
 "opt_underweight": ("Low BMI", "BMI below 18.5: check nutrition and rule out medical causes before screening."),
 "opt_hypercalciuria": ("High urinary calcium", "Above 300 mg/day (men) / 250 (women): lower salt and animal protein, keep fluids high, medical review."),
}


def assess(models, p, days, draws=1000, seed=7):
    df = profile_frame(p)
    pred = pd.DataFrame({"id": ["USER"]})
    X = design(df)
    for key, (m, feats) in models.items(): pred[key] = m.predict_proba(X[feats])[:, 1]
    th = draw_params(draws, seed)
    risk = mission_risk(df, pred.cvd_risk10.values, days, th, extra=True)
    risk_df = pd.DataFrame(risk)
    fl = screening(df, pred)
    t = tier(fl, risk_df, THR).iloc[0]          # tier uses the same 'extra bone loss' measure as the pool run
    # the app reports the ABSOLUTE chance that hip T is <= -1.0 at landing (so a lower baseline T-score never looks safer)
    for suf in ["", "_lo", "_hi"]: risk_df["exp_conditions" + suf] = risk_df["exp_conditions_abs" + suf]
    flags = [c for c in fl.columns if c.startswith(("hard_", "opt_")) and bool(fl[c].iloc[0])]
    # intervention what-ifs for THIS mission length
    base = risk_df.iloc[0]; ivs = []
    for iv in INTERVENTIONS:
        d2 = apply_intervention(df, iv)
        cvd2 = pred.cvd_risk10.values
        if "Weight" in iv:
            cvd2 = models["cvd_risk10"][0].predict_proba(design(d2)[models["cvd_risk10"][1]])[:, 1]
            cvd2 = np.minimum(cvd2, pred.cvd_risk10.values)      # a lifestyle programme must not raise modelled risk (tree-model wiggle)
        r2 = pd.DataFrame(mission_risk(d2, cvd2, days, th, extra=True)).iloc[0]
        ivs.append(dict(intervention=iv, d_expected_conditions=float(base.exp_conditions - r2.exp_conditions_abs),
                        d_p_serious=float(base.p_serious - r2.p_serious), d_p_bone=float(base.p_bone_abs - r2.p_bone_abs),
                        d_p_anaemia=float(base.p_anaemia - r2.p_anaemia), d_p_hypercalciuria=float(base.p_hypercalciuria - r2.p_hypercalciuria)))
    iv_df = pd.DataFrame(ivs); iv_df["score"] = iv_df.d_expected_conditions + 40*iv_df.d_p_serious   # serious events weigh more
    iv_df = iv_df.sort_values("score", ascending=False)
    key = ['fpg', 'hba1c', 'ldl', 'hdl', 'tg', 'hb', 'vitd', 'uric_acid', 'urine_vol_l', 'urine_ca_mg', 'hip_t']
    missing = [k for k in key if bool(df[k].isna().iloc[0])]
    return dict(missing=missing, profile=df.iloc[0], baseline=pred.iloc[0], tier=t, flags=flags, risk=risk_df.iloc[0], interventions=iv_df, bmi=float(df.bmi.iloc[0]))


RISKS = [("p_sms", "Space motion sickness"), ("p_backpain", "Back pain in flight"), ("p_bone_abs", "Hip T-score <= -1.0 at landing"),
         ("p_hypercalciuria", "Urinary calcium above limit"), ("p_sans", "Optic disc oedema (SANS)"), ("p_anaemia", "Anaemia at landing"),
         ("p_stone", "Kidney-stone event"), ("p_cardiac", "Cardiac event")]


# ================= model accuracy =================================================================
TASK_NAMES = {"p_mets": "Metabolic syndrome", "p_dm": "Diabetes (undiagnosed)", "p_htn": "Hypertension", "cvd_risk10": "CVD event (10-yr)"}


def training_metrics(models):
    """In-sample (training) performance of the four baseline models on the synthetic training population."""
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
    pop = design(pd.read_csv(POP_CSV)); rows = []
    for key, (m, feats) in models.items():
        y = pop[TASKS[key][0]].values; p = m.predict_proba(pop[feats])[:, 1]; prev = float(y.mean())
        rows.append(dict(task=TASK_NAMES[key], n=len(y), prevalence=prev*100, accuracy=accuracy_score(y, p >= .5)*100,
                         majority=max(prev, 1-prev)*100, auroc=roc_auc_score(y, p), brier=brier_score_loss(y, p)))
    return pd.DataFrame(rows)


def heldout_metrics():
    """Gradient-boosting results on the six held-out states, as written by baseline_models.py (None if not run yet)."""
    path = os.path.join(HERE, "..", "outputs", "baseline_model_metrics.csv")
    if not os.path.isfile(path): return None
    m = pd.read_csv(path)
    return m[(m.model == "Gradient boosting") & (m.split == "held-out states")].reset_index(drop=True)


# ================= CSV batch assessment ===========================================================
REQUIRED = ["sex", "age", "state", "height_cm", "weight_kg", "waist_cm", "sbp", "dbp"]
FLAG_COLS = {"urban": 1, "tobacco": 0, "alcohol": 0, "vegetarian": 0, "family_hx_cvd": 0, "motion_sickness_hx": 0,
             "back_pain_hx": 0, "kidney_stone_hx": 0, "htn_treated": 0}          # column -> value used when blank
LAB_COLS = ["fpg", "hba1c", "ldl", "hdl", "tg", "hb", "vitd", "uric_acid", "creatinine", "urine_vol_l", "urine_ca_mg", "hip_t",
            "rest_hr", "vo2max"]
RANGES = dict(age=(20, 60), height_cm=(130, 210), weight_kg=(35, 160), waist_cm=(50, 150), sbp=(80, 220), dbp=(40, 140),
              rest_hr=(35, 130), vo2max=(15, 80), hip_t=(-4, 4), fpg=(50, 400), hba1c=(3.5, 15), ldl=(30, 300), hdl=(15, 120),
              tg=(30, 800), hb=(6, 20), vitd=(3, 100), uric_acid=(2, 12), creatinine=(.3, 3), urine_vol_l=(.3, 5),
              urine_ca_mg=(20, 600))                                                # same limits as the single-candidate form
BACKGROUNDS = ["Pilot/Military", "Engineer", "Medical", "Scientist", "Other"]
KEY_LABS = ['fpg', 'hba1c', 'ldl', 'hdl', 'tg', 'hb', 'vitd', 'uric_acid', 'urine_vol_l', 'urine_ca_mg', 'hip_t']   # as in assess()
_TRUE = {"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1, "t": 1, "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0, "f": 0}
_ACT = {"0": 0, "0.0": 0, "low": 0, "1": 1, "1.0": 1, "moderate": 1, "medium": 1, "2": 2, "2.0": 2, "high": 2}


def template_csv():
    """One example row with every supported column (blank an optional lab = 'not measured')."""
    cols = ["id"] + REQUIRED + ["background", "activity"] + list(FLAG_COLS) + LAB_COLS
    row = dict(id="C001", sex="M", age=30, state="Delhi", height_cm=172, weight_kg=68, waist_cm=82, sbp=118, dbp=76,
               background="Engineer", activity="High", urban=1, tobacco=0, alcohol=0, vegetarian=0, family_hx_cvd=0,
               motion_sickness_hx=0, back_pain_hx=0, kidney_stone_hx=0, htn_treated=0, fpg=90, hba1c=5.4, ldl=100, hdl=48,
               tg=110, hb=14.0, vitd=24, uric_acid=5.5, creatinine=0.9, urine_vol_l=1.8, urine_ca_mg=170, hip_t=0.0,
               rest_hr=64, vo2max=46)
    return pd.DataFrame([row])[cols].to_csv(index=False)


def egfr_vec(creat, age, male):
    k = np.where(male, .9, .7); a = np.where(male, -.302, -.241)
    return 142*np.minimum(creat/k, 1)**a*np.maximum(creat/k, 1)**-1.2*.9938**age*np.where(male, 1, 1.012)


def validate_upload(raw):
    """Check an uploaded CSV. Returns (clean, rejected, notes): clean = model-ready frame (same columns as profile_frame plus
    creatinine); rejected = DataFrame(csv_row, id, reason); notes = list of messages. Raises ValueError if required columns are absent."""
    raw = raw.copy(); raw.columns = [str(c).strip().lower() for c in raw.columns]
    absent = [c for c in REQUIRED if c not in raw.columns]
    if absent: raise ValueError("Missing required column(s): " + ", ".join(absent))
    n = len(raw); raw = raw.reset_index(drop=True); bad = [""] * n; notes = []

    def reject(mask, why):
        for i in np.where(np.asarray(mask, bool))[0]: bad[i] = (bad[i] + "; " if bad[i] else "") + why

    blank = lambda s: s.map(lambda x: "" if pd.isna(x) else str(x).strip())
    ids = blank(raw["id"]) if "id" in raw.columns else pd.Series([""]*n)
    ids = pd.Series([v if v else f"row{i+2}" for i, v in enumerate(ids)])        # row number as in a spreadsheet (header = row 1)
    dup = ids.duplicated(keep=False)
    if dup.any():
        ids = ids.where(~dup, ids + "_" + (ids.groupby(ids).cumcount()+1).astype(str)); notes.append("Duplicate ids were made unique by adding _1, _2, ...")
    sex = blank(raw["sex"]).str.upper().str[:1]; reject(~sex.isin(["M", "F"]), "sex must be M or F")
    lookup = {k.lower(): k for k in STATES}
    state = blank(raw["state"]).str.lower().map(lookup); reject(state.isna(), "unknown state / UT")
    num = {}
    for c in ["age", "height_cm", "weight_kg", "waist_cm", "sbp", "dbp"]:
        v = pd.to_numeric(raw[c], errors="coerce"); lo, hi = RANGES[c]
        reject(v.isna(), f"{c} missing or not a number"); reject(v.notna() & ((v < lo) | (v > hi)), f"{c} outside {lo}-{hi}"); num[c] = v
    flags = {}
    for c, default in FLAG_COLS.items():
        if c not in raw.columns: flags[c] = pd.Series([default]*n); continue
        t = blank(raw[c]).str.lower(); v = t.map(_TRUE)
        reject((t != "") & v.isna(), f"{c} must be 0/1 or yes/no"); flags[c] = v.where(t != "", default)
    if "activity" in raw.columns:
        t = blank(raw["activity"]).str.lower(); v = t.map(_ACT)
        reject((t != "") & v.isna(), "activity must be 0/1/2 or Low/Moderate/High"); act = v.where(t != "", 1)
    else:
        act = pd.Series([1]*n)
    if "activity" not in raw.columns or (blank(raw["activity"]) == "").any():
        notes.append("Blank or missing 'activity' was treated as Moderate (1).")
    bg = blank(raw["background"]).map(lambda x: x if x in BACKGROUNDS else "Other") if "background" in raw.columns else pd.Series(["Other"]*n)
    labs = {}
    for c in LAB_COLS:
        if c not in raw.columns: labs[c] = pd.Series([np.nan]*n); continue
        v = pd.to_numeric(raw[c], errors="coerce"); lo, hi = RANGES[c]
        nonnum = int((v.isna() & (blank(raw[c]) != "")).sum()); oor = int((v.notna() & ((v < lo) | (v > hi))).sum())
        if nonnum: notes.append(f"{c}: {nonnum} value(s) were not numbers and are treated as not measured.")
        if oor: notes.append(f"{c}: {oor} value(s) outside {lo}-{hi} were clipped to that range (an extreme value is kept as extreme, never dropped).")
        labs[c] = v.clip(lo, hi)
    ok = np.array([b == "" for b in bad])
    male = (sex == "M").values
    df = pd.DataFrame(dict(id=ids, state=state, zone=state.map(STATES), urban=flags["urban"].astype(float), sex=sex,
                           age=num["age"], background=bg, tobacco=flags["tobacco"], alcohol=flags["alcohol"], vegetarian=flags["vegetarian"],
                           activity=act, family_hx_cvd=flags["family_hx_cvd"], motion_sickness_hx=flags["motion_sickness_hx"],
                           back_pain_hx=flags["back_pain_hx"], kidney_stone_hx=flags["kidney_stone_hx"],
                           height_cm=num["height_cm"], weight_kg=num["weight_kg"], waist_cm=num["waist_cm"], sbp=num["sbp"], dbp=num["dbp"],
                           htn_treated=flags["htn_treated"], creatinine=labs["creatinine"]))
    df["bmi"] = df.weight_kg/(df.height_cm/100)**2
    df["egfr"] = egfr_vec(labs["creatinine"].values, num["age"].values, male)
    for c in LAB_COLS:
        if c != "creatinine": df[c] = labs[c]
    for c in ["urban", "tobacco", "alcohol", "vegetarian", "activity", "family_hx_cvd", "motion_sickness_hx", "back_pain_hx",
              "kidney_stone_hx", "htn_treated"]:
        df[c] = df[c].fillna(0).astype(int)
    clean = df[ok].reset_index(drop=True); clean["age"] = clean.age.astype(int)
    rejected = pd.DataFrame(dict(csv_row=np.where(~ok)[0] + 2, id=ids[~ok].values, reason=[b for b, o in zip(bad, ok) if not o]))
    return clean, rejected, notes


def row_to_profile(row):
    """One validated row -> the dict that assess() / the form uses (NaN -> None)."""
    g = lambda k: None if pd.isna(row[k]) else float(row[k])
    p = dict(sex=row["sex"], age=int(row["age"]), state=row["state"], urban=bool(row["urban"]), background=row["background"],
             activity=int(row["activity"]), tobacco=bool(row["tobacco"]), alcohol=bool(row["alcohol"]), vegetarian=bool(row["vegetarian"]),
             family_hx_cvd=bool(row["family_hx_cvd"]), motion_sickness_hx=bool(row["motion_sickness_hx"]), back_pain_hx=bool(row["back_pain_hx"]),
             kidney_stone_hx=bool(row["kidney_stone_hx"]), htn_treated=bool(row["htn_treated"]), height_cm=float(row["height_cm"]),
             weight_kg=float(row["weight_kg"]), waist_cm=float(row["waist_cm"]), sbp=float(row["sbp"]), dbp=float(row["dbp"]))
    for k in LAB_COLS: p[k] = g(k)
    p["uric_acid"] = g("uric_acid"); p["urine_vol_l"] = g("urine_vol_l"); p["urine_ca_mg"] = g("urine_ca_mg")
    return p


def _mission_frame(df):
    """Same defaults mission_risk() uses for a single candidate with a missing value (vitamin D 17, hip T -0.5), fixed per row so
    that one candidate's result never depends on the other rows in the file. Screening still sees the original NaN."""
    d = df.copy(); d["vitd"] = d.vitd.fillna(17.0); d["hip_t"] = d.hip_t.fillna(-0.5)
    return d


def _batch_chunk(models, df, days, th, interventions):
    pred = pd.DataFrame({"id": df.id.values}); X = design(df)
    for key, (m, feats) in models.items(): pred[key] = m.predict_proba(X[feats])[:, 1]
    dm = _mission_frame(df)
    risk = mission_risk(dm, pred.cvd_risk10.values, days, th, extra=True); risk_df = pd.DataFrame(risk)
    fl = screening(df, pred); t = tier(fl, risk_df, THR)
    flag_cols = [c for c in fl.columns if c.startswith(("hard_", "opt_"))]
    out = pd.DataFrame({"id": df.id.values, "sex": df.sex.values, "age": df.age.values, "state": df.state.values, "bmi": df.bmi.round(1).values})
    out["tier"] = t.values
    nmiss = df[KEY_LABS].isna().sum(axis=1).values
    out["labs_not_measured"] = nmiss; out["provisional"] = (nmiss > 0) & out.tier.isin(["Fit", "Conditional"]).values
    out["n_hard_flags"] = fl.n_hard.values; out["n_findings"] = (fl[flag_cols].sum(axis=1)).astype(int).values
    out["findings"] = ["; ".join(ADVICE[c][0] for c in flag_cols if bool(fl[c].iloc[i])) for i in range(len(df))]
    out["cvd_10yr_%"] = pred.cvd_risk10.values*100; out["metabolic_syndrome_%"] = pred.p_mets.values*100
    out["undiagnosed_diabetes_%"] = pred.p_dm.values*100; out["hypertension_%"] = pred.p_htn.values*100
    for k, nm in RISKS: out[nm + " (%)"] = risk[k]*100
    out["serious_event_%"] = risk["p_serious"]*100
    out["expected_conditions"] = risk["exp_conditions_abs"]
    out["expected_conditions_p05"] = risk["exp_conditions_abs_lo"]; out["expected_conditions_p95"] = risk["exp_conditions_abs_hi"]
    if interventions:
        base_ec, base_ser = risk["exp_conditions_abs"], risk["p_serious"]; dec, score = [], []
        for iv in INTERVENTIONS:
            d2 = apply_intervention(dm, iv); cvd2 = pred.cvd_risk10.values
            if "Weight" in iv:
                c2 = models["cvd_risk10"][0].predict_proba(design(apply_intervention(df, iv))[models["cvd_risk10"][1]])[:, 1]
                cvd2 = np.minimum(c2, cvd2)
            r2 = mission_risk(d2, cvd2, days, th, extra=True)
            dc = base_ec - r2["exp_conditions_abs"]; dec.append(dc); score.append(dc + 40*(base_ser - r2["p_serious"]))
        dec, score = np.vstack(dec), np.vstack(score); j = score.argmax(axis=0); cols = np.arange(len(df)); good = score[j, cols] > 0.005
        out["best_intervention"] = np.where(good, np.array(INTERVENTIONS, dtype=object)[j], "None meaningful")
        out["best_intervention_fewer_conditions"] = np.where(good, dec[j, cols], 0.0)
    return out


def assess_batch(models, df, days, draws=1000, seed=7, interventions=True, chunk=1000, progress=None):
    """Run every validated row through the same steps as assess(): baseline models, screening, tier, mission risks, best intervention.
    The defaults (1,000 draws, seed 7) are the single-candidate settings, so a row gives the same numbers as the single view."""
    th = draw_params(draws, seed); parts = []
    for i in range(0, len(df), chunk):
        parts.append(_batch_chunk(models, df.iloc[i:i+chunk].reset_index(drop=True), days, th, interventions))
        if progress: progress(min(1.0, (i + chunk)/len(df)))
    return pd.concat(parts, ignore_index=True)