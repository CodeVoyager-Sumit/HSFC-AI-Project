"""
Synthetic Indian adult population + astronaut-candidate pool generator.

Design (read this before trusting any number):
  * Six prevalences are calibrated to ICMR-INDIAB (Anjana et al., Lancet Diabetes Endocrinol 2023):
    diabetes 11.4, prediabetes 15.3, hypertension 35.5, general obesity 28.6,
    abdominal obesity 39.5, dyslipidaemia 81.2 (all % of adults).
  * Anaemia is set roughly to NFHS-5 levels (women ~57%, men ~25% below WHO cut-offs).
  * State differences, correlations and most coefficients are ASSUMPTIONS chosen to be plausible,
    not estimated from real individual records.
  * "True" values generate the labels; "recorded" values (used by models) carry measurement noise
    and missingness, so labels are not a deterministic function of model inputs.
  * The candidate pool is a SELECTED subset (age 25-40, no known diabetes or treated hypertension,
    BMI 18.5-32, eGFR>=60) with application weights favouring fitter backgrounds. The selection
    weights are assumptions, not real selection data.
"""
import argparse, os
import numpy as np
import pandas as pd

TARGETS = dict(diabetes=11.4, prediabetes=15.3, hypertension=35.5,
               obesity=28.6, abd_obesity=39.5, dyslipidaemia=81.2)

# state, zone, population (millions, approx), urban share (approx), bmi shift, sbp shift, dm shift (logit), veg share
S = [
 ("Uttar Pradesh","North",235,.22,-.4,-.5,-.3,.50),("Maharashtra","West",126,.45,.1,0,0,.35),
 ("Bihar","East",127,.12,-.9,-1,-.3,.55),("West Bengal","East",100,.32,0,0,0,.03),
 ("Madhya Pradesh","Central",85,.28,-.5,-.5,-.3,.50),("Tamil Nadu","South",77,.48,.8,2,.5,.12),
 ("Rajasthan","North",81,.25,-.2,0,-.2,.70),("Karnataka","South",68,.39,.2,.5,.1,.30),
 ("Gujarat","West",71,.43,.1,.5,0,.65),("Andhra Pradesh","South",53,.30,.4,1,.2,.05),
 ("Odisha","East",46,.17,-.5,0,-.1,.15),("Telangana","South",38,.39,.4,1,.2,.15),
 ("Kerala","South",35,.48,1.0,2,.5,.03),("Jharkhand","East",38,.24,-.7,-1,-.3,.30),
 ("Assam","North-East",35,.14,-.4,0,-.2,.10),("Punjab","North",30,.38,1.2,3,.4,.35),
 ("Chhattisgarh","Central",30,.23,-.5,-.5,-.3,.40),("Haryana","North",29,.35,.7,2,.1,.60),
 ("Delhi","North",19,.97,1.2,1,.3,.40),("Jammu & Kashmir","North",13,.28,.3,1,0,.10),
 ("Uttarakhand","North",11,.30,.1,0,-.1,.50),("Himachal Pradesh","North",7.5,.10,.2,1,0,.50),
 ("Goa","West",1.6,.62,1.2,3,.6,.10),("Manipur","North-East",3,.32,.2,3,0,.05),
 ("Meghalaya","North-East",3.5,.20,-.2,1,-.4,.03),("Tripura","North-East",4,.26,0,2,-.1,.03),
 ("Chandigarh","North",1.2,.97,1.2,1,.5,.40),
]
ST = pd.DataFrame(S, columns=["state","zone","pop","urban","bmi_s","sbp_s","dm_s","veg"])


def sig(x): return 1/(1+np.exp(-x))


def bisect(f, lo, hi, target, it=45):
    """f must be increasing in its argument."""
    for _ in range(it):
        mid = (lo+hi)/2
        if f(mid) < target: lo = mid
        else: hi = mid
    return (lo+hi)/2


def gen_population(n, seed):
    r = np.random.default_rng(seed)
    z = lambda: r.standard_normal(n)
    d = {}
    si = r.choice(len(ST), n, p=ST["pop"]/ST["pop"].sum())
    d["state"] = ST.state.values[si]; d["zone"] = ST.zone.values[si]
    urban = (r.random(n) < ST.urban.values[si]).astype(int)
    male = (r.random(n) < .5).astype(int)
    age = np.clip(20+40*r.beta(1.2, 1.8, n), 20, 60).round().astype(int)
    # background
    u = r.random(n)
    bg = np.where(male == 1,
        np.select([u<.05,u<.25,u<.31,u<.39],["Pilot/Military","Engineer","Medical","Scientist"],"Other"),
        np.select([u<.01,u<.13,u<.23,u<.31],["Pilot/Military","Engineer","Medical","Scientist"],"Other"))
    fit_bg = np.isin(bg, ["Pilot/Military"]).astype(int)
    g = z()                                     # hidden metabolic liability
    g_cvd = z()                                 # hidden CVD liability (not recorded anywhere)
    # lifestyle
    ua = r.random(n)
    p_hi = np.where(fit_bg==1,.75,np.where(urban==1,.14,.22)); p_lo = np.where(urban==1,.38,.22)*(1-fit_bg)
    act = np.where(ua<p_hi,2,np.where(ua<p_hi+p_lo,0,1))             # 0 low, 1 moderate, 2 high
    tob = (r.random(n) < np.where(male==1,.30,.04)*np.where(urban==1,.8,1.1)*(1-.8*fit_bg)).astype(int)
    alc = (r.random(n) < np.where(male==1,.18,.01)*(1-.6*fit_bg)).astype(int)
    veg = (r.random(n) < ST.veg.values[si]).astype(int)
    famcvd = (r.random(n) < sig(-2.0+.35*g)).astype(int)
    # anthropometry
    bmi_raw = (20.3+.06*(age-20)+.9*urban+.5*(1-male)*(age>35)+ST.bmi_s.values[si]+1.4*g
               -.8*(act==2)+.6*(act==0)-.8*fit_bg)
    nz_bmi = 2.0*z()
    def ob(o): return np.mean(bmi_raw+nz_bmi+o >= 25)*100
    o_bmi = bisect(ob, -8, 8, TARGETS["obesity"])
    bmi = np.clip(bmi_raw+nz_bmi+o_bmi, 14.5, 48)
    h = np.where(male==1, r.normal(167.5,6.5,n), r.normal(154.5,6.0,n)) - .01*np.maximum(age-45,0)
    weight = bmi*(h/100)**2
    w_raw = 24+2.7*bmi+4*male+.08*(age-20)+1.5*g; nz_w = 4.0*z()
    wcut = np.where(male==1, 90, 80)
    def ab(o): return np.mean(w_raw+nz_w+o >= wcut)*100
    o_w = bisect(ab, -30, 30, TARGETS["abd_obesity"])
    waist = np.clip(w_raw+nz_w+o_w, 55, 150)
    # blood pressure (untreated latent), calibrated hypertension
    sbp_raw = 103+.60*(age-20)+.7*(bmi-22)+3*male+ST.sbp_s.values[si]+2.2*g+1.5*tob; nz_s = 10.5*z(); nz_d = 6.5*z()
    def hy(o):
        s = sbp_raw+nz_s+o; dd = 71+.33*(s-122)+nz_d
        return np.mean((s>=140)|(dd>=90))*100
    o_s = bisect(hy, -30, 30, TARGETS["hypertension"])
    sbp_u = sbp_raw+nz_s+o_s; dbp_u = 71+.33*(sbp_u-122)+nz_d
    htn = ((sbp_u>=140)|(dbp_u>=90)).astype(int)
    p_treat = np.clip(.10+.012*(age-20),0,.6)
    htn_treated = ((r.random(n) < p_treat) & (htn==1)).astype(int)
    sbp_t = np.where(htn_treated==1, sbp_u-r.normal(14,5,n), sbp_u)
    dbp_t = np.where(htn_treated==1, dbp_u-r.normal(8,3,n), dbp_u)
    # glycaemia
    u_dm, u_pre = r.random(n), r.random(n)
    lin_dm = .07*(age-35)+.14*(bmi-23)+.6*g+ST.dm_s.values[si]+.3*famcvd
    a_dm = bisect(lambda a: np.mean(u_dm < sig(a+lin_dm))*100, -15, 5, TARGETS["diabetes"])
    dm = (u_dm < sig(a_dm+lin_dm)).astype(int)
    lin_pre = .04*(age-35)+.08*(bmi-23)+.4*g
    a_pre = bisect(lambda a: np.mean((u_pre < sig(a+lin_pre)) & (dm==0))*100, -10, 5, TARGETS["prediabetes"])
    pre = ((u_pre < sig(a_pre+lin_pre)) & (dm==0)).astype(int)
    fpg = np.where(dm==1, 126+r.gamma(2.0,22.0,n),
          np.where(pre==1, 100+25*r.beta(1.5,1.8,n),
                   np.clip(84+.12*(bmi-22)+.03*(age-20)+r.normal(0,5.5,n),70,99.5)))
    hba1c = np.clip(3.4+.0245*fpg+r.normal(0,.25,n),4.2,14)
    known_dm = ((r.random(n) < .45) & (dm==1)).astype(int)
    # lipids, calibrated dyslipidaemia via shift s
    nz = [z() for _ in range(4)]
    def lip(s):
        hdl = 42+6*(1-male)+3*(act==2)-.8*(bmi-22)-1.5*g+4*nz[0]-.5*s
        ldl = 105+.35*(age-20)+.8*(bmi-22)+5*g+28*nz[1]+1.4*s
        tg = np.exp(np.log(108)+.035*(bmi-22)+.1*g+.004*(age-20)+.1*male+.45*nz[2]+.008*s)
        return hdl, ldl, tg
    def dys(s):
        hdl, ldl, tg = lip(s); tc = ldl+hdl+tg/5
        low = np.where(male==1, hdl<40, hdl<50)
        return np.mean((tc>=200)|(ldl>=130)|(tg>=150)|low)*100
    s_l = bisect(dys, -60, 60, TARGETS["dyslipidaemia"])
    hdl, ldl, tg = lip(s_l); hdl = np.clip(hdl,18,100); ldl = np.clip(ldl,40,260); tg = np.clip(tg,40,800)
    tc = ldl+hdl+tg/5
    # other labs
    hb = np.where(male==1, r.normal(13.9,1.5,n), r.normal(12.0,1.5,n))-.4*(1-urban)*(1-male)
    vitd = np.exp(np.log(17)+.5*z()+.2*(act==2)-.15*urban+.1*male)
    uric = np.where(male==1, r.normal(5.8,1.3,n), r.normal(4.4,1.1,n))+.15*(bmi-22)+.3*alc
    creat = np.where(male==1, r.normal(.95,.13,n), r.normal(.75,.11,n))+.002*(age-30)
    kap = np.where(male==1,.9,.7); alp = np.where(male==1,-.302,-.241)
    egfr = 142*np.minimum(creat/kap,1)**alp*np.maximum(creat/kap,1)**-1.2*.9938**age*np.where(male==1,1,1.012)
    hr = 72-6*(act==2)+3*(act==0)+.2*(bmi-22)+r.normal(0,7,n)
    vo2 = (np.where(male==1,42,34)-.25*(age-25)+6*(act==2)-4*(act==0)-.5*(bmi-22)+4*fit_bg+r.normal(0,5,n))
    urine_vol = np.exp(np.log(1.7)+.3*z())
    urine_ca = np.exp(np.log(172)+.45*z()+.1*male-.1*veg)
    hip_t = (-.4-.025*(age-30)-.3*(vitd<20)+.12*(bmi-22)+.4*(act==2)-.2*(1-male)+.9*z())
    msh = (r.random(n) < np.where(male==1,.15,.25)).astype(int)     # motion-sickness history
    lbp = (r.random(n) < .22).astype(int)                          # prior low-back-pain history
    stone_hx = (r.random(n) < .02).astype(int)
    # labels from TRUE values
    mets = ((waist>=wcut).astype(int)+(tg>=150)+np.where(male==1,hdl<40,hdl<50)
            +((sbp_t>=130)|(dbp_t>=85)|(htn_treated==1))+((fpg>=100)|(dm==1))) >= 3
    logit = (.075*(age-40)+.016*(sbp_t-125)+.008*(ldl-110)-.02*(hdl-42)+.55*dm+.65*tob+.45*famcvd
             +.025*(bmi-23)+.35*g_cvd)
    b0 = bisect(lambda b: np.mean(sig(b+logit))*100, -15, 0, 5.0)
    p10 = sig(b0+logit)
    cvd10 = (r.random(n) < p10).astype(int)
    df = pd.DataFrame(dict(
        state=d["state"], zone=d["zone"], urban=urban, sex=np.where(male==1,"M","F"), age=age,
        background=bg, tobacco=tob, alcohol=alc, vegetarian=veg, activity=act, family_hx_cvd=famcvd,
        motion_sickness_hx=msh, back_pain_hx=lbp, kidney_stone_hx=stone_hx,
        height_cm=h, weight_kg=weight, bmi=bmi, waist_cm=waist, sbp=sbp_t, dbp=dbp_t, htn_treated=htn_treated,
        fpg=fpg, hba1c=hba1c, known_dm=known_dm, tc=tc, ldl=ldl, hdl=hdl, tg=tg,
        hb=hb, vitd=vitd, uric_acid=uric, creatinine=creat, egfr=egfr, rest_hr=hr, vo2max=vo2,
        urine_vol_l=urine_vol, urine_ca_mg=urine_ca, hip_t=hip_t))
    lab = pd.DataFrame(dict(
        lbl_htn=htn, lbl_dm=dm, lbl_prediabetes=pre, lbl_obesity=(bmi>=25).astype(int),
        lbl_abd_obesity=(waist>=wcut).astype(int),
        lbl_dyslipidaemia=((tc>=200)|(ldl>=130)|(tg>=150)|np.where(male==1,hdl<40,hdl<50)).astype(int),
        lbl_mets=mets.astype(int), true_cvd_risk10=p10, lbl_cvd10=cvd10))
    return df, lab


def record(df, seed):
    """Add measurement noise and missingness to the TRUE values to get RECORDED values."""
    r = np.random.default_rng(seed+1000); n = len(df); o = df.copy()
    o["sbp"] = (df.sbp+r.normal(0,4,n)).round()
    o["dbp"] = (df.dbp+r.normal(0,3,n)).round()
    o["bmi"] = (df.bmi+r.normal(0,.25,n)).round(1)
    o["weight_kg"] = (df.weight_kg+r.normal(0,.4,n)).round(1)
    o["height_cm"] = (df.height_cm+r.normal(0,.5,n)).round(1)
    o["waist_cm"] = (df.waist_cm+r.normal(0,1.5,n)).round(1)
    for c, rel in [("fpg",.04),("tc",.05),("ldl",.07),("hdl",.06),("tg",.10),("uric_acid",.06),
                   ("creatinine",.05),("vitd",.12),("urine_vol_l",.12),("urine_ca_mg",.15)]:
        o[c] = (df[c]*(1+r.normal(0,rel,n))).round(2)
    o["hba1c"] = (df.hba1c+r.normal(0,.15,n)).round(1)
    o["hb"] = (df.hb+r.normal(0,.3,n)).round(1)
    o["hip_t"] = (df.hip_t+r.normal(0,.2,n)).round(2)
    o["rest_hr"] = (df.rest_hr+r.normal(0,3,n)).round()
    o["vo2max"] = (df.vo2max+r.normal(0,2,n)).round(1)
    for c in ["egfr"]: o[c] = df[c].round(1)
    miss = {"fpg":.03,"hba1c":.05,"tc":.03,"ldl":.04,"hdl":.03,"tg":.03,"hb":.03,"vitd":.12,
            "uric_acid":.06,"creatinine":.03,"egfr":.03,"urine_vol_l":.20,"urine_ca_mg":.22,
            "hip_t":.10,"vo2max":.08,"rest_hr":.02}
    for c, p in miss.items(): o.loc[r.random(n) < p, c] = np.nan
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_pop", type=int, default=150000)
    ap.add_argument("--n_train", type=int, default=40000)
    ap.add_argument("--n_cand", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="../data")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df, lab = gen_population(a.n_pop, a.seed)
    rep = ["# Validation report (synthetic data)\n", f"Seed {a.seed}; general adult population N = {a.n_pop:,}\n",
           "## 1. Calibration of the general adult population (ages 20-60) to published targets\n",
           "| Indicator | Target % (ICMR-INDIAB 2023) | Generated % |", "|---|---|---|"]
    gen = {"diabetes":lab.lbl_dm.mean()*100,"prediabetes":lab.lbl_prediabetes.mean()*100,
           "hypertension":lab.lbl_htn.mean()*100,"obesity":lab.lbl_obesity.mean()*100,
           "abd_obesity":lab.lbl_abd_obesity.mean()*100,"dyslipidaemia":lab.lbl_dyslipidaemia.mean()*100}
    for k, v in TARGETS.items(): rep.append(f"| {k} | {v} | {gen[k]:.1f} |")
    rec = record(df, a.seed)
    fem = df.sex=="F"
    rep += ["", "Anaemia (WHO cut-offs; rough NFHS-5 anchor: women ~57%, men ~25%):",
            f"- women Hb<12: {np.mean(df.hb[fem]<12)*100:.1f}%; men Hb<13: {np.mean(df.hb[~fem]<13)*100:.1f}%",
            f"- Metabolic syndrome (harmonised, South Asian waist cut-offs; NOT calibrated): {lab.lbl_mets.mean()*100:.1f}%",
            f"- Vitamin D <20 ng/mL: {np.mean(df.vitd<20)*100:.1f}%; mean modelled 10-yr CVD risk {lab.true_cvd_risk10.mean()*100:.2f}%"]
    # candidate selection
    elig = ((df.age.between(25,40)) & (df.known_dm==0) & (df.htn_treated==0) & (df.bmi.between(18.5,32))
            & (df.egfr>=60)).values
    w = (np.select([df.background=="Pilot/Military",df.background=="Medical",df.background.isin(["Engineer","Scientist"])],
                   [4,2,2],.5)*np.where(df.sex=="M",1.6,1.0)*np.where(df.urban==1,1.2,1.0)
         *np.where(df.tobacco==1,.3,1.0)*np.where(df.activity==2,1.5,np.where(df.activity==0,.4,1.0))
         *np.exp(-.25*np.maximum(df.bmi.values-23,0)))
    idx = np.where(elig)[0]; p = w[idx]/w[idx].sum()
    rr = np.random.default_rng(a.seed+7)
    cand = np.sort(rr.choice(idx, a.n_cand, replace=False, p=p))
    tr = np.sort(rr.choice(len(df), a.n_train, replace=False))
    # outputs
    def pack(ix, prefix):
        t = rec.iloc[ix].reset_index(drop=True).copy(); L = lab.iloc[ix].reset_index(drop=True)
        t.insert(0, "id", [f"{prefix}{i+1:06d}" for i in range(len(t))])
        # TRUE values kept in separate columns for validation only
        for c in ["sbp","fpg","hb","bmi","hip_t"]: t[f"true_{c}"] = df.iloc[ix][c].values.round(2)
        return pd.concat([t, L], axis=1)
    pop_out = pack(tr, "P"); cand_out = pack(cand, "C")
    pop_out.to_csv(f"{a.out}/indian_adult_population_synthetic.csv", index=False)
    cand_out.to_csv(f"{a.out}/astronaut_candidate_pool_synthetic.csv", index=False)
    c = df.iloc[cand]; cl = lab.iloc[cand]
    rep += ["", f"## 2. Astronaut-candidate pool (N = {a.n_cand:,}; selected from {int(elig.sum()):,} eligible of {a.n_pop:,})\n",
            "Selection: age 25-40, no known diabetes, no treated hypertension, BMI 18.5-32, eGFR>=60; application weights favour pilot/military, medical, engineering/science backgrounds, men, urban, active, leaner and non-tobacco applicants (self-selection; ASSUMED).\n",
            f"- Sex: {np.mean(c.sex=='M')*100:.1f}% male; mean age {c.age.mean():.1f}; mean BMI {c.bmi.mean():.1f}",
            f"- Background: " + ", ".join(f"{k} {v*100:.0f}%" for k, v in c.background.value_counts(normalize=True).items()),
            f"- Undiagnosed diabetes {cl.lbl_dm.mean()*100:.1f}%; prediabetes {cl.lbl_prediabetes.mean()*100:.1f}%; undetected hypertension {cl.lbl_htn.mean()*100:.1f}%",
            f"- General obesity (BMI>=25) {cl.lbl_obesity.mean()*100:.1f}%; abdominal obesity {cl.lbl_abd_obesity.mean()*100:.1f}%; dyslipidaemia {cl.lbl_dyslipidaemia.mean()*100:.1f}%; metabolic syndrome {cl.lbl_mets.mean()*100:.1f}%",
            f"- Anaemia: women {np.mean(c.hb[c.sex=='F']<12)*100:.1f}%, men {np.mean(c.hb[c.sex=='M']<13)*100:.1f}%; vitamin D<20: {np.mean(c.vitd<20)*100:.1f}%; hip T-score <= -1.0: {np.mean(c.hip_t<=-1)*100:.1f}%",
            f"- Mean 10-yr CVD risk {cl.true_cvd_risk10.mean()*100:.2f}%; 10-yr CVD events in pool {cl.lbl_cvd10.sum()}",
            "", "## 3. Sanity checks (correlations in the recorded general population)\n"]
    ck = rec[["age","bmi","waist_cm","sbp","fpg","hdl","tg","hba1c"]].corr()
    rep.append(f"- corr(age,SBP)={ck.loc['age','sbp']:.2f}, corr(BMI,waist)={ck.loc['bmi','waist_cm']:.2f}, corr(BMI,SBP)={ck.loc['bmi','sbp']:.2f}, corr(BMI,HDL)={ck.loc['bmi','hdl']:.2f}, corr(FPG,HbA1c)={ck.loc['fpg','hba1c']:.2f}")
    rep.append(f"- Recorded-vs-true: mean |SBP error| {np.mean(np.abs(rec.sbp-df.sbp)):.1f} mmHg; missing share in candidate labs (vitD / urine Ca / hip T): "
               f"{cand_out.vitd.isna().mean()*100:.0f}% / {cand_out.urine_ca_mg.isna().mean()*100:.0f}% / {cand_out.hip_t.isna().mean()*100:.0f}%")
    rep += ["", "## 4. What is NOT validated", "- State-level differences, sex/age effects, correlations, selection weights and every coefficient except the six calibrated prevalences are assumptions.",
            "- No real astronaut or candidate records were used. Labels come from true values; models only see noisy recorded values."]
    open(f"{a.out}/validation_report.md", "w").write("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
