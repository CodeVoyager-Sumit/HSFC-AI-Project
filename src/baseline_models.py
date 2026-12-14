"""
Layer 3: baseline health-risk models, trained on the synthetic Indian adult population.

Anti-circularity design:
  * Labels come from TRUE values; models only see RECORDED (noisy, partly missing) values.
  * For each condition the defining measurements are REMOVED from the inputs
    (e.g. diabetes is predicted without glucose/HbA1c), so this is a genuine screening task.
  * CVD 10-year events are drawn stochastically from a hidden-factor risk function,
    so even the true risk has AUROC < 1. We report that ceiling ("oracle") next to each model.
  * Test = six states never seen in training (state hold-out) + the candidate pool (distribution shift).
"""
import json, os, pickle, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")

D = os.path.join(os.path.dirname(__file__), "..", "data"); O = os.path.join(os.path.dirname(__file__), "..", "outputs")
HOLDOUT = ["Kerala", "Punjab", "Bihar", "Gujarat", "Assam", "Delhi"]

pop = pd.read_csv(f"{D}/indian_adult_population_synthetic.csv")
cand = pd.read_csv(f"{D}/astronaut_candidate_pool_synthetic.csv")

def design(df):
    X = df.copy(); X["sex_M"] = (X.sex == "M").astype(int)
    for z in ["North", "South", "East", "West", "Central", "North-East"]: X[f"zone_{z}"] = (X.zone == z).astype(int)
    return X

pop, cand = design(pop), design(cand)
ZONES = [c for c in pop.columns if c.startswith("zone_")]
BASE = ["age", "sex_M", "urban", "activity", "tobacco", "alcohol", "vegetarian", "family_hx_cvd", "bmi", "rest_hr",
        "vo2max", "uric_acid", "hb", "vitd", "egfr"] + ZONES
TASKS = {
 "Metabolic syndrome": ("lbl_mets", BASE + ["ldl"]),                                    # no waist/BP/FPG/TG/HDL
 "Diabetes (undiagnosed)": ("lbl_dm", BASE + ["waist_cm", "sbp", "dbp", "ldl", "hdl", "tg"]),  # no FPG/HbA1c
 "Hypertension": ("lbl_htn", BASE + ["waist_cm", "fpg", "ldl", "hdl", "tg"]),             # no BP
 "CVD event (10-yr)": ("lbl_cvd10", BASE + ["waist_cm", "sbp", "dbp", "fpg", "ldl", "hdl", "tg", "htn_treated"]),
}
SIMPLE = ["age", "sex_M", "bmi"]

def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop"); g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True)
    return float(np.sum(g.size() * (g.p.mean() - g.y.mean()).abs()) / len(y))

def models():
    return {
     "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500, C=.5)),
     "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=20, n_jobs=-1, random_state=0)),
     "Gradient boosting": CalibratedClassifierCV(HistGradientBoostingClassifier(max_depth=4, learning_rate=.06, max_iter=250,
                                                  min_samples_leaf=40, l2_regularization=1.0, random_state=0), method="isotonic", cv=3),
    }

train = pop[~pop.state.isin(HOLDOUT)]; test = pop[pop.state.isin(HOLDOUT)]
rows, imp_rows, preds = [], [], {}
for task, (lab, feats) in TASKS.items():
    ytr, yte, yca = train[lab], test[lab], cand[lab]
    def score(name, y, p, split):
        rows.append(dict(task=task, model=name, split=split, n=len(y), prevalence=round(y.mean()*100, 2),
                         accuracy=round(accuracy_score(y, np.asarray(p) >= .5), 3), auroc=round(roc_auc_score(y, p), 3), pr_auc=round(average_precision_score(y, p), 3),
                         brier=round(brier_score_loss(y, p), 4), ece=round(ece(y.values, p), 4)))
    # references
    m0 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)).fit(train[SIMPLE], ytr)
    score("Age+sex+BMI only (reference)", yte, m0.predict_proba(test[SIMPLE])[:, 1], "held-out states")
    if lab == "lbl_cvd10":
        score("Oracle (true risk, ceiling)", yte, test.true_cvd_risk10.values, "held-out states")
        score("Oracle (true risk, ceiling)", yca, cand.true_cvd_risk10.values, "candidate pool")
    best = None
    for name, m in models().items():
        m.fit(train[feats], ytr)
        pt = m.predict_proba(test[feats])[:, 1]; pc = m.predict_proba(cand[feats])[:, 1]
        score(name, yte, pt, "held-out states"); score(name, yca, pc, "candidate pool")
        if name == "Gradient boosting": best = (m, pt, pc)
    m, pt, pc = best; preds[task] = pc
    if lab == "lbl_cvd10": pickle.dump((m, feats), open(f"{O}/cvd_model.pkl", "wb"))
    # permutation importance on the held-out states (sample 6000)
    s = test.sample(min(6000, len(test)), random_state=1)
    pi = permutation_importance(m, s[feats], s[lab], scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
    for f, v in sorted(zip(feats, pi.importances_mean), key=lambda t: -t[1])[:8]:
        imp_rows.append(dict(task=task, feature=f, auroc_drop=round(float(v), 4)))

res = pd.DataFrame(rows); res.to_csv(f"{O}/baseline_model_metrics.csv", index=False)
pd.DataFrame(imp_rows).to_csv(f"{O}/baseline_feature_importance.csv", index=False)
out = cand[["id"]].copy()
out["p_mets"] = preds["Metabolic syndrome"]; out["p_dm"] = preds["Diabetes (undiagnosed)"]
out["p_htn"] = preds["Hypertension"]; out["cvd_risk10"] = preds["CVD event (10-yr)"]
out.to_csv(f"{O}/candidate_baseline_predictions.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print(res.to_string(index=False))
print(pd.DataFrame(imp_rows).groupby("task").head(4).to_string(index=False))