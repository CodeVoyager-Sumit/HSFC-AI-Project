"""
AI-written recommendations from the numbers the project computed, using Google Gemini only.

Division of labour:
  * The code computes every fact: tier, flags, baseline risks, mission risks with ranges, ranked interventions.
  * Gemini only WRITES the advice from that JSON plus a small EVIDENCE pack. It is told not to invent numbers,
    doses or sources. If there is no key, or the call fails, we fall back to rule-based text.
Settings come from the .env file in the project root:  GEMINI_API_KEY and GEMINI_MODEL.
No extra packages are needed (plain HTTPS call using the standard library).
"""
import json, math, os, urllib.error, urllib.request
from app_core import ADVICE, RISKS

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"


def load_env():
    """Read KEY=VALUE lines from .env (project root, then src). Values in .env override the shell; blank ones are ignored."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "..", ".env"), os.path.join(here, ".env")):
        if not os.path.isfile(path): continue
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line: continue
                k, v = line.split("=", 1); k = k.strip(); v = v.strip().strip('"').strip("'")
                if v and "PASTE_YOUR" not in v: os.environ[k] = v


def get_config():
    """Gemini key and model from .env / environment. ready=False when no key is set."""
    load_env()
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("LLM_API_KEY") or ""
    return dict(provider="Google Gemini", key=key, model=os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or DEFAULT_MODEL, ready=bool(key))


# Only these sources may be cited. [A] = assumption in our model, [S] = standard clinical threshold (not retrieved here).
EVIDENCE = """
E1  NASA OCHMO technical brief on bone loss: vitamin D 25-OH optimum 35-90 ng/mL; if 20-34: 50,000 IU weekly or 5,000 IU daily for
    4 weeks then maintenance, recheck at 3 months; if <20: same dose for 6-9 weeks, rule out malabsorption; selection excludes hip T-score <= -2.5;
    in-flight goal is to keep hip/spine BMD >= 95% of pre-flight; resistance exercise 6-7 sessions/week in flight (ARED); excess calcium may raise stone risk.
E2  NASA renal stone model (Goodenow-Gavrilov et al.): stone risk rises when urine volume < 1.5 L/day, target 2.5-3 L/day; hypercalciuria > 300 mg/day
    (men) or > 250 mg/day (women); urinary calcium rises in flight (183 -> 234 mg/day in shuttle crews); ISS 6-month stone probability 0.07-0.18% per mission.
E3  Trudel et al. 2022 (Nature Medicine): red-cell destruction +54% in 6-month missions; Hb fell 8.8% by 4 days after landing; 5 of 13 astronauts were clinically anaemic then.
E4  WHO adult anaemia cut-offs [S]: Hb < 13 g/dL men, < 12 g/dL women.
E5  Spaceflight-associated neuro-ocular syndrome review: clinically significant optic disc oedema in about 15% of astronauts after long missions; not seen in the short-mission comparison.
E6  NASA data: space motion sickness affects about 40-70% of crew, mainly in the first days of flight.
E7  NASA review: in-flight back pain in about 53% of astronauts; most cases mild and self-limited.
E8  Standard clinical thresholds [S]: fasting glucose 100-125 pre-diabetes, >= 126 diabetes range; BP >= 140/90 hypertension range; LDL >= 160 or TG >= 250 high; Asian BMI >= 25 overweight.
E9  Model note [A]: the effect sizes of the interventions (BMI -2, waist -5 cm, SBP -4, Hb +1.0 g/dL, hip T +0.3, urine Ca -10%, urine volume to 2.5 L, vitamin D to 38) are assumptions of this project, not study results. Person-level risk modifiers are also assumptions.
""".strip()

SOURCES = {  # evidence id -> reader-facing source name (numbered in the output in order of first use)
    "E1": "NASA Office of the Chief Health and Medical Officer, technical brief TB-030 (bone loss and vitamin D in spaceflight)",
    "E2": "Goodenow-Gavrilov et al., NASA renal stone risk model (NTRS 20170004709)",
    "E3": "Trudel et al., Nature Medicine 2022 (red-cell destruction and anaemia after 6-month missions)",
    "E4": "WHO adult anaemia haemoglobin cut-offs",
    "E5": "Review of spaceflight-associated neuro-ocular syndrome (PMC7005826)",
    "E6": "NASA space motion sickness data (NTRS 20110020471, NTRS 20040089364)",
    "E7": "NASA review of in-flight back pain (NTRS 20090019566)",
    "E8": "Standard clinical thresholds for glucose, blood pressure, lipids and Asian BMI",
    "E9": "Assumptions of this project's model (intervention effect sizes and person-level modifiers)",
}

SYSTEM = f"""You draft the recommendations section of a pre-mission health assessment report. Readers are the candidate and a reviewing flight surgeon.
You receive JSON with the candidate's measurements, screening tier, baseline risks, mission risks (mean and 5th-95th percentile) and interventions ranked by modelled benefit.

Content rules:
1. Use ONLY facts and numbers present in the JSON or in the EVIDENCE list below. Never invent statistics, doses, studies or guideline names.
2. Name the evidence you rely on in the "sources" field of each item, using the ids E1..E9. Advice that comes from none of them gets an empty "sources" list and ends with "(general lifestyle guidance)".
3. Doses and protocols may be quoted only from E1/E2, with the note that dosing needs a doctor's confirmation.
4. Do not diagnose. For hard flags or abnormal values, state that medical evaluation is needed before further consideration.
5. Tie each action to the candidate's own value with units (for example "vitamin D 14 ng/mL") and, where the ranked interventions list it, to its modelled benefit; say that effect sizes are modelled assumptions (E9), not guaranteed outcomes.
6. Order actions by importance: hard flags first, then the largest mission risks, then the top-ranked interventions.
7. If items are listed as not measured, say so in "incomplete_data_note" and name what to measure; otherwise leave it as an empty string.

Limits: "priority_actions" has at most 5 items, most important first; "monitoring" at most 4; "see_doctor_if" at most 4.

Style: formal, concise and specific. Short sentences. No emojis, exclamation marks, filler or encouragement. Do not mention JSON, prompts or "the model". Do not put [E#] markers inside the prose.

Return ONLY one JSON object, no code fences, with exactly these keys:
{{
 "summary": "2-3 sentences: the tier and what drives it (max 60 words)",
 "priority_actions": [
   {{"area": "short label, e.g. Anaemia", "finding": "the candidate's value and why it matters (max 25 words)",
    "action": "what to do (max 35 words)", "expected_effect": "modelled benefit from the ranked interventions, or 'Not quantified'",
    "sources": ["E1"]}}
 ],
 "monitoring": [
   {{"item": "what to monitor", "when": "e.g. before launch / in flight / at landing", "reason": "max 15 words"}}
 ],
 "see_doctor_if": ["at most 4 short conditions"],
 "incomplete_data_note": "",
 "limits": "1-2 sentences on the limits of this assessment"
}}

EVIDENCE
{EVIDENCE}
"""


def _txt(v, n=300):
    v = "" if v is None else str(v).strip()
    return v if len(v) <= n else v[:n-1].rstrip() + "..."


def parse_json_text(text):
    """Tolerant JSON parse: strips code fences and takes the outermost {...}."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t[:4].lower() == "json": t = t[4:]
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a: raise ValueError("no JSON object in the response")
    return json.loads(t[a:b+1])


def normalise(obj):
    """Validate and clean the structured recommendation; number the sources in order of first use."""
    if not isinstance(obj, dict): raise ValueError("response is not a JSON object")
    order = []
    def src(ids):
        nums = []
        for e in (ids if isinstance(ids, list) else []):
            e = str(e).strip().upper()
            if e not in SOURCES: continue
            if e not in order: order.append(e)
            nums.append(order.index(e) + 1)
        return sorted(set(nums))
    acts = []
    for k, a in enumerate((obj.get("priority_actions") or [])[:5], 1):
        if isinstance(a, dict) and (a.get("action") or a.get("finding")):
            acts.append(dict(n=k, area=_txt(a.get("area"), 60), finding=_txt(a.get("finding")), action=_txt(a.get("action")),
                             effect=_txt(a.get("expected_effect") or "Not quantified", 160), src=src(a.get("sources"))))
    mon = [dict(item=_txt(m.get("item"), 100), when=_txt(m.get("when"), 60), reason=_txt(m.get("reason"), 140))
           for m in (obj.get("monitoring") or [])[:4] if isinstance(m, dict) and m.get("item")]
    doc = [_txt(x, 200) for x in (obj.get("see_doctor_if") or [])[:4] if x]
    out = dict(summary=_txt(obj.get("summary"), 500), actions=acts, monitoring=mon, see_doctor=doc,
               incomplete=_txt(obj.get("incomplete_data_note"), 300), limits=_txt(obj.get("limits"), 400))
    if not out["summary"] and not acts: raise ValueError("empty structured response")
    out["sources"] = [(i + 1, SOURCES[e]) for i, e in enumerate(order)]
    return out


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)): return None
    if hasattr(v, "item"):
        try: return _clean(v.item())
        except Exception: pass
    return round(v, 3) if isinstance(v, float) else v


def build_payload(R, days):
    prof = R["profile"]; risk = R["risk"]
    keep = ["sex", "age", "state", "bmi", "waist_cm", "sbp", "dbp", "fpg", "hba1c", "ldl", "hdl", "tg", "hb", "vitd", "uric_acid",
            "egfr", "urine_vol_l", "urine_ca_mg", "hip_t", "rest_hr", "vo2max", "tobacco", "alcohol", "activity", "family_hx_cvd",
            "motion_sickness_hx", "back_pain_hx", "kidney_stone_hx"]
    iv = R["interventions"]; iv = iv[iv.score > 1e-4].head(4)
    return {
        "mission_days": days, "screening_tier": R["tier"],
        "measurements": {k: _clean(prof[k]) for k in keep},
        "not_measured": R["missing"],
        "flags": [{"id": f, "label": ADVICE[f][0], "severity": "hard" if f.startswith("hard_") else "optimise"} for f in R["flags"]],
        "baseline_risk_percent": {"cvd_10yr": _clean(float(R["baseline"].cvd_risk10)*100), "metabolic_syndrome_screen": _clean(float(R["baseline"].p_mets)*100),
                                  "undiagnosed_diabetes_screen": _clean(float(R["baseline"].p_dm)*100), "hypertension_screen": _clean(float(R["baseline"].p_htn)*100)},
        "mission_risk_percent": {nm: {"mean": _clean(float(risk[k])*100), "p05": _clean(float(risk[k+"_lo"])*100), "p95": _clean(float(risk[k+"_hi"])*100)} for k, nm in RISKS},
        "expected_conditions": _clean(float(risk["exp_conditions"])),
        "ranked_interventions": [{"name": r.intervention, "fewer_expected_conditions": _clean(float(r.d_expected_conditions)),
                                  "lower_serious_event_probability_pp": _clean(float(r.d_p_serious)*100)} for r in iv.itertuples()],
    }


FIND = {  # flag -> how to state the candidate's own value
    "hard_diabetes": lambda P: f"Fasting glucose {P.fpg:.0f} mg/dL, HbA1c {P.hba1c:.1f}%",
    "hard_htn2": lambda P: f"Blood pressure {P.sbp:.0f}/{P.dbp:.0f} mmHg",
    "hard_osteoporosis": lambda P: f"Hip T-score {P.hip_t:.1f}",
    "hard_anaemia_severe": lambda P: f"Haemoglobin {P.hb:.1f} g/dL",
    "hard_bmi": lambda P: f"BMI {P.bmi:.1f}",
    "opt_prediabetes": lambda P: f"Fasting glucose {P.fpg:.0f} mg/dL",
    "opt_bp": lambda P: f"Blood pressure {P.sbp:.0f}/{P.dbp:.0f} mmHg",
    "opt_weight": lambda P: f"BMI {P.bmi:.1f}, waist {P.waist_cm:.0f} cm",
    "opt_lipids": lambda P: f"LDL {P.ldl:.0f} mg/dL, triglycerides {P.tg:.0f} mg/dL",
    "opt_vitd": lambda P: f"Vitamin D {P.vitd:.0f} ng/mL",
    "opt_anaemia": lambda P: f"Haemoglobin {P.hb:.1f} g/dL",
    "opt_bone": lambda P: f"Hip T-score {P.hip_t:.1f}",
    "opt_uric": lambda P: f"Uric acid {P.uric_acid:.1f} mg/dL",
    "opt_fluid": lambda P: f"Urine volume {P.urine_vol_l:.1f} L/day",
    "opt_hypercalciuria": lambda P: f"Urinary calcium {P.urine_ca_mg:.0f} mg/day",
}


FLAG_ORDER = ["opt_prediabetes", "opt_bp", "opt_bp_treated", "opt_weight", "opt_lipids", "opt_bone", "opt_anaemia", "opt_vitd",
              "opt_hypercalciuria", "opt_fluid", "opt_uric", "opt_underweight"]


def order_flags(flags):
    """Hard flags first, then the optimise flags from most to least important."""
    rank = lambda f: (not f.startswith("hard_"), FLAG_ORDER.index(f) if f in FLAG_ORDER else 99, f)
    return sorted(flags, key=rank)


def rule_based_struct(R):
    """Fallback with the same structure as the AI output, built from fixed rules (no AI, no sources)."""
    P = R["profile"]; flags = order_flags(R["flags"])
    acts = []
    for k, f in enumerate(flags[:5], 1):
        lab, adv = ADVICE[f]
        try: found = FIND[f](P)
        except Exception: found = lab
        acts.append(dict(n=k, area=lab, finding=found, action=adv, effect="Not quantified", src=[]))
    top = sorted(RISKS, key=lambda kv: -float(R["risk"][kv[0]]))[:3]
    mon = [dict(item=nm, when="In flight and at landing", reason=f"Modelled chance {float(R['risk'][k])*100:.0f}%") for k, nm in top]
    hard = any(f.startswith("hard_") for f in R["flags"])
    doc = (["Any hard screening flag: medical evaluation is needed before further consideration."] if hard else []) + \
          ["New symptoms such as chest pain, fainting, severe back pain or flank pain."]
    summ = f"Screening tier: {R['tier']}. " + ("No screening flags." if not flags else f"{len(flags)} finding(s) flagged: " + ", ".join(ADVICE[f][0] for f in flags[:4]) + ("." if len(flags) <= 4 else ", and others."))
    inc = ("Not measured: " + ", ".join(R["missing"]) + ".") if R["missing"] else ""
    return dict(summary=summ, actions=acts, monitoring=mon, see_doctor=doc, incomplete=inc,
                limits="Guidance from fixed thresholds. Mission risks are modelled estimates built on published rates and assumptions.", sources=[])


def rule_based_text(R):
    """Plain-text version of the fallback (kept for tests)."""
    d = rule_based_struct(R)
    return "\n\n".join(f"**{a['area']}.** {a['action']}" for a in d["actions"]) or "No screening flags."


def _post(url, headers, body, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try: detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception: pass
        raise RuntimeError(f"HTTP {e.code} {detail[:300]}")


def recommend(R, days, http=_post):
    """Returns dict(data, source='ai'|'rules', error). `data` is the structured recommendation. Never raises."""
    cfg = get_config()
    if not cfg["ready"]:
        return dict(data=rule_based_struct(R), source="rules", error="No Gemini key found. Add GEMINI_API_KEY to the .env file and restart the app.")
    try:
        user = "Candidate data (JSON):\n" + json.dumps(build_payload(R, days), indent=1)
        body = {"system_instruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": 2048, "responseMimeType": "application/json", "temperature": 0.3}}
        url = f"{API_ROOT}/{cfg['model']}:generateContent"; hdr = {"Content-Type": "application/json", "x-goog-api-key": cfg["key"]}
        try:
            out = http(url, hdr, body)
        except RuntimeError as e:                    # some models reject a field: retry once with plain generation settings
            if "HTTP 400" not in str(e): raise
            body["generationConfig"] = {"maxOutputTokens": 2048}; out = http(url, hdr, body)
        cands = out.get("candidates") or []
        if not cands:
            raise ValueError("no candidates returned" + (f" (blocked: {out['promptFeedback']})" if out.get("promptFeedback") else ""))
        text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", [])).strip()
        if not text: raise ValueError(f"empty response (finish reason: {cands[0].get('finishReason')})")
        return dict(data=normalise(parse_json_text(text)), source="ai", error=None)
    except Exception as e:      # network, key, quota, model name, blocked or malformed output ...
        return dict(data=rule_based_struct(R), source="rules", error=f"Gemini call failed ({type(e).__name__}: {e}); standard guidance shown.")