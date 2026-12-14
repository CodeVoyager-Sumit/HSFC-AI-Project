# AI-Powered Predictive Analytics for Health Risk Assessment of Indian Astronaut Candidates (HSFC)

Synthetic proof-of-concept. 15,000 candidate profiles, baseline ML risk models, a literature-anchored mission-risk
simulation, screening tiers and intervention what-ifs. Reproduce everything with `./run_all.sh` (about 1 minute;
needs numpy, pandas, scikit-learn, scipy, matplotlib).

## What this project is (and is not)
- **Is:** a decision-support framework: baseline health risk (trained) → mission risk (simulated from published spaceflight rates) → screening tier → ranked interventions with quantified benefit and uncertainty.
- **Is not:** a validated medical tool. No real astronaut or candidate records exist in the project. Indian selection criteria are not public, so thresholds are illustrative.

## Architecture
```
L0 Knowledge base  → published rates, thresholds, sources     src/mission_engine.py (PARAMS)
L1 Data generator  → 40,000 adults + 15,000 candidates        src/generate_data.py
L2 Prep            → state hold-out split, imputation         src/baseline_models.py
L3 Baseline models → MetS, diabetes, hypertension, CVD 10-yr  src/baseline_models.py
L4 Screening       → rule-based tiers                         src/mission_engine.py (screening, tier)
L5 Mission engine  → Monte Carlo over parameter uncertainty   src/mission_engine.py (mission_risk)
L6 Interventions   → counterfactual re-simulation             src/mission_engine.py (apply_intervention)
L7 Validation      → plausibility, sensitivity, hold-out      src/run_pipeline.py
L8 Dashboard       → outputs/dashboard.html                   src/build_dashboard.py
```

## Data (Layer 1)
- `data/astronaut_candidate_pool_synthetic.csv`: 15,000 candidates, selected from 68,948 eligible of a 150,000-adult synthetic population (age 25-40, no known diabetes or treated hypertension, BMI 18.5-32, eGFR >= 60, with self-selection weights favouring pilot/military, medical, science/engineering backgrounds, active and leaner applicants). 27 states/UTs, 6 zones.
- `data/indian_adult_population_synthetic.csv`: 40,000 adults aged 20-60 used to train the baseline models.
- Calibrated to ICMR-INDIAB 2023: diabetes 11.4%, prediabetes 15.3%, hypertension 35.5%, general obesity 28.6%, abdominal obesity 39.5%, dyslipidaemia 81.2% (all matched to 0.1 pp). Anaemia roughly anchored to NFHS-5 (women 57%, men 27.5%).
- Not calibrated: metabolic syndrome (44% in the general population, probably high), state-level differences, all correlations and selection weights.
- Labels come from TRUE values; models see RECORDED values with measurement noise and 2-22% missingness (`true_*` columns are kept only for validation).
- See `data/validation_report.md`.

## Baseline models (Layer 3), tested on six states never seen in training
| Task | Reference (age+sex+BMI) | Best model AUROC | Notes |
|---|---|---|---|
| Metabolic syndrome | 0.87 | 0.87 | predicted without waist, BP, glucose, TG, HDL |
| Diabetes (undiagnosed) | 0.78 | 0.78 | predicted without glucose / HbA1c |
| Hypertension | 0.77 | 0.77 | predicted without BP |
| CVD event, 10 years | 0.72 | 0.74-0.75 | ceiling ("oracle", true risk) = 0.76, because outcomes are random |

Honest reading: the models match but barely beat the simple age+sex+BMI reference, because the synthetic relationships are mostly smooth. The value of ML here is the calibrated, explainable pipeline, not a large accuracy gain. Nothing reaches 100%.

## Mission-risk engine (Layers 5-6)
Eight outcomes: space motion sickness, back pain, extra hip bone loss (T <= -1.0), urinary calcium above limit, kidney-stone event, optic disc oedema (SANS), anaemia at landing, cardiac event. Three missions: 7, 180 and 365 days. 200 draws of every uncertain parameter give a mean and 5th-95th percentile per candidate. All parameters and sources are in `PARAMS` in `src/mission_engine.py` and in the dashboard (section 8). Entries marked [A] are assumptions.

### Published figures used
| Quantity | Value | Source |
|---|---|---|
| Space motion sickness | 40% (shuttle STS-1..94); ~70% (NASA) | NASA NTRS 20110020471; NTRS 20040089364 |
| In-flight back pain | 53% | NASA NTRS 20090019566 |
| Kidney-stone event, 6-month ISS | 0.07-0.18% per mission; Mars 3 yr 1.9% | Goodenow-Gavrilov et al., NASA NTRS 20170004709 |
| Urine calcium 183 -> 234 mg/d; hypercalciuria 20.8 -> 38.9% | shuttle crews, post-flight | same |
| Optic disc oedema after long flights | ~15% (0/12 short missions in one comparison) | SANS review, PMC7005826 |
| Hb fall 8.8%; 5/13 anaemic 4 days after landing; haemolysis +54% | 14 astronauts, 6 months | Trudel et al. 2022, PMC8799460 |
| Bone: disqualify T <= -2.5; in-flight goal >= 95% of pre-flight hip/spine BMD; vitamin D optimum 35-90 ng/mL | | NASA OCHMO TB-030; OCHMO-STD-100.1A |
| NASA IMM overview (probabilistic model, ~100 conditions, outputs TME / CHI / evacuation / LOCL) | | nasa.gov IMM overview; Antonsen et al. 2022 |

Could not verify (use with care): hip BMD loss ~1-1.5 %/month (Lang et al. 2004; recalled, the abstract page was blocked) and the SANS 15% figure, which the review attributes to a personal communication.

## Results (180-day mission, 15,000 synthetic candidates)
- Tiers: Fit 3.6%, Conditional 33.3%, Optimise first 51.5%, Not suitable at screening 11.6%. Most candidates are not "unfit" but have common correctable findings: vitamin D < 20 ng/mL (50%), anaemia (37% of the pool: about 58% of women and 27% of men, by construction from NFHS-5), BP in the stage-1 range or above (22%), weight (10%), lipids (12%), borderline glucose (13%).
- The simulation reproduces its published inputs (SMS 54%, back pain 54%, ODE 15% at 6 months and 1.3% at 7 days) and gives plausible bone loss (3.1% at 6 months with countermeasure). Urinary calcium above limit rises 26% -> 31% against the published 20.8% -> 38.9% (our thresholds are sex-specific: 300 mg/d men, 250 women).
- Largest uncertainties (tornado): urinary calcium rise in flight, motion-sickness rate, back-pain rate, optic disc oedema rate.
- Interventions (effect sizes assumed): iron correction (largest drop in expected conditions among those treated), low sodium/protein diet, bone-loading training, vitamin D; hydration and weight/fitness mainly lower serious-event risk (stone, cardiac).

## Known weaknesses
1. Person-level modifiers and time courses are assumptions; sensitivity analysis shows their influence but cannot validate them.
2. Selection tiers use illustrative thresholds, not the official Indian criteria.
3. Regional differences are assumed shifts around national prevalences.
4. The pool has a very low "Fit" share because Indian baseline vitamin D and haemoglobin are poor; a real applicant pool is pre-screened differently.
5. Not modelled: psychology, vision, hearing, radiation, sleep, fitness tests.

## Next steps
Replace assumed modifiers with literature-derived effect sizes (systematic table), test the baseline models on a real public dataset (NHANES or NFHS-5 microdata) as a transfer check, compare the generator with SDV, add conformal prediction intervals, and seek ethics-approved aggregate data from IAM/HSFC.

## Files
`data/` datasets + validation report · `outputs/` candidate-level results (`candidate_screening_and_mission_risk.csv`), model metrics, intervention effects, sensitivity, plausibility, `dashboard.html` · `src/` all code.
