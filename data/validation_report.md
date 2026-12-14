# Validation report (synthetic data)

Seed 2026; general adult population N = 150,000

## 1. Calibration of the general adult population (ages 20-60) to published targets

| Indicator | Target % (ICMR-INDIAB 2023) | Generated % |
|---|---|---|
| diabetes | 11.4 | 11.4 |
| prediabetes | 15.3 | 15.3 |
| hypertension | 35.5 | 35.5 |
| obesity | 28.6 | 28.6 |
| abd_obesity | 39.5 | 39.5 |
| dyslipidaemia | 81.2 | 81.2 |

Anaemia (WHO cut-offs; rough NFHS-5 anchor: women ~57%, men ~25%):
- women Hb<12: 57.4%; men Hb<13: 27.5%
- Metabolic syndrome (harmonised, South Asian waist cut-offs; NOT calibrated): 44.3%
- Vitamin D <20 ng/mL: 58.8%; mean modelled 10-yr CVD risk 5.00%

## 2. Astronaut-candidate pool (N = 15,000; selected from 68,948 eligible of 150,000)

Selection: age 25-40, no known diabetes, no treated hypertension, BMI 18.5-32, eGFR>=60; application weights favour pilot/military, medical, engineering/science backgrounds, men, urban, active, leaner and non-tobacco applicants (self-selection; ASSUMED).

- Sex: 57.4% male; mean age 32.0; mean BMI 22.6
- Background: Other 34%, Engineer 28%, Medical 14%, Scientist 13%, Pilot/Military 10%
- Undiagnosed diabetes 3.5%; prediabetes 13.6%; undetected hypertension 19.5%
- General obesity (BMI>=25) 12.7%; abdominal obesity 23.0%; dyslipidaemia 75.1%; metabolic syndrome 27.6%
- Anaemia: women 58.3%, men 27.5%; vitamin D<20: 56.0%; hip T-score <= -1.0: 30.4%
- Mean 10-yr CVD risk 2.27%; 10-yr CVD events in pool 312

## 3. Sanity checks (correlations in the recorded general population)

- corr(age,SBP)=0.39, corr(BMI,waist)=0.85, corr(BMI,SBP)=0.31, corr(BMI,HDL)=-0.45, corr(FPG,HbA1c)=0.92
- Recorded-vs-true: mean |SBP error| 3.2 mmHg; missing share in candidate labs (vitD / urine Ca / hip T): 12% / 22% / 10%

## 4. What is NOT validated
- State-level differences, sex/age effects, correlations, selection weights and every coefficient except the six calibrated prevalences are assumptions.
- No real astronaut or candidate records were used. Labels come from true values; models only see noisy recorded values.