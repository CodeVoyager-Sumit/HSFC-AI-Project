# AI-Powered Predictive Analytics for Health Risk Assessment of Indian Astronaut Candidates

**Personalised intervention recommendation during space missions (HSFC)**

A final-year B.Tech project (Computer Engineering, NIT Kurukshetra, course CSPC401). It is a **research prototype built entirely on synthetic data**. It is not a medical tool and not an official selection tool.

> **Live app:** `<add your streamlit.app link here after deploying>`

**Team:** Sumit Agarwal (123103120), Maneesh Kumar (123103135), Petla Thanmaya Shriram (123103136)
**Mentor:** Dr. Mohit Dua

---

## What it does

For an astronaut candidate, the system answers four questions:

1. **How healthy are they on the ground?** Calibrated machine-learning models estimate metabolic syndrome, undiagnosed diabetes, hypertension and 10-year cardiovascular risk.
2. **What would a mission do to them?** A Monte Carlo simulation combines published spaceflight rates with the person's own profile and gives eight mission risks, each with a mean and a 5th to 95th percentile range, for any mission length from 1 to 730 days.
3. **Where do they stand?** Rule-based screening places them in one of four tiers: **Fit, Conditional, Optimise first, Not suitable (screening)**.
4. **What would help most?** Six interventions are re-simulated and ranked by modelled benefit. Gemini then turns the computed numbers into readable advice, with a rule-based fallback.

The eight mission risks are: space motion sickness, back pain, hip T-score of -1.0 or lower at landing, urinary calcium above limit, optic disc oedema (SANS), anaemia at landing, kidney stone, and cardiac event.

## Pipeline

```mermaid
flowchart TD
    A["Synthetic population: 150,000 adults, calibrated to ICMR-INDIAB 2023"] --> B["Training set: 40,000 adults"]
    A --> C["Candidate pool: 15,000"]
    B --> D["Baseline ML models: MetS, diabetes, hypertension, 10-year CVD"]
    D --> E["Mission-risk engine: Monte Carlo, 8 risks"]
    P["Published parameters: NASA, Lang, Trudel, SANS reviews"] --> E
    E --> F["Screening tiers"]
    F --> G["Intervention what-if: 6 interventions ranked"]
    G --> H["Recommendation layer: Gemini with rule-based fallback"]
    H --> I["Streamlit app and HTML dashboard"]
```

| Step | What happens | Code |
| --- | --- | --- |
| 1-2 | Generate the synthetic population, the 40,000-person training set and the 15,000-candidate pool | `src/generate_data.py` |
| 3 | Train and test four calibrated baseline models on states unseen in training | `src/baseline_models.py` |
| 4 | Mission-risk engine: published rate, person-level modifier, 1,000 random draws, time scaling | `src/mission_engine.py` |
| 5 | Hard and optimise flags, then the four tiers | `src/mission_engine.py` |
| 6 | Interventions re-simulated and ranked | `src/mission_engine.py` |
| 7 | Structured advice from Gemini, or rule-based text | `src/llm_recommend.py` |
| 8 | Streamlit app (single candidate, CSV batch, report download) | `src/app.py`, `src/app_core.py`, `src/report.py` |
| 9 | Whole-pool run, sensitivity, plausibility check and dashboard | `src/run_pipeline.py`, `src/build_dashboard.py` |

## Quick start

Tested on Python 3.13.

```bash
pip install -r requirements.txt
cd src
python generate_data.py --out ../data     # Steps 1-2: data (seed 2026)
python baseline_models.py                 # Step 3: baseline models and metrics
python run_pipeline.py                    # Steps 4-6, validation: all 15,000 candidates
python build_dashboard.py                 # Step 9: outputs/dashboard.html
streamlit run app.py                      # Steps 7-8: the app
```

On Windows use `python`; if that is not recognised, try `py`. The data, models, pipeline and dashboard steps take roughly a minute in total. `generate_data.py` and the others use relative paths, so run them from the `src` folder.

Notes:
- `data/` and `outputs/` are already included in the repository, so you can run only the last command to try the app.
- The app trains its own copy of the four baseline models from `data/indian_adult_population_synthetic.csv` the first time it starts (about 20 seconds, then cached).
- Open `outputs/dashboard.html` in a browser to see the whole-pool results.

## The app

- **Single candidate:** enter the measurements, choose the mission length (7, 180, 365 days or custom), and press Assess. You get the screening tier, four baseline risks, eight mission risks with ranges, flagged findings, ranked interventions, written recommendations and a downloadable Markdown report. Optional labs can be left blank and are listed as "not measured".
- **CSV batch:** download the template, fill one row per candidate and upload. Rows are checked, bad rows are listed with the reason, and the rest get a tier, mission risks and the best intervention. You get a filterable table, a group summary and a CSV download. Gemini is not called for the whole file, only for a row opened in the single view.
- **Demo files:** `demo/demo_1_showcase.csv` (40 hand-designed profiles covering every tier and flag) and `demo/demo_2_cohort.csv` (a sample of the candidate pool plus a few deliberately flawed `TEST-` rows to show the upload checks).

### Gemini recommendations (optional)

`src/llm_recommend.py` sends the computed results and a fixed evidence list (E1 to E9) to Google Gemini, which only writes the wording. It never decides a number, and it may cite only the evidence list. If there is no key, or the call fails, the app shows rule-based advice instead.

Locally, copy `.env.example` to `.env` in the project root and set:

```
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit `.env`. It is listed in `.gitignore`. The candidate's measurements (no name or ID) are sent to Google's API, which is fine for synthetic data but would need consent and a privacy review for real patients.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At share.streamlit.io, choose **Create app** and enter the repository, branch `main`, and main file path **`src/app.py`**.
3. Under **Advanced settings**, choose a Python version and paste your secrets in TOML form:

```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

`requirements.txt` at the repository root is picked up automatically. Without the secrets, the app still works and shows rule-based advice.

## Data

- `data/indian_adult_population_synthetic.csv`: 40,000 synthetic adults aged 20 to 60, used to train the baseline models.
- `data/astronaut_candidate_pool_synthetic.csv`: 15,000 candidates selected from 68,948 eligible adults of a 150,000-adult population (age 25-40, no known diabetes or treated hypertension, BMI 18.5-32, eGFR 60 or more, with selection weights favouring pilot/military, medical, engineering and science backgrounds, active and leaner applicants).
- Six prevalences are calibrated to ICMR-INDIAB 2023 (diabetes 11.4%, prediabetes 15.3%, hypertension 35.5%, general obesity 28.6%, abdominal obesity 39.5%, dyslipidaemia 81.2%). See `data/validation_report.md`.
- **Everything else is an assumption:** the other coefficients, state differences, correlations and selection weights. Metabolic syndrome is not calibrated.
- Each person has hidden **true** values that generate the labels, and **recorded** values with measurement noise and missing labs that the models and screening see. The `true_*` columns are kept for validation only.

## Results

### Baseline models (six held-out states, n = 9,275, gradient boosting, the deployed model)

| Task | Age + sex + BMI reference (AUROC) | Gradient boosting (AUROC) | Calibration error (ECE) |
| --- | --- | --- | --- |
| Metabolic syndrome | 0.874 | 0.874 | 0.009 |
| Undiagnosed diabetes | 0.781 | 0.781 | 0.009 |
| Hypertension | 0.772 | 0.771 | 0.014 |
| 10-year CVD | 0.724 | 0.741 (ceiling with true risk: 0.757) | 0.006 |

The defining measurements are removed from each model's inputs. The models match the simple reference on three tasks and are slightly ahead on CVD, so the value here is a calibrated, explainable pipeline and not a large accuracy gain. Full results for all models are in `outputs/baseline_model_metrics.csv`.

### Screening tiers (15,000 candidates, 180-day mission)

| Fit | Conditional | Optimise first | Not suitable (screening) |
| --- | --- | --- | --- |
| 3.6% | 33.3% | 51.5% | 11.6% |

"Optimise first" means the findings are common and fixable (for example low vitamin D, low haemoglobin, raised blood pressure). It does not mean rejected.

### Checks on the simulation

- **Plausibility:** the engine reproduces its published inputs (motion sickness 54%, back pain 54%, optic disc oedema about 15% at 6 months). It does not match everywhere: urinary calcium above limit rises from 26% to 31% against 20.8% to 38.9% published, and 7-day optic disc oedema is 1.3% against about 0% published. Several matches are by construction, so this is a consistency check and not independent validation.
- **Sensitivity (one parameter at a time):** the largest influences are the urinary calcium rise in flight, the motion sickness rate, the back pain rate and the optic disc oedema rate.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── run_all.sh              # data, models, pipeline, dashboard (bash)
├── .env.example            # copy to .env and add your Gemini key
├── data/                   # synthetic datasets and validation report
├── outputs/                # model metrics, candidate-level results, dashboard.html
├── demo/                   # two CSV files for the app's batch mode
└── src/
    ├── generate_data.py
    ├── baseline_models.py
    ├── mission_engine.py   # parameters, screening, mission risks, interventions
    ├── run_pipeline.py
    ├── build_dashboard.py
    ├── app_core.py         # back-end for the app
    ├── app.py              # Streamlit interface
    ├── llm_recommend.py    # Gemini advice and rule-based fallback
    └── report.py
```

## Reproducibility

The data generator uses seed 2026. The app uses 1,000 Monte Carlo draws with seed 7. The whole-pool pipeline uses 200 draws to save time, so tier counts in the app can differ slightly from the dashboard.

## Limitations

1. **No real astronaut or candidate records exist in this project.** All results are about the method, not about real people.
2. The person-level modifiers, time curves for optic disc oedema and anaemia, countermeasure efficacy, cardiac stress factor and intervention effect sizes are **assumptions** (marked `[A]` in `PARAMS` in `src/mission_engine.py`). The sensitivity analysis shows their influence but cannot validate them.
3. Screening thresholds are illustrative. Indian selection criteria are not public.
4. The weight of 40 that counts one serious event as 40 ordinary conditions in the intervention ranking is a judgement choice with no published source.
5. Two published inputs are weaker than the rest: the hip bone loss of about 1-1.5% per month (Lang et al. 2004) could not be verified here, and the 15% optic disc oedema figure is attributed in the review to a personal communication.
6. Open items: a past kidney stone raises stone risk but has no screening flag, HbA1c of 5.7-6.4 alone is not flagged, and step thresholds (urine volume 1.5 L, vitamin D 20 and 35) make results jump at the cut-off.
7. Not modelled: psychology, vision, hearing, radiation, sleep and fitness tests.
8. The Gemini call has been tested with mock responses only, not a live request from the development environment.

## Main published sources

- NASA NTRS 20110020471 and 20040089364 (space motion sickness); NTRS 20090019566 (in-flight back pain)
- Goodenow-Gavrilov et al., NASA NTRS 20170004709 (kidney-stone model, urinary calcium)
- Trudel et al. 2022, PMC8799460 (anaemia after 6-month missions)
- SANS review, PMC7005826 (optic disc oedema)
- NASA OCHMO TB-030 and OCHMO-STD-100.1A (bone and vitamin D standards)
- Lang et al. 2004 (bone loss), see limitation 5
- Antonsen et al. 2022 and the NASA Integrated Medical Model overview
- ICMR-INDIAB 2023 (prevalence calibration); NFHS-5 (anaemia anchor)

The full parameter table with each value's source is in the dashboard (section 8) and in `PARAMS`.

## License

No license has been chosen yet. Add a `LICENSE` file if you want others to reuse the code.
