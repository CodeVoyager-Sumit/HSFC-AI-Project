#!/usr/bin/env bash
# Reproduce everything: data -> baseline models -> screening + mission simulation -> dashboard
set -e
cd "$(dirname "$0")/src"
python3 generate_data.py --out ../data          # ~15,000 candidates + 40,000 training adults + validation_report.md
python3 baseline_models.py                       # Layer 3: baseline risk models (state hold-out evaluation)
python3 run_pipeline.py                          # Layers 4-7: tiers, mission Monte Carlo, interventions, sensitivity
python3 build_dashboard.py                       # outputs/dashboard.html
