# Patient Bounce-Rate Reduction (healthcare / pharmacy)
Goal: minimise bounce rate (patient request left unserved) under an inventory-cost constraint.
Success: bounce rate -30% and +20 lakh INR revenue.

## Workflow
raw CSV v1 -> validation.py (rules) -> reports/validation_report.html (shared / Power BI) -> clean_data.py -> CSV v2 -> EDA + preprocessing + experiments.py (dataset - model - evaluation) -> Power BI dashboard

## Run
    pip install -r requirements.txt
    python generate_medical_data.py        # sample data only; skip when real data exists
    python validation.py                   # -> reports/validation_report.html
    python clean_data.py                   # -> data/clean/medical_requests_v2.csv
    python experiments.py                  # -> charts/, results/ (takes ~5-8 min)

## Version the data with DVC + GitHub
    git init && dvc init
    dvc add data/raw/medical_requests_v1.csv        # raw v1
    git add data/raw/medical_requests_v1.csv.dvc .gitignore
    git commit -m "raw data v1"
    dvc repro                                         # runs validate -> clean -> experiments
    dvc add data/clean/medical_requests_v2.csv        # or let dvc.yaml track it
    git add . && git commit -m "clean data v2 + experiments"
    git tag data-v2
    git remote add origin <github-url> && git push -u origin main --tags
    dvc remote add -d storage <path-or-s3-or-gdrive> && dvc push

## New dataset
Drop the new CSV in data/raw/ (keep column names in rules.py, or edit rules.py), then run the three scripts.
