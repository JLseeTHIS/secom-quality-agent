# SECOM Quality Agent – Google ADK Example

This is a minimal multi-agent project using the **Google Agent Developer Kit (ADK)** and the
**SECOM Semiconductor Manufacturing Dataset** (UCI ML Repository).

The system acts as a *Quality Engineer Co-Pilot*:

1. Loads and profiles the SECOM dataset.
2. Runs simple SPC-like analytics on the most variable numeric features.
3. Computes correlations between features and the failure label.
4. Generates root-cause hypotheses.
5. Writes an executive-style quality report.

> NOTE: The SECOM dataset **is not included**. Please download it yourself and place the CSV
> into the `data/` folder, or update the path in `main.py`.

## Project Structure

```text
secom_quality_agent_project/
├─ README.md
├─ requirements.txt
├─ data/
│  └─ secom.csv              # <- you put this here
└─ secom_quality_agent/
   ├─ __init__.py
   ├─ agents.py
   └─ main.py
```

## Setup

Create and activate a fresh virtual environment (example with `python -m venv`):

```bash
cd secom_quality_agent_project

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

Download the **SECOM** dataset from the UCI Machine Learning Repository and save it
as `data/secom.csv`.

If the downloaded file has a different name or format, adjust the `SECOM_CSV_PATH`
environment variable or the default path in `main.py`.

## Running the Agent Pipeline

```bash
cd secom_quality_agent_project
source .venv/bin/activate  # or Windows equivalent

export GOOGLE_API_KEY="YOUR_API_KEY_HERE"
export SECOM_CSV_PATH="data/secom.csv"  # optional, defaults to this anyway

python -m secom_quality_agent.main
```

You should see a generated executive-style quality report printed to the console.

## Notes

- This example assumes you have access to the Google GenAI / ADK stack (`google-adk`,
  `google-genai`).
- The code is intentionally minimal and readable so you can modify prompts, tools,
  or add evaluation logic for your Capstone.