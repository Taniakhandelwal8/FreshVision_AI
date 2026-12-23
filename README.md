# FreshVision AI – Intelligent Food Freshness Detection and Quality Inspection System

## Project Structure

- `data/raw/` – Original food images before preprocessing
- `data/processed/` – Cleaned and formatted images ready for inspection/training
- `src/` – Core application and pipeline source code
  - `src/utils/` – Reusable helper functions
- `models/` – Saved models and weights (created in later phases)
- `notebooks/` – Exploratory data analysis and prototyping notebooks
- `tests/` – Automated tests and verification scripts
- `outputs/` – Inspection outputs, charts, and evaluation results
- `venv/` – Local Python virtual environment (ignored by Git)
- `requirements.txt` – Pinned Python package dependencies

## Environment Setup

```powershell
# Activate the virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```
