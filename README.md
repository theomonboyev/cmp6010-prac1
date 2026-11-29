# CMP6010 PRAC1 — Credit Risk Lab

A comparative German credit benchmark with Decision Tree, Random Forest and MLP models, with a Streamlit demonstration app. The app uses saved models and does not need retraining to start.

## Setup

Use Python 3.11 or later. Open a terminal in this project folder, then run:

```sh
python -m venv .venv
```

Activate the environment:

```sh
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```sh
python -m pip install -r requirements.txt
```

Use your system's Python command (`python`, `python3`, or `py -3`) consistently.

## Run the browser app

```sh
python -m streamlit run app_streamlit.py
```

## Reproduce the experiment

```sh
python train_models.py
```

The script finds `data/german_credit_data.csv` relative to its own location, so no machine-specific path is required. Retraining updates `model_bundle.json` and `benchmark_results.json` in the project folder. To keep the supplied results unchanged, write a new run to a separate folder:

```sh
python train_models.py --output-dir run_results
```

The exact environment versions and dataset SHA-256 are recorded in `benchmark_results.json`. Results can differ with package versions. Open `Notebook.ipynb` in Jupyter or VS Code using the same Python environment to inspect or rerun the experiments and figures.

## Project files

| File | Purpose |
| --- | --- |
| `app_streamlit.py` | Browser interface |
| `predictor.py` | Input validation and standard-library inference |
| `train_models.py` | Training, evaluation and model export |
| `model_bundle.json` | Fitted models, preprocessing settings and demo profiles |
| `benchmark_results.json` | Recorded metrics, fairness results and environment versions |
| `Notebook.ipynb` | Executed experiments, tables and plots |
| `data/german_credit_data.csv` | Module-provided German credit dataset extract |
| `requirements.txt` | Runtime dependencies |

The report, presentation and speaking notes are maintained separately from this code project. Demonstrations use synthetic applicant profiles. Outputs are review flags and uncalibrated scores for the coursework benchmark.
