# Household Electricity Demand Forecasting

[![Open the Flask app](https://img.shields.io/badge/Open_the_Flask_app-Codespace-ffb31f?style=for-the-badge&logo=github&logoColor=black)](https://scaling-space-capybara-r7v9rjpgppqjfpwq6-5000.app.github.dev)

## Milestones

| Milestone | Files |
|---|---|
| M1 Proposal | [Presentation (PPTX)](report/Milestone1_Presentation_AravindKura.pptx) |
| M2 Model | [Notebook](notebooks/Milestone2_Household_Forecasting.ipynb), [Open in Colab](https://colab.research.google.com/drive/1_RQm8T8BiWOub_llkF9bbJvUeGqSHbdG) |
| M3 Application | [Report (PDF)](report/Milestone3_Report_AravindKura.pdf), [Flask app](https://scaling-space-capybara-r7v9rjpgppqjfpwq6-5000.app.github.dev) |
| M4 Portfolio | [IEEE report (PDF)](report/Milestone4_Report_AravindKura.pdf), [Video script](report/VIDEO_SCRIPT.md) |


An LSTM that reads one week of hourly household electricity use and forecasts demand 1, 6 and 24 hours ahead, served as a small Flask web app.

Deep Learning Applications (CMP-L016-0), University of Roehampton. Aravind Kura, A00095460.

- **Notebook (Colab):** https://colab.research.google.com/drive/1_RQm8T8BiWOub_llkF9bbJvUeGqSHbdG
- **Live demo (GitHub Codespace):** https://scaling-space-capybara-r7v9rjpgppqjfpwq6-5000.app.github.dev (the Codespace sleeps when idle; wake it, run `bash start.sh` and set port 5000 to Public again)
- **Data:** Hebrail & Berard, *Individual Household Electric Power Consumption*, UCI ML Repository, CC BY 4.0. Not committed; the notebook and `evaluate.py` download it.

## Run it

Python 3.10+, CPU only. No notebook and no internet needed after installing the requirements.

```bash
git clone https://github.com/aravindkura123-boop/household-electricity-forecasting.git
cd household-electricity-forecasting
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000, then pick a sample week or upload a CSV from `tests/unseen/`.

## Test it

```bash
python -m pytest -q
```

Covers notebook-to-app parity on three inputs, three unseen files and invalid uploads.

## Run in Codespaces

Code > Codespaces > Create codespace on main. The app starts on port 5000. If it is not running: `bash start.sh`. To share the link, set port 5000 to Public in the Ports tab.

## Layout

| Path | Contents |
|---|---|
| `notebooks/` | Milestone 2 notebook: data, training, experiments, export |
| `artifacts/` | Exported weights (NumPy), config and scaler, parity cases |
| `predictor.py` | Inference module (NumPy only) |
| `app.py`, `templates/`, `static/` | Flask routes and interface |
| `evaluate.py`, `metrics.json` | Final test-set evaluation (`pip install -r requirements-eval.txt`) |
| `tests/` | pytest suite and unseen inputs |
| `report/` | Milestone 3 report, Milestone 4 IEEE report, video script, slides |

Smooth scrolling uses [Lenis](https://github.com/darkroomengineering/lenis) (MIT); the display font is Bricolage Grotesque (OFL). Both are vendored in `static/`.
