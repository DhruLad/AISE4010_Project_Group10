# AISE 4010 Course Project, Group 10: Day-ahead load forecasting for Tetouan City (Zone 1)

**Group 10:** Dhru Lad · Vishal Chauhan · Jack Ryan · Luca D'Agostino
**Course:** AISE 4010 Deep Learning for Time Series (Western University, Fall 2026)
**Dataset:** #3 Tetouan City Power, [UCI ML Repository #849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) (CC BY 4.0)

## Problem
Every hour, forecast the next **24 hourly values** of electricity load in Tetouan's distribution **Zone 1**: a day-ahead forecast, the resolution utilities use for next-day purchase and dispatch planning.

| Item | Choice |
|---|---|
| Target | `Zone 1 Power Consumption` (kW) |
| Native frequency → model frequency | 10 min → hourly mean (8,736 hours, 1 Jan to 30 Dec 2017) |
| Horizon | 24 h, direct multi-output |
| Lookback | 48 h, chosen on validation from {24, 48, 168} with a pre-declared parsimony rule |
| Inputs | past load + hour-of-day and day-of-week encodings (future-known calendar) |
| Split | chronological 60 / 20 / 20 on whole days (train Jan 1 to Aug 6, validation Aug 7 to Oct 18, test Oct 19 to Dec 30) |
| Metrics | RMSE (primary), MAE, MAPE, MASE, bias, RMSE by horizon, % improvement over seasonal naive and Ridge |

## Repository layout
| Path | Content |
|---|---|
| `AISE4010_Project_Group10.ipynb` | **The single authoritative artifact.** All code, figures and tables, executed with outputs |
| `requirements.txt` | bounded dependencies |
| `data/README.md` | data source, licence, checksum, placement |
| `data/Tetuan City power consumption.csv` | raw data (4 MB, CC BY 4.0). The notebook downloads it automatically if missing |
| `models/` | saved Stage-1 models (`.keras`) and the Ridge baseline (`.joblib`) |
| `artifacts/` | preprocessing state (`preprocessing_state.json`), all result tables (CSV), run log, predictions, environment |
| `figures/` | the notebook's figures saved as PNG (same Fig. numbers as in the notebook) |
| `docs/ROADMAP_STAGE2_STAGE3.md` | plan, lessons from Stage 1, and tested starter code for Stages 2 and 3 |
| `docs/SETUP_GUIDE.md` | step-by-step GitHub + Colab workflow and demo-day checklist |
| `docs/DEMO_PREP.md` | likely TA questions with answers |

## Setup
**Google Colab (recommended, same as the labs)**
1. Put this whole folder in Google Drive, e.g. `My Drive/4th yr/Ai4010/AISE4010_Project_Group10`.
2. Open `AISE4010_Project_Group10.ipynb` with Google Colaboratory.
3. In the first code cell set `USE_GOOGLE_DRIVE = True` and check `DRIVE_PROJECT_DIR` matches the folder location.
4. `Runtime → Run all`. Colab already has every required package.

**Local (Python 3.10–3.13)**
```bash
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group10.ipynb      # then Run All
```

## Data placement
The notebook reads `data/Tetuan City power consumption.csv` (relative path). If the file is missing, it downloads the official UCI archive automatically. See `data/README.md`.

## Run order and expected runtime
Run the notebook top to bottom (`Run all`). It runs strictly in section order:
§0 setup → §2 audit → §3 resample → §4 split → §5 EDA → §6 preprocessing → §7 windows & lookback → §8 baselines → §9 MLP/CNN → §10 grid search → §11 comparison → §12 Stage-1 test report → §13 save & smoke test → §14 conclusion.

| Mode | What it does | Runtime (2-core CPU) |
|---|---|---|
| Full run (`FAST_MODE = False`) | about 30 network trainings (defaults, 24-config grid, 3-seed robustness) | about 10–15 min |
| `FAST_MODE = True` | 3-epoch smoke version of everything; writes to `*/fast_mode/` only | about 1 min |
| Smoke test only | run §0 cells, then §13.2 (reloads saved model + state, predicts from the raw CSV) | seconds |

All training is on CPU with deterministic TensorFlow ops and a fixed seed (4010), so a re-run on the same machine reproduces the numbers exactly. Different CPU types can change results in the last digits.

## Stage checkpoints
| Stage | Lab | Commit hash |
|---|---|---|
| 1 | Lab 6 | *(record after pushing)* |
| 2 | Lab 9 | |
| 3 | Lab 11 | |

## Citation
A. Salam and A. El Hibaoui, *Power Consumption of Tetouan City* [Dataset], UCI Machine Learning Repository, 2018. https://doi.org/10.24432/C5B034
