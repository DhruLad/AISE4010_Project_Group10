# AISE 4010 Course Project, Group 10: Day-ahead load forecasting for Tetouan City (Zone 1)

**Group 10:** Dhru Lad · Vishal Chauhan · Jack Ryan · Luca D'Agostino
**Course:** AISE 4010 Deep Learning for Time Series (Western University, Fall 2026)
**Dataset:** #3 Tetouan City Power, [UCI ML Repository #849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) (CC BY 4.0)
**Current checkpoint:** Stage 2 (Lab 9): recurrent family (SimpleRNN, LSTM, GRU), TCN, grid search on rolling-origin folds, finalist selection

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
| Model selection (Stage 2) | mean validation RMSE over 3 rolling-origin folds inside train + validation; within 1% → fewer parameters |
| Metrics | RMSE (primary), MAE, MAPE, MASE, bias, RMSE by horizon, % improvement over seasonal naive and Ridge |

## Repository layout
| Path | Content |
|---|---|
| `AISE4010_Project_Group10.ipynb` | **The single authoritative artifact.** All code, figures and tables, executed with outputs |
| `requirements.txt` | bounded dependencies |
| `data/README.md` | data source, licence, checksum, placement |
| `data/Tetuan City power consumption.csv` | raw data (4 MB, CC BY 4.0). The notebook downloads it automatically if missing |
| `models/` | Stage-1 models, Stage-2 models (`stage2_finalist.keras`, tuned challenger, best screening model per new family), Ridge baseline (`.joblib`) |
| `models/deployment/` | optional edge export of the Stage-2 finalist (TensorFlow Lite, float32 and float16) |
| `artifacts/` | preprocessing state (`preprocessing_state.json`), Stage-2 checkpoint (`stage2_checkpoint.json`), all result tables (CSV), run log, predictions, environment |
| `figures/` | the notebook's figures saved as PNG (same Fig. numbers as in the notebook) |
| `docs/ROADMAP_STAGE2_STAGE3.md` | what stays fixed, lessons from Stages 1–2, plan and starter code for Stage 3 |
| `docs/SETUP_GUIDE.md` | GitHub + Colab workflow and demo-day checklist |
| `docs/DEMO_PREP.md` | likely TA questions with answers (Stages 1 and 2) |

## Setup
**Google Colab (recommended, same as the labs)**
1. Put this whole folder in Google Drive, e.g. `My Drive/4th yr/Ai4010/AISE4010_Project_Group10`.
2. Optional but recommended: put `run_cache.zip` (shared separately; never committed) into the folder's `artifacts/` sub-folder. With it, a full run takes a few minutes instead of about 2 hours.
3. Open `AISE4010_Project_Group10.ipynb` with Google Colaboratory.
4. In the first code cell check `USE_GOOGLE_DRIVE = True` and that `DRIVE_PROJECT_DIR` matches the folder location.
5. `Runtime → Run all`. Colab already has every required package.

**Local (Python 3.10–3.13)**
```bash
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group10.ipynb      # then Run All
```

## Data placement
The notebook reads `data/Tetuan City power consumption.csv` (relative path). If the file is missing, it downloads the official UCI archive automatically. See `data/README.md`.

## Run order and expected runtime
Run the notebook top to bottom (`Run all`). It runs strictly in section order:

* **Stage 1:** §0 setup → §2 audit → §3 resample → §4 split → §5 EDA → §6 preprocessing → §7 windows & lookback → §8 baselines → §9 MLP/CNN → §10 grid search → §11 comparison → §12 Stage-1 test report → §13 save & smoke test → §14 Stage-1 conclusion
* **Stage 2:** §15 plan (declared before results) → §16 recurrent family → §17 TCN → §18 screening → §19 rolling-origin folds → §20 grid search → §21 finalist selection → §22 comparison & cost → §23 Stage-2 test report → §24 checkpoint & smoke test → §25 optional edge export → §26 conclusion → §27 contribution log

| Mode | What it does | Runtime |
|---|---|---|
| Full run with the run cache (`USE_CACHE = True` and `artifacts/run_cache.zip` present) | reloads all 90 finished training runs; every table, figure, test report and the checkpoint is recomputed | 1–3 min |
| Full run without the cache | trains 90 networks (Stage-1 defaults, grid and seeds; Stage-2 screening, 36-fit grid search, fold comparison, seeds) | about 1 h on a 2-core CPU; about 2 h on free Colab |
| `FAST_MODE = True` | 3-epoch smoke version of everything; writes to `*/fast_mode/` only | about 5 min |
| Smoke tests only | run the §0 cells, then §13.2 (Stage-1 finalist) or §24.2 (Stage-2 finalist): reload the saved model + state and predict from the raw CSV | seconds |

All training is on CPU with deterministic TensorFlow ops and a fixed seed (4010), so a re-run on the same machine reproduces the numbers exactly. Different CPU types can change results in the last digits. The run cache (`artifacts/run_cache/`, packed as `run_cache.zip`) is a generated file and is git-ignored, as the project brief requires.

## Results so far (validation decides, test only reports)
| Stage | Selection evidence | Finalist | Test RMSE (reporting only) |
|---|---|---|---|
| 1 | hold-out validation block, 3 seeds | MLP, 256 units, dropout 0.2, seasonal-naive anchor (val RMSE 1,349 kW) | MLP 1,189 kW · Ridge 1,130 kW · seasonal naive 1,463 kW |
| 2 | mean RMSE over 3 rolling-origin folds, 1% parsimony rule | the same MLP (fold mean 1,666 kW; Ridge 1,684; tuned GRU 1,766) | MLP 1,189 kW · tuned GRU 1,127 kW · Ridge 1,130 kW |

New in Stage 2: SimpleRNN, LSTM, GRU and TCN under the same protocol; a 36-fit GRU grid search (units × readout × anchor); every family compared on the same folds with parameters, training time and inference time; the Stage-2 checkpoint (`models/stage2_finalist.keras`, `artifacts/stage2_checkpoint.json`) with a smoke test; and an optional TensorFlow Lite export for an edge device.

## Stage checkpoints
| Stage | Lab | Commit hash |
|---|---|---|
| 1 | Lab 6 | f846ad32a88df6f9e000a48cf2ac6cf22f7732d0 |
| 2 | Lab 9 | 2067339f9ec8ee48d8c360efe1165538e3712294 |
| 3 | Lab 11 | |

## Citation
A. Salam and A. El Hibaoui, *Power Consumption of Tetouan City* [Dataset], UCI Machine Learning Repository, 2018. https://doi.org/10.24432/C5B034
