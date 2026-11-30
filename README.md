# AISE 4010 Course Project, Group 10: Day-ahead load forecasting for Tetouan City (Zone 1)

**Group 10:** Dhru Lad · Vishal Chauhan · Jack Ryan · Luca D'Agostino
**Course:** AISE 4010 Deep Learning for Time Series (Western University, Fall 2026)
**Dataset:** #3 Tetouan City Power, [UCI ML Repository #849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city) (CC BY 4.0)
**Status:** final submission (Stage 3, Lab 11): every model family (baselines, MLP, CNN, SimpleRNN/LSTM/GRU, TCN, Transformer) under one protocol, Bayesian HPO on rolling-origin folds, a locked final model evaluated once on the test block, time/frequency, failure, fairness, uncertainty and robustness analysis, an additional hour-ahead study (60–180 h window, 1-h horizon), Lecture-10 uncertainty estimates (Monte Carlo dropout, a deep ensemble) and a holiday-calendar input test, and an in-lab on-device run of the locked model on an NVIDIA Jetson Orin Nano Super.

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
| Model selection | mean validation RMSE over 3 rolling-origin folds inside train + validation; within 1% → fewer parameters |
| Metrics | RMSE (primary), MAE, MAPE, MASE, bias, RMSE by horizon, % improvement over seasonal naive and Ridge |

## Final result
The locked final model is a small **MLP tuned by Bayesian optimisation** (TPE with fold-wise pruning, 48 trials; §29): one hidden layer of 47 units, dropout 0.49, the seasonal-naive anchor (it learns a correction to yesterday's profile), 12,479 parameters. It had the lowest mean validation RMSE over three rolling-origin folds of all eight candidate networks (1,658 kW; Ridge 1,684, Transformer 1,754 kW). On the untouched test block, evaluated once after the lock (§31), it reaches **RMSE 1,132 kW (MAPE 2.93%, MASE 0.62)**: 22.6% better than the seasonal naive and equal to Ridge; the screened Transformer (1,109 kW), the tuned GRU (1,127 kW), Ridge (1,130 kW) and the final model are statistically tied (moving-block bootstrap). Its test error grows with lead time, from 857 kW one hour ahead to a peak of 1,274 kW at 19 h (Table 40a); scored only on the 71 forecasts issued at midnight, one per test day (the operational day-ahead view, Table 40b, §36.5), it is 1,134 kW, the same as over all origins. The main failure regime is an early-winter over-forecast (bias −501 kW, −1,641 kW on public holidays) caused by a learned pull toward the training-level average (§33). An additional hour-ahead model (96-h window, 1-h horizon, §34.4) cuts the next-hour holiday over-forecast from −472 to −158 kW, but rolled forward to a whole day it is 3.2% worse than the locked model on validation, so it suits intraday updates and the final model is unchanged. Following Lecture 10 (§34.5), the model's own uncertainty is far too small on its own: the 95% band from Monte Carlo dropout covers 66% of the test hours and a 5-model ensemble 32%, while adding the data (aleatoric) part gives 98% (83% on holidays). A future-known holiday calendar as input (§34.6) cuts the test holiday over-forecast from −1,641 to −175 kW but is 5.3% worse on validation, so it is not adopted. The model runs as a 48-kB NumPy program in well under 0.1 ms per forecast on the training CPU; on an NVIDIA Jetson Orin Nano Super (lab run, 23 Nov 2026, MAXN SUPER, CPU only) the same program (`jetson/jetson_forecast.py`) ran the identical model files, reproduced every test forecast and the test RMSE (1,131.8 kW), and needed 0.047 ms per forecast on one of its six CPU cores, with the whole board at 4.85 W idle and 6.03 W while forecasting (Table 34). Conclusion of the lab run (§35.3, Table 39, Fig. 31): the model is ready for edge deployment; the remaining risk is the data pipeline (same inputs and scaler, checks for stuck readings), not the hardware.

| Stage | Selection evidence | Selected model | Test RMSE (reporting only) |
|---|---|---|---|
| 1 | hold-out validation block, 3 seeds | MLP, 256 units, dropout 0.2, seasonal-naive anchor | MLP 1,189 kW · Ridge 1,130 kW · seasonal naive 1,463 kW |
| 2 | mean RMSE over 3 rolling-origin folds, 1% parsimony rule | the same MLP (fold mean 1,666 kW) | MLP 1,189 kW · tuned GRU 1,127 kW · Ridge 1,130 kW |
| 3 (final) | TPE HPO (48 trials, 89 fold fits) + mean RMSE over 3 rolling-origin folds, 1% parsimony rule; lock with SHA-256 before the test | MLP (TPE-tuned): 1 × 47 units, dropout 0.49, anchor, 12,479 parameters (fold mean 1,658 kW) | **final MLP 1,132 kW** · Transformer 1,109 kW · tuned GRU 1,127 kW · Ridge 1,130 kW · seasonal naive 1,463 kW (top four tied within bootstrap noise) |

## Repository layout
| Path | Content |
|---|---|
| `AISE4010_Project_Group10.ipynb` | **The single authoritative artifact.** All code, figures and tables (Stages 1–3, §0–§37), executed with outputs |
| `requirements.txt` | bounded dependencies |
| `data/README.md` | data source, licence, checksum, placement |
| `data/Tetuan City power consumption.csv` | raw data (4 MB, CC BY 4.0). The notebook downloads it automatically if missing |
| `models/final_model.keras` | the **locked final model** (§30.2; its SHA-256 is in `artifacts/final_lock.json`) |
| `models/` (other) | Stage-1 and Stage-2 models, the Transformer screening model, the Ridge baseline (`.joblib`) |
| `models/deployment/` | the final model as TensorFlow Lite (float32, float16, int8 dynamic range); the Stage-2 finalist's TFLite files |
| `artifacts/` | preprocessing state, `final_lock.json`, `final_checkpoint.json`, all result tables (CSV, same numbers as in the notebook; Table 40 = test RMSE by lead time and the midnight-issued forecasts, §36.5), HPO trials, run log, predictions, environment; `jetson/` = the Jetson results (`jetson_results.json`, its log, the raw `tegrastats.log` and a terminal screenshot of the run) and the same check on the training machine (`host_results.json`) |
| `figures/` | the notebook's figures as PNG (Fig. 0 to Fig. 31, same numbers as in the notebook and the report); the `*_print.png` files are print-size versions (IEEE column or page width, 300 dpi) of the panels the report prints: Fig. 2, Fig. 21 (a), Fig. 23 (b) and Fig. 25 (a, c) (§36.4) |
| `jetson/` | the device package written by §35: `jetson_forecast.py` (needs only Python 3 + NumPy), the final model and the Transformer as NumPy programs, the test bundle (windows + Keras forecasts), the TFLite files, a SHA-256 manifest and a README |
| `docs/SETUP_GUIDE.md` | Google Drive, Colab, GitHub, Jetson and demo-day workflow |
| `docs/DEMO_PREP.md` | likely questions with answers (Stages 1–3) |
| `docs/ROADMAP_STAGE2_STAGE3.md` | the Stage-3 plan as written at the Stage-2 checkpoint (record) |

## Setup
**Google Colab (recommended, same as the labs)**
1. Put this whole folder in Google Drive, e.g. `My Drive/4th yr/Ai4010/AISE4010_Project_Group10`.
2. Optional but recommended: put `run_cache.zip` (shared separately; never committed) into the folder's `artifacts/` sub-folder. With it, a full run takes a few minutes instead of several hours.
3. Open `AISE4010_Project_Group10.ipynb` with Google Colaboratory.
4. In the first code cell check `USE_GOOGLE_DRIVE = True` and that `DRIVE_PROJECT_DIR` matches the folder location.
5. `Runtime → Run all`. Colab has every required package except Optuna and the LiteRT runtime, which the notebook installs itself (§27, §35; internet needed once).

**Local (Python 3.10–3.13)**
```bash
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group10.ipynb      # then Run All
```

**On-device benchmark (NVIDIA Jetson Orin Nano Super):** done in the lab on 23 Nov 2026. Its results are in `artifacts/jetson/` and the notebook reads them from there, so the device is not needed to re-run the notebook. To repeat the run, see `jetson/README.md` and `docs/SETUP_GUIDE.md` Part G; the device needs only Python 3 and NumPy (LiteRT is optional, for the TFLite files).

## Data placement
The notebook reads `data/Tetuan City power consumption.csv` (relative path). If the file is missing, it downloads the official UCI archive automatically. See `data/README.md`.

## Run order and expected runtime
Run the notebook top to bottom (`Run all`). It runs strictly in section order:

* **Stage 1:** §0 setup → §1 problem & contract (Fig. 0 pipeline) → §2 audit → §3 resample → §4 split → §5 EDA → §6 preprocessing → §7 windows & lookback → §8 baselines → §9 MLP/CNN → §10 grid search → §11 comparison → §12 Stage-1 test report → §13 save & smoke test → §14 conclusion
* **Stage 2:** §15 plan → §16 recurrent family → §17 TCN → §18 screening → §19 rolling-origin folds → §20 grid search → §21 finalist → §22 comparison & cost → §23 Stage-2 test report → §24 checkpoint & smoke test → §25 edge export → §26 conclusion
* **Stage 3:** §27 plan & HPO declaration → §28 Transformer → §29 Bayesian HPO → §30 final selection & lock → §31 final test → §32 time/frequency → §33 failure regime & fairness → §34 reliability (incl. §34.4 hour-ahead study, §34.5 uncertainty, §34.6 holiday input) → §35 Jetson deployment (incl. §35.3 conclusions of the lab run) → §36 final checkpoint, smoke test & conclusion (incl. §36.4 print-size report figures, §36.5 lead time & midnight-issued forecasts) → §37 contribution log & references

| Mode | What it does | Runtime |
|---|---|---|
| Full run with the run cache (`USE_CACHE = True` and `artifacts/run_cache.zip` present) | reloads all 210 finished training runs; every table, figure, test report and checkpoint is recomputed | a few minutes on Colab (about 1.5 min on our 2-core CPU) |
| Full run without the cache | trains all 210 networks | about 2.5 h on a 2-core CPU; roughly twice that on free Colab |
| `FAST_MODE = True` | short smoke version of everything (tiny budgets, so its numbers are meaningless); writes to `*/fast_mode/` only | about 7–9 min on a 2-core CPU |
| Smoke tests only | run the §0 cells, then §13.2, §24.2 or **§36.2 (final model)**: reload the saved model + state and predict from the raw CSV | seconds |

All training is on CPU with deterministic TensorFlow ops and a fixed seed (4010), so a re-run on the same machine reproduces the numbers exactly (checked: retraining the final model without the cache gives the same validation RMSE and best epoch); different CPU types can change the last digits. The lock (`artifacts/final_lock.json`, `models/final_model.keras`) is written once; later runs verify it instead of rewriting it. With the cache, the Stage-3 HPO re-enqueues the recorded trial sequence (`artifacts/table25_hpo_trials_stage3.csv`), so a different Optuna version cannot change the search. The run cache (`artifacts/run_cache/`, packed as `run_cache.zip`) is a generated file and is git-ignored, as the project brief requires.

## Stage checkpoints
| Stage | Lab | Commit hash | Date |
|---|---|---|---|
| 1 | Lab 6 | f846ad32a88df6f9e000a48cf2ac6cf22f7732d0 | 10/25/2026 |
| 2 | Lab 9 | 2067339f9ec8ee48d8c360efe1165538e3712294 | 11/16/2026 |
| 3 (final) | Lab 11 | this commit (a commit cannot contain its own hash) | 11/29/2026 |

The Stage-1 and Stage-2 checkpoints are the commits that were on GitHub at Lab 6 and Lab 9. The history was later grouped by stage (`docs/SETUP_GUIDE.md`, Part C), so these two commits are not on `main`; the tags `stage1-checkpoint` and `stage2-checkpoint` keep them in the repository.

## Citation
A. Salam and A. El Hibaoui, *Power Consumption of Tetouan City* [Dataset], UCI Machine Learning Repository, 2018. https://doi.org/10.24432/C5B034
