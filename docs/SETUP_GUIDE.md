# Step-by-step guide: Google Drive, Colab, GitHub and the demo (Stage 2)

The Stage 2 demo is in **Lab 9 (week of Nov 16)**. The same workflow works for Stage 3. A more detailed, click-by-click version of this guide was shared with the group as a Word document.

> **Rule:** `artifacts/run_cache.zip` (and the `artifacts/run_cache/` folder) are generated caches. Keep them in Google Drive only; **never upload them to GitHub** (project brief §7.1). `.gitignore` already excludes them for command-line Git.

---

## Part A: Put the project into Google Drive (one person, 10 min)
1. Unzip the project (Windows: right-click the zip → **Extract All…** → **Extract**). Use the inner folder `AISE4010_Project_Group10` that directly contains the notebook.
2. In https://drive.google.com open **My Drive → 4th yr → Ai4010**. Rename the previous project folder to `AISE4010_Project_Group10_stage1_backup` (right-click → **Rename**).
3. Drag the new `AISE4010_Project_Group10` folder into **Ai4010**. Wait for "uploads complete".
4. Open the new folder → `artifacts` and drag `run_cache.zip` into it.

## Part B: Run the notebook in Colab (15 min)
1. Right-click `AISE4010_Project_Group10.ipynb` → **Open with → Google Colaboratory**.
2. **Runtime → Change runtime type → CPU → Save**.
3. Check the first code cell: `FAST_MODE = False`, `USE_CACHE = True`, `USE_GOOGLE_DRIVE = True`, and `DRIVE_PROJECT_DIR` matches the folder.
4. **Runtime → Run all**; allow Google Drive access (**Connect to Google Drive** → your account → **Continue**).
5. §0.2 must print `Run cache ON: 90 stored runs`. Then wait for the last cell (a few minutes).
6. Check: §13.2 prints `SMOKE TEST PASSED`, §21 prints `STAGE-2 FINALIST: MLP (tuned) ...`, §24.2 prints `STAGE-2 SMOKE TEST PASSED`, and no cell shows a red error.
7. **File → Save**.

Without `run_cache.zip` the notebook still works but retrains all 90 networks (about 2 hours on free Colab).

## Part C: Upload to GitHub, one commit per member (5 min each)
Each member signs in to **their own** GitHub account in Chrome or Edge, opens the repository, clicks **Add file → Upload files**, drags **only their files** from the unzipped folder on their computer (not from Google Drive), pastes the commit message and clicks **Commit changes**.

| Order | Member | Uploads | Commit message |
|---|---|---|---|
| 1 | Luca | `AISE4010_Project_Group10.ipynb`, `requirements.txt`, `.gitignore` | Stage 2: add SimpleRNN/LSTM/GRU and TCN, rolling-origin grid search and finalist selection (notebook §15–§27) |
| 2 | Vishal | folder `artifacts` | Stage 2: add result tables 13–20, Stage-2 checkpoint, run log and predictions |
| 3 | Jack | folder `figures` | Stage 2: add figures 11–18 (screening, TCN probe, folds, HPO, finalist, cost, test) |
| 4 | Dhru | folders `models`, `docs` and `README.md` | Stage 2: add finalist and challenger models, TFLite export, README and docs |

Check afterwards: the notebook renders on GitHub with outputs; the commit list shows four Stage-2 commits from four accounts; `artifacts/` has `stage2_checkpoint.json` and **no** run-cache file.

## Part D: Record the commit hash (required before every demo)
1. Repo page → **commits** link (clock icon). Copy the full hash of the newest Stage-2 commit (copy icon next to the short code).
2. Share it in the group chat and give it to the TA.
3. Write it into the README "Stage checkpoints" table (open `README.md` → pencil icon → edit → **Commit changes**). Add it to the notebook's §27 table at the start of Stage 3 (a commit cannot contain its own hash).

## Part E: Prepare the live explanation (1.5 of the 10 points)
| Member | Owns (Stage 2) |
|---|---|
| Luca | §15 plan and HPO declaration, §16 recurrent family, run cache |
| Jack | §17 TCN (receptive field, causality probe), §18 screening |
| Vishal | §19 folds, §20 grid search, §21 finalist selection |
| Dhru | §22 comparison and cost, §23 test report, §24 checkpoint, §25 deployment, §26 conclusion |

Everyone must know the Stage-2 "core five" in `docs/DEMO_PREP.md`.

## Part F: In the lab
1. Open the notebook from Drive in Colab **before** your slot; run the §0 cells and the §24.2 smoke test.
2. Have the GitHub repo open in another tab, showing the commit hash.
3. Walk through §15 → §26 in order (about 10 minutes); see the demo-flow table in the study guide.

## Optional: Jetson deployment (bonus, brief §10)
The bonus is for the **locked final model** (Stage 3), needs an available device and instructor approval, and must show latency/resource measurements, numerical agreement and an edge-suitability discussion. §25 already exports the finalist to TensorFlow Lite (`models/deployment/*.tflite`) and checks agreement and latency on a laptop CPU.
1. Ask the TA in the lab whether a Jetson is available, which JetPack image it runs, and whether the bonus is approved.
2. Copy the project folder to the Jetson **including `artifacts/run_cache.zip`** (USB stick, or GitHub → green **Code** button → **Download ZIP**, plus the cache zip from Drive).
3. The notebook's §0 cells import TensorFlow, so the Jetson needs NVIDIA's TensorFlow build for its JetPack version (NVIDIA guide: "Installing TensorFlow for Jetson Platform"; the TA's image may already have it). Then: `python3 -m pip install pandas scikit-learn matplotlib jupyter`.
4. Start `jupyter notebook`, open the project notebook and run all cells (with the run cache nothing is retrained, so this takes minutes). §25 then measures Table 21 on the device; record memory use with `tegrastats` in a second terminal.
5. In Stage 3, repeat this for the locked final model and add a short edge-suitability paragraph to the notebook.

## If something fails
| Symptom | Fix |
|---|---|
| §0.2 prints "no run_cache.zip found" | `run_cache.zip` is not in the project's `artifacts` folder in Drive. Upload it there and run again |
| `FileNotFoundError ... Tetuan City power consumption.csv` | `data/` missing in Drive or `DRIVE_PROJECT_DIR` wrong |
| Session disconnected | Reconnect → Runtime → Run all; finished runs reload from the cache |
| Error in §25 (optional deployment) | set `RUN_DEPLOYMENT_EXPORT = False` in that cell and continue |
| Smoke test "prediction mismatch" | run all cells again in one session |
