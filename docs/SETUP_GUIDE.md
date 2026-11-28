# Step-by-step guide: Google Drive, Colab, Jetson, GitHub and the final demo

The final demo is in **Lab 11 (week of Nov 30)**; the report and the final repository are due **Dec 9, 2026, 11:59 PM**. A more detailed, click-by-click version of this guide was shared with the group as a Word document.

> **Rule:** `artifacts/run_cache.zip` (and `artifacts/run_cache/`) are generated caches. Keep them in Google Drive only; **never upload them to GitHub** (project brief §7.1). `.gitignore` already excludes them.

---

## Part A: Put the project into Google Drive (one person, 10 min)
1. Unzip the project (Windows: right-click the zip → **Extract All…** → **Extract**). Use the inner folder `AISE4010_Project_Group10` that directly contains the notebook.
2. In https://drive.google.com open **My Drive → 4th yr → Ai4010**. Rename the previous project folder to `AISE4010_Project_Group10_stage2_backup` (right-click → **Rename**).
3. Drag the new `AISE4010_Project_Group10` folder into **Ai4010**. Wait for "uploads complete".
4. Open the new folder → `artifacts` and drag `run_cache.zip` into it.

## Part B: Run the notebook in Colab (15 min)
1. Right-click `AISE4010_Project_Group10.ipynb` → **Open with → Google Colaboratory**.
2. **Runtime → Change runtime type → CPU → Save**.
3. Check the first code cell: `FAST_MODE = False`, `USE_CACHE = True`, `USE_GOOGLE_DRIVE = True`, and `DRIVE_PROJECT_DIR` matches the folder.
4. **Runtime → Run all**; allow Google Drive access (**Connect to Google Drive** → your account → **Continue**).
5. §0.2 must print `Run cache ON: … stored runs`. §27 installs Optuna and §35 the LiteRT runtime (internet needed once). Wait for the last cell (about 10 minutes).
6. Check: `SMOKE TEST PASSED` (§13.2), `STAGE-2 SMOKE TEST PASSED` (§24.2), `LOCKED: …` (§30.2), Table 28 (§31), `FINAL SMOKE TEST PASSED` (§36.2), and no red error.
7. **File → Save**.

Without `run_cache.zip` the notebook still works but retrains every network (several hours on free Colab).

## Part C: Upload to GitHub, one commit per member (5 min each)
Each member signs in to **their own** GitHub account in Chrome or Edge, opens the repository, clicks **Add file → Upload files**, drags **only their files** from the unzipped folder on their computer (not from Google Drive), pastes the commit message and clicks **Commit changes**.

| Order | Member | Uploads | Commit message |
|---|---|---|---|
| 1 | Luca | `AISE4010_Project_Group10.ipynb`, `requirements.txt`, `.gitignore` | Stage 3: add Transformer, Bayesian HPO, locked final test, analysis and Jetson deployment (notebook §27–§37) |
| 2 | Vishal | folder `artifacts` | Stage 3: add HPO trials, final selection, lock, final test, analysis and deployment tables (22–39), Jetson results, final checkpoint |
| 3 | Jack | folders `figures` and `docs` | Stage 3: add figures 0 and 19–31 and update the docs |
| 4 | Dhru | folders `models`, `jetson` and `README.md` | Stage 3: add the locked final model, deployment exports, Jetson benchmark and README |

Check afterwards: the notebook renders on GitHub with outputs; the commit list shows four Stage-3 commits from four accounts; `artifacts/` has `final_lock.json` and **no** run-cache file.

## Part D: Record the final commit hash (required before the demo and for the submission)
1. Repo page → **commits** link (clock icon). Copy the full hash of the newest Stage-3 commit (copy icon next to the short code).
2. Put it into the README "Stage checkpoints" table (open `README.md` → pencil icon → edit → **Commit changes**).
3. That README commit is now the newest commit: give **its** hash to the TA in Lab 11 and submit it on Dec 9.

## Part E: Prepare the live explanation (2 of the 15 points)
| Member | Owns (Stage 3) |
|---|---|
| Luca | §27 plan and HPO declaration, §28 Transformer, §34 reliability (incl. §34.4 hour-ahead study, §34.5 MC dropout and deep ensemble, §34.6 holiday input) |
| Vishal | §29 Bayesian HPO, §30 final selection and lock |
| Jack | §32 time/frequency, §33 failure regime and fairness, §37 contribution log |
| Dhru | §31 final test, §35 Jetson deployment, §36 final checkpoint, smoke test and conclusion |

Everyone must know the "core six" in `docs/DEMO_PREP.md` and be able to defend any section.

## Part F: In the lab
1. Open the notebook from Drive in Colab **before** your slot; run the §0 cells and the §36.2 smoke test.
2. Have the GitHub repo open in another tab, showing the final commit hash.
3. Walk through the notebook in the order of the presentation map at the top of the notebook (brief §6.1). No slides.

## Part G: On-device check on the NVIDIA Jetson Orin Nano Super (bonus, brief §10)
> **Status: done.** The lab run of 23 Nov 2026 is final. Its files (`jetson_results.json`, `jetson_results_log.txt`, `tegrastats.log`, `jetson_run_terminal.png`) are in `artifacts/jetson/`, and the notebook reads them: Table 34, Fig. 27 and the conclusions of §35.3 (Table 39, Fig. 31). Nothing more is needed on the device; the steps below are kept as the record of how the run was done.

The bonus is for the **locked final model**, needs an available device and instructor approval, and must show latency/resource measurements, numerical agreement and an edge-suitability discussion. §35 has already written everything the device needs into the `jetson/` folder: a NumPy-only program (`jetson_forecast.py`), the final model and the Transformer as NumPy programs, the test bundle and the TFLite files. No TensorFlow and no installation are needed on the Jetson, exactly as in Lab 6.

1. **Connect as in Lab 6:** Windows laptop → Settings → Network & internet → Mobile hotspot → Properties → Edit: name `AISE-ORINNANO-<N>` (from the Jetson's sticker), password as given by the TA; turn the hotspot on and power saving off. Power on the Jetson; its IP (`192.168.137.x`) appears in the hotspot's device list.
2. **Copy the folder** (PowerShell on the laptop, inside the unzipped project folder): `scp -r jetson aise4010@192.168.137.x:group10_jetson`
3. **Run it** (SSH): `ssh aise4010@192.168.137.x`, then
   ```bash
   cd group10_jetson
   sudo -v
   python3 jetson_forecast.py --power
   ```
   It prints the agreement with Keras, the test RMSE and the latency of each model, then the board power (about 2 minutes). Optional: in a second SSH window run `sudo tegrastats` while `python3 jetson_forecast.py --long 20000` runs, and take a photo.
4. **Copy the results back** (PowerShell, in the project's `artifacts\jetson` folder): `scp aise4010@192.168.137.x:group10_jetson/jetson_results.json aise4010@192.168.137.x:group10_jetson/jetson_results_log.txt .`
5. **Shut down** (SSH): `sudo shutdown -h now`; wait for the fan to stop, unplug, turn the hotspot off.
6. Put `jetson_results.json` and `jetson_results_log.txt` into `artifacts/jetson/` in Drive too, re-run the notebook in Colab: §35 adds the Jetson rows to Table 34 and Fig. 27. Download the re-run notebook (**File → Download → Download .ipynb**) and the changed files (`figures/fig27_deployment.png`, `artifacts/table34_deployment.csv`, `artifacts/jetson/host_results.json`, `artifacts/jetson/host_results_log.txt`) into the unzipped folder, replacing the old ones. Then upload to GitHub (Part C) and record the new hash (Part D).

With a monitor and keyboard instead of SSH: copy the `jetson` folder with a USB stick, open a terminal (Ctrl + Alt + T) in it and run the same commands as in step 3.

## If something fails
| Symptom | Fix |
|---|---|
| §0.2 prints "no run_cache.zip found" | `run_cache.zip` is not in the project's `artifacts` folder in Drive. Upload it there and run again |
| `FileNotFoundError ... Tetuan City power consumption.csv` | `data/` missing in Drive or `DRIVE_PROJECT_DIR` wrong |
| §27 cannot install Optuna | Colab had no internet for a moment: run again, or add a cell with `!pip install optuna` |
| Session disconnected | Reconnect → Runtime → Run all; finished runs reload from the cache |
| Error in §35 | add a cell with `!pip install ai-edge-litert`, run it, then run §35 again |
| Smoke test "prediction mismatch" | run all cells again in one session |
| Jetson: `ssh` says the host identification has changed | run `ssh-keygen -R 192.168.137.x` on the laptop and connect again |
| Jetson: "tegrastats could not be started" | run `sudo -v` first (enter the password), then the program again; or skip `--power` |
