# Step-by-step guide: GitHub, Colab, and the Stage 1 demo

Your Stage 1 demo is in **Lab 6 (week of Oct 26)**. Do Parts A–D before your lab session. Every click is spelled out; no prior experience is assumed.

---

## Part A: Create the GitHub repository (one person, about 10 min)

1. **Every member** needs a GitHub account. Go to https://github.com/signup if you don't have one, and send your username to the group chat.
2. The repo owner (say Dhru) signs in to https://github.com, clicks the **+** in the top-right corner → **New repository**.
3. Fill in:
   * Repository name: `AISE4010_Project_Group10`
   * Visibility: **Private**
   * Leave "Add a README", ".gitignore" and "license" **unticked** (we already have these files).
   * Click **Create repository**.
4. Add your teammates: on the repo page click **Settings** (top bar) → **Collaborators** (left menu) → **Add people** → type each teammate's username → **Add**. Each teammate must accept the email invitation.
5. Later, add the TA and instructor the same way once you have their GitHub usernames. They **must** have access before Dec 9.

## Part B: Upload the project files (about 5 min)

1. Unzip `AISE4010_Project_Group10.zip` on your computer. You get a folder `AISE4010_Project_Group10` containing the notebook, `README.md`, `requirements.txt`, `.gitignore`, and the folders `data/`, `models/`, `artifacts/`, `figures/` and `docs/`.
   * **Mac:** `.gitignore` is hidden. Press `Cmd + Shift + .` in Finder to show hidden files.
   * **Windows:** File Explorer → View → tick **Hidden items**.
2. On your new (empty) repo page, click the link **"uploading an existing file"**.
3. Open the unzipped folder, select **everything inside it** (not the folder itself) and **drag** it onto the GitHub upload area. Use Chrome or Edge, which upload sub-folders correctly. Wait until every file is listed.
4. In "Commit changes", write a message such as `Stage 1: data audit, split, baselines, MLP, CNN, grid search` → choose **Commit directly to the main branch** → **Commit changes**.
5. Check the repo page shows `data/`, `models/`, `artifacts/`, `figures/`, `docs/` and the notebook. Click the notebook: GitHub renders it with all outputs and figures.

> **Individual marks depend on Git history.** Each member must make their *own* commits under their *own* account. Part E lists genuine contributions each member can make for Stage 1. GitHub's web editor works fine for this: open a file → pencil icon → edit → **Commit changes**.

## Part C: Run the notebook in Google Colab (each member should do this once, about 20 min)

Re-running on Colab confirms the pipeline works on the course platform. It also means a TA's "re-run this cell" request behaves exactly like your committed notebook.

1. Go to https://drive.google.com → open `My Drive` → `4th yr` → `Ai4010` (the folder from your labs).
2. Drag the whole unzipped `AISE4010_Project_Group10` folder into it. Wait for "Upload complete".
3. Open the folder, right-click `AISE4010_Project_Group10.ipynb` → **Open with** → **Google Colaboratory**.
4. In the **first code cell** (§0.1), change `USE_GOOGLE_DRIVE = False` to `USE_GOOGLE_DRIVE = True`. Check that `DRIVE_PROJECT_DIR` matches where you put the folder. The default is `/content/drive/MyDrive/4th yr/Ai4010/AISE4010_Project_Group10`.
5. Menu **Runtime → Change runtime type** → **CPU** → Save. The notebook forces CPU anyway, for reproducibility.
6. Menu **Runtime → Run all**. When asked "Permit this notebook to access your Google Drive files?", click **Connect to Google Drive** and allow access.
7. Wait about 10–20 minutes. The grid-search cell (§10) takes the longest. Don't close the tab.
8. Scroll to §13.2: it must print **`SMOKE TEST PASSED`**. Read §14's printed conclusion.
9. Save: **File → Save** (saves to Drive, with outputs). Because you worked in Drive, the new `models/`, `artifacts/` and `figures/` files are already in your Drive folder.
10. Put the Colab-executed version on GitHub:
    * In Colab: **File → Download → Download .ipynb**.
    * On GitHub: repo page → **Add file → Upload files** → drop the downloaded notebook (same file name, so it replaces the old one). Also upload the `artifacts/`, `figures/` and `models/` folders from Drive (download them from Drive first: right-click folder → Download).
    * Commit message: `Re-run Stage 1 notebook on Colab (CPU)`.

Your numbers on Colab may differ slightly (in the last digits) from the version in the zip, because CPUs differ. That's expected. The notebook's printed conclusions are computed from whatever run they're in, so the text never contradicts the tables.

**Quick check without retraining (seconds):** run the four §0 cells, then jump to §13.2 (smoke test). This needs `USE_GOOGLE_DRIVE = True` and the folder in Drive.

**If something fails:**
| Symptom | Fix |
|---|---|
| `FileNotFoundError ... Tetuan City power consumption.csv` | The `data/` folder is missing from the Drive project folder, or `DRIVE_PROJECT_DIR` is wrong. Fix the path, or let the notebook download the data (it needs internet). |
| `ModuleNotFoundError` | Run `!pip install -r requirements.txt` in a new cell, then **Runtime → Restart session** and Run all. |
| The run stops partway / session disconnected | Colab free sessions time out when idle. Keep the tab in front and re-run. Set `FAST_MODE = True` to check everything in about 1 minute first. |
| Smoke test fails with "prediction mismatch" | You loaded models from a different run. Run all cells again in one session so models and state are saved together. |

## Part D: Record the commit hash (required before every demo)

1. On the GitHub repo page, click the **clock icon / "N commits"** link (top-right of the file list).
2. The newest commit is at the top. Click the **copy icon** next to its short code (e.g. `a1b2c3d`). That copies the full 40-character hash.
3. Paste it into your group chat and onto the paper or laptop you'll bring to the lab, and give it to the TA.
4. You cannot write a commit's own hash inside that commit (changing the file creates a new commit). Record the Stage 1 hash in the notebook's §15 table and the README **in your next commit**, e.g. at the start of Stage 2.

## Part E: Split the work and prepare the live explanation (1 point of 5, and every member is questioned)

Suggested split. Each member owns some sections, makes a genuine commit about them, and can explain them without notes:

| Member | Owns (sections) | A genuine commit they can make |
|---|---|---|
| Member 1 | §1–§3: problem definition, audit, resampling | create the repo (Part A), fill in the contribution log row, add the Stage 1 hash to README later |
| Member 2 | §4–§7: split, imputer, scaler, windows, lookback | re-run on Colab (Part C) and commit the executed notebook + artifacts |
| Member 3 | §8 + §11: metrics, baselines, comparison | rewrite the §8/§11 interpretation paragraphs in your own words after reading the tables |
| Member 4 | §9–§10 + §14: MLP, CNN, grid search, conclusion | rewrite the §14 conclusion/risk paragraph in your own words; double-check the grid table |

Everyone should still be able to answer the "core five" questions in `docs/DEMO_PREP.md`: target, horizon/lookback, split and leakage control, best model and by how much, the unresolved risk.

## Part F: In the lab (demo day)

1. Open the notebook from Drive in Colab **before** your slot. Run §0 cells and §13.2 so a live re-run works instantly.
2. Also have the GitHub repo open in a browser tab, showing the commit hash.
3. Walk the TA through it in order: problem (§1) → audit & EDA (§2–§5, Figs. 1–5) → split & windows (§4, §7, Fig. 2, Fig. 6, Table 6) → baselines (Table 7) → MLP/CNN (Fig. 7) → grid search (Tables 8–9, Fig. 8) → comparison & cost (Table 10, Fig. 9) → test report (Table 11, Fig. 10) → conclusion & risk (§14).
4. If the TA asks for a small live change, see "Live modifications" in `DEMO_PREP.md`.
