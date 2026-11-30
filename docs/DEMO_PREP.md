# Demo prep: likely TA questions and how to answer them (Stages 1–3)

"Live explanation" is worth 1 of the 5 Stage-1 points, and the TA can question **any** member about **any** part. Every member should be able to answer the *core five* without notes. The numbers below come from the committed run. If you re-run on Colab, check them against your Tables 7–12 (they may differ in the last digits).

## The core five (everyone)
1. **What do you predict?** The next 24 hourly values of Zone 1 electricity load (kW) in Tetouan, Morocco. Each forecast is made at every hour from the previous 48 hours of load plus calendar features: a day-ahead forecast.
2. **Why hourly, why 24 h, why 48 h?** Hourly is the resolution of day-ahead scheduling and removes 10-min noise. A 24-h horizon matches next-day planning. The lookback L=48 (two daily cycles) came from candidates {24, 48, 168}, scored with Ridge on validation. 48 was within 1% of 168 at a third of the inputs, so our pre-declared parsimony rule (shortest L within 2% of the best) picked it.
3. **How do you avoid leakage?** Chronological 60/20/20 split on whole days; the scaler and imputer are fitted on train only; forward-fill only (no back-fill or interpolation); windows built inside each block; every choice (lookback, Ridge α, early stopping, grid search) uses validation only; test is evaluated once, for reporting.
4. **What's your best model and by how much?** On validation, the tuned MLP with the seasonal-naive anchor: RMSE ≈ 1349 kW. That is ≈ 23% better than seasonal naive and ≈ 3% better than Ridge, and the margin is bigger than the seed spread (±9 kW). On test, Ridge was best (1130 vs 1189 kW). Both beat seasonal naive by about 19–23%.
5. **What's the unresolved risk?** Seasonal regime shift: the validation block (Aug–Oct) didn't represent the test block (late Oct–Dec). On test all networks over-forecast in Nov–Dec (Table 12), and the worst weeks contain holidays (Eid al-Adha in validation, Mawlid in test). Next: rolling-origin validation, bias tracking, a holiday flag.

## Data & EDA (§1–§5)
| Question | Answer |
|---|---|
| Why Zone 1 and not total or Zone 3? | Zone 1 is the largest zone and has the most stable level across the year. Zone 3 rises about 60% from January to July (tourism), a regime that one year of data with a chronological split cannot teach (Fig. 4a). |
| Unit? | kW (UCI lists none; kW is the unit used in the literature for this dataset). The hourly mean = average power over the hour = kWh used in that hour. |
| Why mean and not sum when resampling? | Power is a rate. The mean keeps the unit (kW); the sum of six 10-min readings has no physical meaning. |
| What did the audit find? | 52,416 regular 10-min rows; no gaps, duplicates, NaNs or non-positive values; longest flat run is 3 rows; 31 Dec 2017 is missing from the file (364 days). |
| Then why an imputer? | So the pipeline is correct for any input. It is causal (forward-fill), fitted on train (median fallback), and imputed targets would be excluded from scoring. |
| What's the DST check? | Morocco changed clocks 4 times in 2017. If timestamps followed local time, 26 Mar would lose an hour and sunrise would jump about 1 h. It doesn't (−17 min of natural drift), so the clock is fixed and the hour-of-day features are consistent. |
| What do Fig. 4 and Fig. 5 tell you? | Strong daily cycle (ACF lag 24 = 0.95, the highest of all lags). The weekly cycle is weak (weekends −3%, lag 168 = 0.91 < lag 24). The evening peak moves 18:00 → 20:00 from winter to summer. Ramadan (June) raises after-midnight load. |
| Why no weather inputs? | The brief allows observed weather only as a lagged input with justification. Temperature correlates with load mostly through the seasons (r = 0.41). We keep it as a planned ablation. |

## Split, preprocessing, windows (§4, §6, §7)
| Question | Answer |
|---|---|
| Split? | Train 1 Jan–6 Aug (218 days), validation 7 Aug–18 Oct (73), test 19 Oct–30 Dec (73). Whole days, chronological, no shuffling. |
| Why build windows inside each block? | So no sample mixes blocks. The cost is L+H−1 = 71 targets per block. Lab 3 did the same. |
| Shapes? | X_train (5161, 48, 5), y_train (5161, 24); val and test (1681, 48, 5) / (1681, 24). The 5 channels are scaled load, hour sin/cos, day-of-week sin/cos. Rows = n − L − H + 1 = 5232 − 48 − 24 + 1 = 5161. |
| Why sin/cos? | Cyclical: hour 23 sits next to hour 0. These values are known in advance (future-known calendar). |
| Scaler numbers? | mean 32,595 kW, std 7,154 kW, from train only. Validation and test are transformed with the same values (Lab 3 TODO 1). |
| What if you fitted the scaler on all data? | Leakage: test-period statistics would enter training. Here the test mean is about 10% below the training mean, so it would leak exactly the level shift we're worried about. |
| Why is shuffle=True in fit? Isn't that leakage? | It only reorders **training** windows between mini-batches. The split stays chronological, and validation/test are never shuffled, so no future data enters training. |

## Baselines & metrics (§8)
| Question | Answer |
|---|---|
| Baselines? | Mean, naive (persistence), seasonal naive 24 h, seasonal naive 168 h, Ridge linear autoregression on the same windows. |
| Why is naive so bad (9257 kW)? | It repeats the current hour for all 24 hours: the 3 a.m. load predicted for the 8 p.m. peak. |
| Why is Ridge a fair baseline? | Same inputs, targets and windows as the networks; it is their linear twin (the classical AR family). α is chosen on validation. |
| MASE? | MAE / in-sample MAE of the 24-h seasonal naive on train (1347 kW). Below 1 beats that benchmark. Our tuned MLP scores 0.70 on validation. |
| Why RMSE as primary? | It penalises large misses (peak errors are costly for a grid operator). We announced it before seeing results and also report MAE/MAPE/MASE/bias. |
| Sign of bias? | e = y − ŷ (lecture convention): negative = over-forecast. |

## MLP & CNN (§9)
| Question | Answer |
|---|---|
| MLP architecture and parameter count? | Flatten 48×5 = 240 → Dense 128 ReLU (240·128 + 128 = 30,848) → Dense 24 (128·24 + 24 = 3,096) = **33,944**. |
| CNN architecture and parameters? | Conv1D 32 filters, kernel 3, same padding (3·5·32 + 32 = 512) → MaxPool(2) → 24×32 = 768 → Dense 64 (49,216) → Dense 24 (1,560) = **51,288**. |
| Does "same" padding leak the future? | No. The whole window is in the past of the forecast origin. |
| What is the anchor? | The model output is added to the last 24 hours of the input load (= the seasonal-naive forecast), so the network learns a *correction* to yesterday's profile. It is residual learning, a hybrid of a classical and a deep model. It uses only input values, so no leakage. |
| Why does the anchor help the MLP? | The network no longer has to rebuild the whole daily shape and level from 240 numbers; it learns small adjustments. That is easier with about 5k samples and more robust to level changes. In the grid it improved every MLP configuration (+7% on average) but barely changed the CNN. |
| Learning curves? | Validation is below train early on (train loss is averaged while weights improve, and train contains Ramadan); later train keeps falling while validation flattens. That is mild overfitting, handled by early stopping with restored best weights. |

## Grid search & selection (§10)
| Question | Answer |
|---|---|
| What did you tune? | MLP: units {64, 128, 256} × dropout {0, 0.2} × anchor. CNN: filters {16, 32, 64} × kernel {3, 7} × anchor. 12 configs each (equal budget); objective = validation RMSE; early stopping patience 15; tie → fewer parameters. |
| Why not tune the learning rate? | Fixed at 1e-3 in Stage 1 to keep the grid small (the lab did the same). It joins the larger Stage-3 HPO. |
| Why 3 seeds? | One seed can be lucky. The finalist is chosen on the mean of 3 seeds: MLP 1352 ± 9 vs CNN 1428 ± 24. |
| 256 vs 128 units? | Practically tied (1349.4 vs 1350.1 kW) with half the parameters. Our rule only broke exact ties; for Stage 2 we'll declare a tolerance-based parsimony rule up front. |

## Results & cost (§11–§12)
| Question | Answer |
|---|---|
| Error vs horizon? | Learned models are much better than seasonal naive at short horizons. Error grows over the first ~5 h, then levels off. On validation Ridge is best for h ≤ 4 and the MLP for h ≥ 5. |
| Cost? | Ridge ≈ 0.01–0.02 s training, 5,784 params. Networks roughly 10–25 s, 34k–101k params. Inference about 40 µs per window, negligible for hourly forecasting. |
| Why is validation selection different from test? | Different regimes: validation is late summer/autumn, test is early winter (lower load, earlier peak, holidays). One hold-out block is one draw. |
| Did you change anything after seeing test? | No. All choices were locked on validation before §12, which is reporting only. |

## Live modifications the TA might ask for
* **"Show a different forecast."** In §13.2 change `origin = pd.Timestamp(state["smoke_test"]["origin"])` to e.g. `origin = pd.Timestamp("2017-09-01 23:00")` and remove/comment the `np.allclose` assertion line (it checks the stored window only). Run the cell.
* **"Inspect a window."** New cell: `print(X_train.shape); print(X_train[0, :3]); print(y_train_s[0, :3])` and `print(EVAL["val"]["origin"][0], EVAL["val"]["first_target"][0])`.
* **"Show the scaler is fitted on train only."** `print(scaler.mean_, scaler.scale_, load_kw["train"].mean(), load_kw["train"].std(ddof=0))`. The values match the training block.
* **"Plot error at horizon 1 vs 24."** `print(rmse_by_horizon(y_val_kw, val_entries["MLP (tuned)"][0])[[0, 23]])`.
* **"What if L were 24?"** Table 5 already answers it with Ridge: validation RMSE 1527 vs 1401 kW, so one day is not enough context.
* **"Count parameters by hand."** See the MLP/CNN rows above.

---

# Stage 2 (Lab 9)

"Live explanation" is worth 1.5 of the 10 Stage-2 points. Numbers come from the committed run (identical when the notebook is re-run with the run cache).

## The Stage-2 core five (everyone)
1. **What did Stage 2 add?** SimpleRNN, LSTM, GRU and a TCN in the same pipeline (same split, windows, scaler, metrics, `fit_network`), a grid search on the best new family over 3 rolling-origin folds, finalist selection, cost, a test report and a checkpoint.
2. **How did you choose?** Rules declared in §15 before any result: screening → tune the best family → candidates compared by mean RMSE over 3 rolling-origin folds; within 1% → fewer parameters.
3. **Who won?** The tuned MLP stays the finalist (fold mean 1,666 kW; Ridge 1,684). The tuned GRU (32 units, all-states readout) is the best new model (1,766 kW on the folds, 1,383 kW on the hold-out block).
4. **What does it cost?** Recurrent cells and the TCN need 2–8× more time per epoch than the MLP (0.32 s); all models predict a window in well under a millisecond.
5. **What's the risk?** Validation still does not fully predict test: on test the GRU was best (1,127 vs 1,189 kW for the MLP) and every learned model over-forecasts November–December. Test is reporting only, so we did not switch; Stage 3 analyses this regime.

## Stage-2 questions
| Question | Answer |
|---|---|
| What is new in Stage 2? | SimpleRNN, LSTM, GRU and a TCN, added to the same MODEL_REGISTRY and trained by the same fit_network as the MLP and CNN. Then: screening of the new families, a 36-fit grid search on the best one (GRU) over 3 rolling-origin folds, finalist selection on the same folds, a cost comparison, a test report, a checkpoint with smoke test, and an optional TFLite export. |
| Which model did you select and why? | The tuned MLP from Stage 1 (256 units, dropout 0.2, anchor on). It has the lowest mean RMSE over the 3 rolling-origin folds (1,666 kW) and is the only network within 1% of the best, which is the rule declared in §15 before any result. The hold-out block agrees: 1,352 ± 9 kW over 3 seeds vs 1,384 ± 16 kW for the tuned GRU. |
| So the new models were useless? | No. The tuned GRU is the best sequence model (1,766 kW on the folds, 1,383 kW on the hold-out block, ahead of Ridge and the tuned CNN there) and was the best model on test. We also learned what matters for sequence models here: the readout and the anchor. The evidence simply did not put a new model ahead of the MLP on validation. |
| The GRU was best on test. Why not pick it? | Because the test block is for reporting only. Choosing a model after seeing test results is test-set selection, which the brief forbids (§9.2). The disagreement is evidence for our regime-shift risk: the GRU over-forecasts the November–December level less than the MLP. We will analyse that in Stage 3. |
| Why rolling-origin folds instead of the validation block? | In Stage 1 the single August–October block picked the MLP, but Ridge won on test, so one block is one noisy draw. Three expanding folds cover three regimes, and Lecture 3 recommends expanding-window CV for grid search. Each fold refits its own imputer and scaler on its training part, and the test block is never inside a fold. |
| How are the folds built? | Train + validation is 1 Jan – 18 Oct (291 days). Fold A trains on 1 Jan – 14 Jun and validates on 15 Jun – 26 Jul; fold B trains to 26 Jul and validates on 27 Jul – 6 Sep; fold C trains to 6 Sep and validates on 7 Sep – 18 Oct. Windows are built inside each part, and early stopping uses the fold's validation window. |
| Why did you tune the GRU and not the LSTM? | That was the screening rule. With the anchor, the LSTM scored 1,486 kW and the GRU 1,498 kW (+0.8%). They are tied within 1%, so the model with fewer parameters wins: the GRU, with 15,192 against 19,480. The TCN was 1.2% behind. |
| What exactly was the HPO plan? | It was declared in §15 before any result. Space: units {32, 64, 128} × readout {last, all} × anchor {off, on}. Fixed: 1 layer, no dropout, lr 1e-3, batch 64. Budget: 12 configurations × 3 folds = 36 fits, 1 seed. Objective: mean fold validation RMSE. Stopping: early stopping with patience 15 per fit, and the search ends after the 12 configurations. Selection: lowest objective, with ties within 1% going to fewer parameters. |
| What did the grid search show? | The readout dominates: all states give about 1,770 kW against about 2,100 kW for the last state. The anchor is essential with the last-state readout (22–23%) but changes the score by less than 1.5% with all states. The unit count barely matters. Five trials tied within 1%; the rule picked 32 units, all states and no anchor (1,766 kW, 40,632 parameters). |
| Why does reading all hidden states help? | The day-ahead forecast depends on the exact hourly values of the last day. A last-state RNN has to compress 48 hours into one vector; reading all 48 hidden states gives the forecast head hour-by-hour information, much like the MLP sees every lag. |
| Why does the anchor help the recurrent models so much? | Without it, the network must rebuild the whole 24-hour profile and level from its hidden state. With it, the network adds a correction to yesterday's profile (residual learning). It lowered validation RMSE by 9–28% for the new families. |
| Count the GRU parameters by hand. | Default GRU: 3·64·(64+5+2) = 13,632 plus Dense(24) 64·24+24 = 1,560, total 15,192. LSTM: 4·64·(64+5+1) = 17,920 + 1,560 = 19,480. SimpleRNN: 64·(64+5+1) = 4,480 + 1,560 = 6,040. Tuned GRU (32 units, all states): 3·32·39 = 3,744 plus Dense on 48·32 = 1,536 inputs: 1,536·24+24 = 36,888, total 40,632. |
| Why +2 in the GRU formula? | Keras's GRU (reset_after=True) keeps separate input and recurrent bias vectors, so each of its 3 weight blocks (update gate, reset gate, candidate state) has 2 bias vectors. |
| How does your TCN work? | Four residual blocks with dilations 1, 2, 4 and 8. Each block has two causal dilated Conv1D layers (32 filters, kernel 3), each followed by LayerNorm and ReLU, plus a 1×1 shortcut when the channel count changes. The receptive field is 1 + 2·(3−1)·(1+2+4+8) = 61 hours, at least the 48-hour window. The newest position feeds Dense(24), with the optional anchor. |
| How do you know it is causal? | With the Assignment-3 probe (§17.2). Changing input hour 30 leaves every output before position 30 exactly unchanged. Changing each input hour in turn always changes the newest output, so the forecast uses the whole window. |
| Why LayerNorm and not BatchNorm in the TCN? | As in Assignment 3: LayerNorm normalises each time step's channels on its own, so there is no mixing across time and no dependence on batch statistics. It behaves the same in training and inference. |
| What does each model cost? | Parameters: MLP (tuned) 67,864, GRU (tuned) 40,632, TCN 23,736, Ridge 5,784. Time per epoch: MLP 0.32 s · SimpleRNN 0.65 s · LSTM 1.5 s · GRU 1.9 s (tuned 1.4 s) · TCN 2.5 s. Training: MLP (tuned) 13 s, GRU (tuned) 40 s. Inference: ≈30–120 µs per window in batch for every network, and a few µs per single forecast with TFLite. |
| Why are the RNNs and the TCN slower? | An RNN must process the 48 hours one after another, so the steps cannot run in parallel. The TCN has 8 convolution layers over 48 steps. The MLP is essentially one matrix multiplication. |
| Is the comparison fair? | Yes. Every model uses the same split, windows, scaler, metrics and fit_network (Adam 1e-3, batch 64, early stopping with patience 15, best weights restored, seed 4010), and every finalist candidate was trained on the same folds. One caveat favours the GRU, not the MLP: the GRU was tuned on these folds, while the MLP was tuned on the hold-out block in Stage 1. |
| What is the run cache? Isn't that cheating? | It stores each finished training run: validation outputs, learning curves, timings and, for hold-out models, the weights. Each run is keyed by family, hyperparameters, seed, data and protocol. Training is deterministic, so reloading equals re-running on the same machine. run_log.csv has a 'cached' column, and USE_CACHE = False retrains everything. The cache is not committed, as the brief requires. |
| What are the test results? | Reporting only. GRU (tuned) 1,127 kW, Ridge 1,130, MLP (tuned) 1,189, CNN (tuned) 1,222, seasonal naive 1,463. Every learned model over-forecasts November–December: MLP −734/−642 kW, GRU −508/−411, Ridge −362/−278; the seasonal naive is nearly unbiased. |
| Why might the GRU transfer better to winter? | It is a hypothesis we have not tested yet. The GRU's state follows the most recent hours, which may let it track the falling winter level better than the MLP's fixed per-lag weights; its winter bias is indeed smaller. Stage 3 will test this with error-by-regime and level-adaptation ablations. |
| What did you save for Stage 3? | models/stage2_finalist.keras and artifacts/stage2_checkpoint.json: hyperparameters, best epoch, selection evidence, folds, the HPO grid and the preprocessing state (lookback, features, scaler, imputer, split). Also all tables, the run log and the predictions. The §24.2 smoke test reloads all of it from the raw CSV in seconds. |
| What about the Jetson? | The finalist is exported to TFLite. The float32 file is 275 kB and matches Keras within 0.005 kW; the float16 file is 139 kB and within 2.3 kW. One forecast takes a few microseconds on this CPU. An on-device run is an optional bonus for the locked Stage-3 model and needs instructor approval. |
| Are the Stage-1 numbers the same as in your Stage-1 checkpoint? | Almost. Our Stage-1 checkpoint (f846ad3) is the Colab copy we ran on the day: MLP (tuned) validation 1,350.5 kW, test 1,235.5 kW. From the Stage-2 checkpoint (2067339) on, the Stage-1 sections are re-run unchanged on our own CPU and give validation 1,349.4 kW and test 1,189.0 kW, the numbers in this notebook; only measured training and inference times differ between those re-runs. The Colab numbers differ slightly because a different CPU and TensorFlow version change floating-point rounding and therefore the training path. Training is deterministic on a given machine, and no decision changed (L = 48, MLP finalist). That test gap is the same size as the MLP's seed spread on test (1,159–1,246 kW), a reminder not to over-read small test differences. |

## Stage-2 live changes
* **"Train one model live."** New cell: `r = fit_network("GRU", {**DEFAULT_HP["GRU"], "anchor": True}, seed=1, tag="live"); print(r["val"], r["train_s"])`. A new seed is not in the cache, so it really trains (about 1 minute).
* **"Prove the TCN is causal."** Re-run the §17.2 cell after changing `t0_probe = 30` to another hour.
* **"Show the folds don't leak."** New cell: `for f, F in FOLDS.items(): print(f, F['fit_period'], F['val_period'], round(F['mean']), round(F['std']))`.
* **"Show the Stage-2 smoke test."** Run the §0 cells, then §24.2.
* **"What if we picked by the hold-out block only?"** Table 18 shows the hold-out ranking next to the fold means: both put the MLP first.


---

# Stage 3 (final, Lab 11)

All numbers below are from the committed run. The order of the demo follows the presentation map at the top of the notebook (brief §6.1). No slides.

## The Stage-3 core six (everyone)
1. **What is the final model and why?** The MLP tuned by Bayesian optimisation (TPE): one hidden layer of 47 units, dropout 0.49, seasonal-naive anchor, learning rate 2.8e-4, batch 32, 12,479 parameters. It has the lowest mean RMSE over the 3 rolling-origin folds of all candidate networks (1,658 kW). The Stage-1 MLP was within 1% (1,666 kW), so the declared parsimony rule chose the smaller one (5.4× fewer parameters). Test (once): 1,132 kW, 22.6% better than the seasonal naive, equal to Ridge.
2. **Was the test set used for any decision?** No. Everything was selected on validation (hold-out block and 3 rolling-origin folds). The final model was locked in §30.2 (configuration, epoch count and the SHA-256 of the model file in `artifacts/final_lock.json`); §31 loads it from disk, checks the hash and evaluates the test block once. Stage-1 and Stage-2 test tables were reporting-only, and nothing seen there changed a selection: the GRU was best on test in Stage 2, and we still did not pick it.
3. **How does the Transformer work, and how did it do?** Each hour is a token (5 numbers) → linear embedding to 32 dimensions → fixed sine/cosine positional encoding → 2 post-norm encoder layers (4-head self-attention, feed-forward 64, LayerNorm, residuals) → all tokens flattened into the shared Dense(24) head + anchor. Screening (Table 23): the Lecture-7 default (newest-token readout, no anchor) was poor (1,755 kW, like the seasonal naive); the all-token readout + anchor reached 1,438 kW. On the folds it is third of seven networks (1,754 kW), 5.3% behind the MLP, at 13× the training cost. On test it has the lowest RMSE (1,109 kW), but within bootstrap noise of the final model, and we do not switch on test results.
4. **What was the HPO?** Optuna TPE (Bayesian, Lecture 8) on the MLP over 6 hyperparameters (layers, log-uniform units, dropout, log-uniform learning rate, batch size, anchor), 48 trials, objective = mean fold RMSE, median pruning after fold A and B: 19 complete, 29 pruned, 89 fold fits instead of 144. Best trial 1,645 kW (3×328 units); 11 trials within 1%; the parsimony rule picks trial 7 (1×47 units, 1,658 kW). Importance: width, dropout and the anchor matter most; every good trial uses the anchor.
5. **What is the main failure regime?** Early-winter over-forecasting: bias −501 kW on test, about −540 kW in Nov–Dec, −1,641 kW on public holidays (worst day: Mawlid, 1 Dec). Mechanism (Table 31c): the model predicts the next day ~500 kW above the last day while the real change is ~0, because it learned a pull back toward the training mean (32.6 MW); on test the last day of the input window averages 3.2 MW below it.
6. **How reliable is the forecast, and what are the limits?** Empirical 80%/90% intervals from validation residuals cover 82.9%/94.1% of test hours, but only 79.8% in November. Seeds ±13 kW. Noise of 500 kW on the inputs costs +9%; a stuck sensor +66%. Limits: one year of data, no usable holiday input (a binary flag over-corrects on validation, §34.6), top models statistically tied on test, intervals assume stationarity. Epistemic bands alone (MC dropout, ensemble) cover only 66%/32% of test hours (§34.5).

## Stage-3 questions
**Why tune the MLP and not the Transformer?** The brief asks to tune "one promising model". §27 declared before any Stage-3 result that the HPO budget goes to the better of the Stage-2 fold leader and the screened Transformer, by mean fold RMSE (Table 24). That network was the Stage-1 tuned MLP (1,666 kW); the Transformer was 5.3% behind (1,754 kW) and no other network was within 1% of the MLP. The Transformer still had an 8-variant screening of its own (tokens × readout × anchor).

**Why TPE instead of a grid?** A grid grows exponentially: 6 hyperparameters with 3–5 values each would be hundreds of configurations × 3 folds. TPE (Lecture 8: Bayesian / sequential model-based optimisation) uses earlier trials to propose better ones, handles continuous ranges (learning rate, dropout) and log scales, and the median pruner stops bad trials after one fold. The budget, space, distributions, objective and stopping rule were fixed in §27.

**How does pruning work?** Each trial trains fold A (hardest), then B, then C. After A and after B the running mean is compared with the median of earlier trials at the same step; if it is worse, the trial stops. Here 29 of 48 trials were stopped early, so the search used 89 fold fits instead of 144 (−38%). The first 8 trials are never pruned, so the median is meaningful.

**Could a different Optuna version give a different search?** With the run cache the notebook re-enqueues the recorded trial sequence (Table 25), so the same configurations are evaluated; without the cache the search runs live with seed 4010.

**Why no causal mask in the Transformer?** Masked attention stops a decoder from seeing tokens it has not generated yet. Our encoder only reads the 48 past hours, all known at the forecast origin; the 24 targets are never inputs.

**What do the attention maps show (Fig. 20)?** Averaged over heads and 512 validation windows, both layers put their largest weights about one day away from each token (peaks near ±24 h), the daily period of the ACF and periodogram; layer 2 also weights the newest hours. The weights are only 20–40% above uniform, so attention is broad.

**Why patching?** Patches of p hours give 48/p tokens: attention cost falls with the square of the number of tokens, and each token carries a short local shape (PatchTST). Here 4-hour patches made training about 4× faster per epoch but were 7–15% worse on validation: within a patch the model cannot address the exact hour of yesterday's profile, which matters for a day-ahead load forecast.

**Why is the final table trained on the training block only (no refit on train + validation)?** So that every row of Table 28 was trained on identical data and the test block never influenced training or early stopping. A refit would need a stopping rule without a validation block. Declared in §27.

**How sure are you about the test ranking?** Not very: with 7-day blocks over 71 test days, the 95% interval of the RMSE difference to the final model contains zero for the Transformer [−81, +32] kW, the GRU [−27, +26] and Ridge [−99, +108]. The final model is significantly better than the Stage-1 MLP (+57 kW [+17, +106]), the CNN and the seasonal naive.

**What does the periodogram show?** 61% of the training variance is at the 24-h period, 19% at 12 h, 7% at 8 h; the weekly cycle has only 0.5%. The final model's day-ahead errors have 36% of their variance at periods of a week or longer and only 4% at the daily harmonics: it learned the daily shape; the remaining error is a slow level offset.

**What does "fairness" mean here?** There are no people or protected groups in this data, so we read fairness as equal service across operating conditions: errors grouped by month, day type, time of day and horizon, with the disparity ratio worst/best group RMSE (Table 31b). The final model is the most even across months (disparity 1.07 vs Ridge 1.35) and across day types (2.28 vs 2.34–2.60 for the others), but holidays are served badly by every model. With Lecture 10's four-fifths rule turned into an error ratio (flag a grouping when worst/best RMSE > 1/0.8 = 1.25), the months pass (1.07) and day type (2.28) and time of day (1.97) fail; the horizon (1.30) fails too, as expected, because error grows with lead time.

**Is the winter problem covariate shift or concept drift?** Both, in Lecture 10's terms. Early winter is a covariate shift: the input windows (lower level, earlier evening peak) lie at the edge of what the model saw in training, P_test(x) ≠ P_train(x). Holidays act like concept drift: the same calendar inputs (a weekday) come with a much lower load. Validation cannot reveal either in advance; §34.5 checks whether the model's own uncertainty notices them and §34.6 gives it the missing holiday information.

**Why does every learned model over-forecast in winter?** They learned a pull toward the training-level average: over validation + test windows the predicted next-day change falls with the distance of the last day below the training mean twice as steeply as the real change (slope −0.14 vs −0.07). In Nov–Dec the last day of the input window averages 3.2 MW below that mean, so the models predict a recovery (~+500 kW) that does not happen. The seasonal naive copies yesterday's level and is almost unbiased.

**How were the prediction intervals made, and do they work?** Signed validation residual quantiles per horizon (10/90% and 5/95%) are added to each forecast (split-conformal style). On test: 82.9% (80% band) and 94.1% (90% band) coverage, 79.8% in November. Calibration on the folds gives wider, over-covering bands.

**What is the online bias correction and why is it not in the final model?** At each origin, add the mean error of the forecasts of the previous 7 days whose targets are already observed (causal). On test it removes most of the bias (−501 → −42 kW, RMSE −7.7%), but on validation it raises RMSE by 5.3% because the weekly bias changes sign there. The idea came from the earlier test reports, so using it to select or modify the final model would be test-informed: it stays a diagnostic and a next step.

**How robust is the model?** Three seeds: 1,351 ± 13 kW. Input noise 100/250/500 kW: +0.4/+2.4/+9.2% test RMSE (Ridge similar). A stuck sensor (last 3 hours frozen): +66% (Ridge +113%). The newest hours are the most important inputs, so data-quality checks matter in operation.

**Did lagged temperature help?** No: a lagged-temperature channel was +0.5% worse on validation, +1.0% worse on the folds and +12% worse on test. A one-week lookback was 2.5% worse on validation but 9% better on test, a hint that weekly context helps in winter which validation could not show.

**What runs on the Jetson, and how do you know it is correct?** `jetson/jetson_forecast.py` (written by §35) runs the final model and the Transformer as NumPy programs (weights + layer list) on all 1,681 test windows, compares every forecast with Keras (max difference below 0.0001 kW for the final model and 0.015 kW for the Transformer on the training machine; anything far below 1 kW is float rounding), recomputes the test RMSE (must be 1,131.8 kW), times 2,000 single forecasts and reads the board power with tegrastats. On the training CPU one forecast takes well under 0.1 ms (the Transformer about 1–2 ms; the exact times are printed under Table 34 and vary between runs and machines). **On the lab Jetson (23 Nov, MAXN SUPER, CPU only, NumPy 1.26):** final model max difference below 0.0001 kW, test RMSE 1,131.8 kW, 0.047 ms per forecast (99th percentile 0.058 ms); Transformer 0.026 kW, 1,109.1 kW, 2.9 ms. Whole-board power (tegrastats VDD_IN): 4.85 W idle, 6.03 W while forecasting back-to-back, about 0.06 mJ per forecast above idle. Evidence: `artifacts/jetson/` (results, log, raw tegrastats log, terminal screenshot).

**What is the hour-ahead study (§34.4), and did it fix the holiday over-forecast?** It forecasts only the next hour from a long window: the lookback was chosen from 60–180 h with Ridge on validation by the §7 rule (96 h). As a next-hour forecast it works: the holiday bias falls from −529/−472 kW (val/test, first hour of the locked day-ahead forecast) to −157/−158 kW for the hour-ahead Ridge, because each hour's window already contains the lower holiday load. It does not anticipate a holiday (Mawlid morning still −738 kW). Rolled forward 24 times to make a day-ahead forecast, errors compound: on validation it is better only for the first 4 hours and 3.2% worse over the day (1,389 vs 1,346 kW), with a larger holiday over-forecast (−981 vs −817 kW). On test it looks 3.7% better, but the bootstrap interval [−178, +84] kW contains zero and validation says the opposite, so the locked model stays. Use: intraday updates once a holiday has started; the day-ahead fix needs a holiday calendar input.

**How uncertain is the model about its own forecasts (§34.5, Lecture 10)?** Two estimates of model (epistemic) uncertainty: Monte Carlo dropout (the locked model reloaded, 200 forward passes with dropout on, `training=True`; mean ± 1.96 std) and a deep ensemble (the locked configuration with seeds 4010–4014; no bootstrap samples, unlike the lecture). Both 95% bands are far too narrow: MC dropout covers 48.7% of validation and 66.0% of test hours, the ensemble 26.8% and 31.9%. Adding the data (aleatoric) part, the validation residual spread per horizon, gives a total band that covers 95.6% (validation, where it is calibrated) and 97.9% (test), close to the empirical quantile band (95.0/97.8%). So most of the uncertainty is data uncertainty. The MC-dropout spread does rise in Oct–Dec and on holidays (≈410 → 490–550 kW, 668 kW on test holidays; Spearman with |error| 0.13 → 0.30), but the total band still covers only 83% of test holiday hours: the holiday error is a bias, not noise. By-product: the 5-model ensemble mean is 1.8% better on validation (1,335 vs 1,359 kW) and 1.5% on test; a cheap next-version improvement, but built after the lock, so the locked model is unchanged.

**Did a holiday flag fix the holiday over-forecast (§34.6)?** We added two future-known channels (the input hour is a holiday; the hour 24 h later is a holiday) from the official 2017 Moroccan holiday list (6 holiday days in training, 6 in validation, 4 in test) and refit the locked configuration. On test it looks like the fix: RMSE 1,132 → 1,100 kW, holiday bias −1,641 → −175 kW. But on validation, which decides, it is 5.3% worse (1,430 vs 1,359 kW; folds +5.2%), because one average "holiday drop" learned from 6 training holidays now under-forecasts six of the ten val/test holiday days by 1,000–2,300 kW (e.g. 14 Aug), while Eid al-Adha and Mawlid are still over-forecast. Not adopted. Right direction, but it needs several years of holidays or a richer description (type, first/second day, season).

**What do you conclude from the Jetson run (§35.3, Table 39, Fig. 31)?** (1) It ran the locked model: the content hashes of all six files the Jetson used match our export, and it reproduced every test forecast and the test RMSE (1,131.8 kW). (2) Compute is no constraint: 0.047 ms per forecast, a year of hourly forecasts in about 0.1 s, on **one of the six CPU cores** (single-threaded NumPy); the GPU stayed at 0%, so GPU/TensorRT are not needed. (3) Energy is negligible: +1.18 W while forecasting back-to-back, about 0.06 mJ per forecast; the 24 daily forecasts cost about 1.3 mJ against about 419 kJ for the board idling all day. (4) 37 MB of process memory. (5) The MLP is the better edge model: the Transformer is also exact but 62× slower and 4.4× larger for a test gain the bootstrap does not support. Limits: one run, one power mode, CPU only, no LiteRT on the lab Jetson, no field test. So the model is ready for edge deployment; the risk is the data pipeline (same inputs and scaler, stuck-sensor checks), not the hardware.

**Why NumPy and not TensorFlow on the Jetson?** The lab Jetsons have no TensorFlow (Lab 6 ran its RNNs in NumPy for the same reason). Our final model is a few small matrix products, so NumPy is enough, needs no installation and makes the computation transparent. The TFLite files (float32/float16/int8) show the size–accuracy trade-off and are timed with LiteRT where it is installed.

## Stage-3 live changes
| Request | What to do |
|---|---|
| "Show the forecast for another day." | §36.2: set `SMOKE_ORIGIN = "2017-12-01 23:00"` and run the cell (seconds). Set it back to `None` afterwards |
| "Show the lock." | new cell: `print(json.dumps(json.loads((ARTIFACTS_DIR / "final_lock.json").read_text()), indent=1))` |
| "Show one HPO trial." | new cell: `hpo3_table[hpo3_table.selected]` or `TRIAL_RECS[HPO3_BEST.number]["foldA"]["history"]["val_loss"][:10]` |
| "Show the attention of one window." | new cell: `A = attention_maps(TF_BEST, X_val[100:101], n=1); A[-1][-1].round(3)` |
| "Re-run the bootstrap with 14-day blocks." | in the §31 bootstrap cell set `BLOCK = 14` and run it (seconds) |
| "Show the errors on Mawlid (1 Dec)." | new cell: `day_err[day_err.date == pd.Timestamp("2017-12-01").date()]` |
| "Show the hour-ahead forecast on Mawlid." | §34.4: Fig. 28c; or a new cell: `h1_next_table.loc["test"]` and `lead` (RMSE by lead time) |
| "Show the MC-dropout band / coverage." | §34.5: Fig. 29, Table 37a; or a new cell: `uq_table["coverage (%)"]` and `uq_std_table.loc["test"]` |
| "Use more MC-dropout passes." | in the §34.5 cell set `UQ_T = 500` and run it and the figure cell (1–2 min on CPU; the ensemble reloads from the cache) |
| "Show the holiday-flag errors on Mawlid." | §34.6: Fig. 30b; or a new cell: `per_day.loc["test"]` (bias per holiday day, locked vs flag) |
| "Show the Jetson run." | §35.3: Table 39 and Fig. 31 (power trace and per-core CPU load from the raw `tegrastats.log`); §35.2 output under Table 34 (the `Jetson run …` and `Power …` lines); in a new cell `JETSON["power"]` or `TEGRA.head()`; or open `artifacts/jetson/jetson_results_log.txt` and `jetson_run_terminal.png` on GitHub |
| "Which input does the model use most?" | §34.3 perturbation table: noise on the load history; or run the stuck-sensor line with another number of hours |
