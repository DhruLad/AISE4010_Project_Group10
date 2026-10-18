# Stage 1 demo prep: likely TA questions and how to answer them

"Live explanation" is worth 1 of the 5 Stage-1 points, and the TA can question **any** member about **any** part. Every member should be able to answer the *core five* without notes. The numbers below come from the committed run. If you re-run on Colab, check them against your Tables 7–12 (they may differ in the last digits).

## The core five (everyone)
1. **What do you predict?** The next 24 hourly values of Zone 1 electricity load (kW) in Tetouan, Morocco. Each forecast is made at every hour from the previous 48 hours of load plus calendar features: a day-ahead forecast.
2. **Why hourly, why 24 h, why 48 h?** Hourly is the resolution of day-ahead scheduling and removes 10-min noise. A 24-h horizon matches next-day planning. The lookback L=48 (two daily cycles) came from candidates {24, 48, 168}, scored with Ridge on validation. 48 was within 1% of 168 at a third of the inputs, so our pre-declared parsimony rule (shortest L within 2% of the best) picked it.
3. **How do you avoid leakage?** Chronological 60/20/20 split on whole days; the scaler and imputer are fitted on train only; forward-fill only (no back-fill or interpolation); windows built inside each block; every choice (lookback, Ridge α, early stopping, grid search) uses validation only; test is evaluated once, for reporting.
4. **What's your best model and by how much?** On validation, the tuned MLP with the seasonal-naive anchor: RMSE ≈ 1349 kW. That is ≈ 23% better than seasonal naive and ≈ 3% better than Ridge, and the margin is bigger than the seed spread (±9 kW). On test, Ridge was best (1131 vs 1189 kW). Both beat seasonal naive by about 19–23%.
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
| Cost? | Ridge ≈ 0.01 s training, 5,784 params. Networks 10–35 s, 17k–102k params. Inference about 40 µs per window, negligible for hourly forecasting. |
| Why is validation selection different from test? | Different regimes: validation is late summer/autumn, test is early winter (lower load, earlier peak, holidays). One hold-out block is one draw. |
| Did you change anything after seeing test? | No. All choices were locked on validation before §12, which is reporting only. |

## Live modifications the TA might ask for
* **"Show a different forecast."** In §13.2 change `origin = pd.Timestamp(state["smoke_test"]["origin"])` to e.g. `origin = pd.Timestamp("2017-09-01 23:00")` and remove/comment the `np.allclose` assertion line (it checks the stored window only). Run the cell.
* **"Inspect a window."** New cell: `print(X_train.shape); print(X_train[0, :3]); print(y_train_s[0, :3])` and `print(EVAL["val"]["origin"][0], EVAL["val"]["first_target"][0])`.
* **"Show the scaler is fitted on train only."** `print(scaler.mean_, scaler.scale_, load_kw["train"].mean(), load_kw["train"].std(ddof=0))`. The values match the training block.
* **"Plot error at horizon 1 vs 24."** `print(rmse_by_horizon(y_val_kw, val_entries["MLP (tuned)"][0])[[0, 23]])`.
* **"What if L were 24?"** Table 5 already answers it with Ridge: validation RMSE 1527 vs 1401 kW, so one day is not enough context.
* **"Count parameters by hand."** See the MLP/CNN rows above.
