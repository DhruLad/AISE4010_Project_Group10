# Roadmap for Stage 3 (after the Stage 2 checkpoint)

> **Status (final submission):** this roadmap was written at the Stage-2 checkpoint and is kept as a record of the plan. Stage 3 is now complete in the notebook (§27–§37). Differences from this plan, decided and declared in §27 before any Stage-3 result: the Transformer follows the Lecture-7 design (sinusoidal positional encoding, post-norm encoder, newest-token or all-token readout, optional patching) instead of the learned positional embedding below; the HPO uses Bayesian optimisation (TPE) with fold-wise pruning instead of plain random search; and the final model is **not** refitted on train + validation, so that every row of the final table (Table 28) is trained on identical data.


Stages 1 and 2 built one evaluation contract (split, windows, features, scaler, metrics, training protocol) and one selection machinery (rolling-origin folds, a pre-declared parsimony rule, a run cache). Stage 3 plugs the Transformer into the same machinery, spends a larger validation-only HPO budget, locks the final model and evaluates the test block once.

> All executable work must stay **inside the notebook** (project brief §7.1). The code below is meant to be pasted into notebook cells, not run as `.py` scripts.

---

## 1. Never change these (or the comparison stops being fair)
| Fixed item | Where | Value |
|---|---|---|
| Split | §4 | whole-day chronological 60/20/20: train Jan 1 to Aug 6, val Aug 7 to Oct 18, test Oct 19 to Dec 30 |
| Windows | §7 | L = 48 h input, H = 24 h direct output, built inside each block |
| Inputs | §0.3 `INPUT_FEATURES` | scaled load + 4 calendar sin/cos channels |
| Preprocessing | §6 | causal imputer + StandardScaler fitted on train only (per fold: on the fold's training part, §19) |
| Metrics | §8 | RMSE (primary), MAE, MAPE, MASE, bias, RMSE by horizon, % vs seasonal naive and vs Ridge |
| Training protocol | §9.1 `fit_network` | Adam 1e-3, MSE, batch 64, ≤150 epochs, early stopping patience 15 on validation, restore best weights, seed reset per model |
| Model selection | §19–§21 | mean validation RMSE over the 3 rolling-origin folds (`FOLDS`); candidates within 1% are tied → fewest parameters (`pick_parsimonious`) |
| Test block | §12, §23 | used for **reporting only**; never for selection |

If you deliberately change one of these (for example a weather ablation), do it as a separate, clearly labelled experiment, and keep the main comparison on the contract above.

### Stage-2 machinery you can reuse directly
* `fit_network(family, hp, seed=SEED, tag="", data=None)`: trains (or reloads from the run cache) one network. `data=None` is the hold-out split; `data=FOLDS["foldA"]` etc. are the rolling-origin folds. The returned record has `val` metrics, `params`, `train_s`, `s_per_epoch`, `infer_us`, `history` and, for hold-out runs, `model` and `predict_kw`.
* `pick_parsimonious(candidates, score, params)`: the 1% parsimony rule.
* `FOLD_BASE`: Ridge and seasonal-naive predictions on every fold (references).
* `comparison_rows(...)`, `cost(...)`, `cost2(...)`: build comparison tables with the same columns as Tables 10, 18 and 19.
* The run cache (`artifacts/run_cache/`, packed as `run_cache.zip`, git-ignored): never delete it before the final run; re-running with `USE_CACHE = True` reloads finished runs in seconds.
* `artifacts/predictions_stage1.npz` / `predictions_stage2.npz` hold every validation and test forecast (kW) plus the target timestamps as strings; load them with `np.load(path, allow_pickle=True)`.

---
## 2. What Stage 2 found (and what it means for Stage 3)
| Finding | Evidence | Consequence for Stage 3 |
|---|---|---|
| The seasonal-naive anchor helps every sequence model (9–28%) | Table 13 | keep `anchor` in every search space |
| How the head reads the sequence matters more than the cell or its size: all-states readout beats last-state by 3–4% on the folds | Table 15, Fig. 15b | for recurrent models use `readout="all"`; for the Transformer read all tokens (flatten or the newest token + pooling) and compare |
| The tuned Stage-1 MLP is still the best network on the folds (1,666 kW) and the only one ahead of Ridge (1,684 kW) | Table 16 | MLP and Ridge remain the bar for the Transformer; the GRU (1,766 kW) is the strongest sequence model |
| On test the tuned GRU was best (1,127 kW vs 1,189 MLP, 1,130 Ridge) and every learned model over-forecasts Nov–Dec | Tables 19–20 | the winter level bias is the failure regime to analyse; do **not** switch models because of test results |
| Fold A (late June–July) is the hardest fold for every model | Tables 14–16 | report per-fold results, not only the mean |

---

## 3. Stage 3 (Lab 11, 15%): full project demonstration

### Rubric → what to show
| Criterion (pts) | Evidence |
|---|---|
| All models + end-to-end narrative (6.0) | add the Transformer (code below); the notebook reads top to bottom as one story (§6.1 order of the brief) |
| Final test comparisons (3.0) | **lock** the finalist (config + epochs), evaluate the untouched test once, one final table with every model and baseline |
| HPO evidence (2.0) | a documented **validation-only budget** for one promising model (for example 30 random-search trials over lr, units/d_model, dropout, readout, anchor, batch size) scored on the §19 folds; trials table + plot; why the winner won |
| Advanced analysis (1.0) | time/frequency insight (periodogram/FFT of the training series: peaks at 24 h and 12 h, weak 168 h) + at least one **failure regime** (the Nov–Dec over-forecast; holidays; evening ramp hours) |
| Reliability + limitations (1.0) | uncertainty bands (for example empirical residual quantiles from the folds applied to test, or the 3-seed spread), robustness/sensitivity (lookback, temperature ablation, seeds), limitations |
| Live explanation & reproducibility (2.0) | GitHub commit, environment (`artifacts/environment.json`), run order (README), saved model, smoke tests (§13.2, §24.2) |

### Final-test protocol (lock first, then test once)
1. Choose the finalist on validation only: mean fold RMSE (§19 folds) with the 1% parsimony rule, then 3 seeds on the hold-out split.
2. Lock: architecture, hyperparameters, and the number of epochs = best validation epoch of the selected hold-out run.
3. *Optionally* refit on train + validation (Lab 3 B7): refit the scaler on train+val, rebuild windows **inside** the combined block, and train for the locked number of epochs with no early stopping. State clearly which version is evaluated.
4. Evaluate the test block **once**; produce the final table (every model and baseline, same metrics) and the per-horizon plot.
5. Do not change anything after seeing test results (brief §9.2: no cherry-picking, no altering the test set).

### Ideas that directly address the failure regime
* **Holiday/special-day flag** (future-known calendar → allowed input): 1 on Moroccan public holidays (the dict `HOLIDAYS_2017` in §11) and optionally Ramadan days. Test it as an ablation on the folds.
* **Error by regime**: RMSE and bias by hour of day, weekday vs weekend, holiday vs normal day, month. Use it to describe the failure regime.
* **Level adaptation**: the networks carry summer levels into winter. Options to test on the folds: a shorter-memory level input (e.g. the mean of the last 24 h as an extra channel), or training on differences to yesterday (the anchor already does a version of this).
* **Temperature ablation**: add a lagged temperature channel (from the same window) and compare on the folds. It is allowed only as a lagged input. Expect it to interact with the seasonal shift; explain the result either way.

### Starter code: Transformer encoder (tested with the Stage-1 pipeline)
Assignment 3 (Lecture 7) uses **patching** (tokens of several time steps), a sinusoidal positional encoding and the newest token as readout. The version below uses one token per hour, a learned positional embedding and average pooling. Both are valid; pick one, explain it, and screen it on the folds like every other family (`fit_network("Transformer", hp, data=FOLDS[f])`).
```python
@keras.utils.register_keras_serializable(package="aise4010")
class LearnedPositionalEmbedding(layers.Layer):
    # Adds a trainable vector per time step so self-attention knows the ORDER of the 48 input hours.
    def __init__(self, sequence_length, d_model, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length, self.d_model = int(sequence_length), int(d_model)

    def build(self, input_shape):
        self.pos = self.add_weight(name="pos", shape=(self.sequence_length, self.d_model), initializer="glorot_uniform")

    def call(self, x):
        return x + self.pos

    def get_config(self):
        config = super().get_config()
        config.update(sequence_length=self.sequence_length, d_model=self.d_model)
        return config


def build_transformer(input_shape, horizon, d_model=32, num_heads=4, ff_dim=64, num_blocks=2, dropout=0.1,
                      anchor=False, lr=LEARNING_RATE):
    inputs = keras.Input(shape=input_shape, name="window")
    x = layers.Dense(d_model, name="input_projection")(inputs)                 # (48, 5) -> (48, d_model)
    x = LearnedPositionalEmbedding(input_shape[0], d_model, name="positional_embedding")(x)
    for b in range(num_blocks):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout,
                                         name=f"mha_{b + 1}")(x, x)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"ln_attn_{b + 1}")(layers.Add(name=f"res_attn_{b + 1}")([x, attn]))
        ff = layers.Dense(ff_dim, activation="relu", name=f"ff1_{b + 1}")(x)
        ff = layers.Dropout(dropout, name=f"ff_drop_{b + 1}")(ff)
        ff = layers.Dense(d_model, name=f"ff2_{b + 1}")(ff)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"ln_ff_{b + 1}")(layers.Add(name=f"res_ff_{b + 1}")([x, ff]))
    x = layers.GlobalAveragePooling1D(name="pool")(x)
    model = keras.Model(inputs, forecast_head(x, inputs, horizon, anchor), name="Transformer")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


MODEL_REGISTRY["Transformer"] = build_transformer
DEFAULT_HP["Transformer"] = {"d_model": 32, "num_heads": 4, "ff_dim": 64, "num_blocks": 2, "dropout": 0.1, "anchor": False}
```
Put the `LearnedPositionalEmbedding` class in the §0.4 cell, next to `SeasonalNaiveAnchor`, so the smoke test can reload a saved Transformer.

---

## 4. Report (due Dec 9, IEEE two-column, max 4 pages)
* Every figure and table in the report must come from a labelled notebook cell with the **same number** (Fig. 1 to Fig. 18 and Tables 1 to 21 already follow this; the PNGs are saved in `figures/`). Note: Tables 2 and 4 are displayed in the notebook but not saved as CSV.
* Template sections: abstract · introduction & related work (cite Salam & El Hibaoui 2018) · dataset (Tables 1–3, Figs. 3–5) · methodology (evaluation contract, leakage checklist, models, HPO) · results (final table, per-horizon, failure regime) · conclusion & limitations · references · **member contributions**.

## 5. Git hygiene (individual marks depend on it)
* Every member commits their own work under their own GitHub account, with meaningful messages ("Add LSTM/GRU builders and default runs", not "update").
* Before each demo: restart → Run all → save with outputs → commit → record the commit hash.
* Never commit `fast_mode/` folders, the run cache (`artifacts/run_cache/`, `run_cache.zip`), credentials, or absolute paths (`.gitignore` already covers the first two).
