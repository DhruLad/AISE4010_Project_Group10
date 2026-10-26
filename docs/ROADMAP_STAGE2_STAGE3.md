# Roadmap for Stages 2 and 3

Stage 1 built one evaluation contract (split, windows, features, scaler, metrics, training protocol). It was built so that every later model plugs into it without changes. This document covers what to keep fixed, what to add at each stage, and starter code that is already tested against the Stage-1 notebook.

> All executable work must stay **inside the notebook** (project brief §7.1). The code below is meant to be pasted into notebook cells, not run as `.py` scripts.

---

## 1. Never change these (or the comparison stops being fair)
| Fixed item | Where | Value |
|---|---|---|
| Split | §4 | whole-day chronological 60/20/20: train Jan 1 to Aug 6, val Aug 7 to Oct 18, test Oct 19 to Dec 30 |
| Windows | §7 | L = 48 h input, H = 24 h direct output, built inside each block |
| Inputs | §0.3 `INPUT_FEATURES` | scaled load + 4 calendar sin/cos channels |
| Preprocessing | §6 | causal imputer + StandardScaler fitted on train only |
| Metrics | §8 | RMSE (primary), MAE, MAPE, MASE, bias, RMSE by horizon, % vs seasonal naive and vs Ridge |
| Training protocol | §9.1 `fit_network` | Adam 1e-3, MSE, batch 64, ≤150 epochs, early stopping patience 15 on validation, restore best weights, seed reset per model |
| Test block | §12 | used for **reporting only**; never for selection |

If you deliberately change one of these (for example a weather ablation), do it as a separate, clearly labelled experiment, and keep the main comparison on the contract above.

---

## 2. Stage 2 (Lab 9, 10%): RNN family + TCN, HPO, finalist selection

### Rubric → what to show
| Criterion (pts) | Evidence in the notebook |
|---|---|
| Model implementations (4.0) | SimpleRNN, LSTM, GRU, TCN builders in `MODEL_REGISTRY`, each trained with `fit_network`; learning curves (reuse `plot_learning_curves`) |
| Controlled comparison (2.0) | extend Table 10/11: **all** models (baselines, MLP, CNN, RNNs, TCN) with the same windows and metrics, plus params, training time **and inference time** (already columns) |
| HPO evidence (1.0) | a "HPO plan" markdown cell **before** the results (space, budget, objective, stopping rule, as in §10.1), then a trials table and plot |
| Model selection (1.5) | pick ONE finalist from validation evidence (mean over 3 seeds), not by architecture name; say why it won and what it costs |
| Live explanation (1.5) | every member can explain any cell (see `DEMO_PREP.md`) |

### Lessons from Stage 1 that should shape Stage 2 (decide these BEFORE running anything)
* **Validation was not representative of test.** The Aug–Oct validation block picked the anchored MLP over Ridge, but Ridge was better on the Oct–Dec test block, and all networks over-forecast in Nov–Dec (Tables 11–12). For Stage 2 HPO, score candidates with **rolling-origin (expanding-window) folds inside train + validation**: for example 3 folds whose validation windows end in June, August and October. This is the method Lecture 3 recommends for grid search. Keep the test block untouched.
* **Use one tolerance-based parsimony rule for every selection**, stated up front: "candidates within 1% of the best mean validation RMSE are equivalent; pick the fewest parameters". In Stage 1, the 256- and 128-unit MLPs were within 0.05% of each other.
* **Keep the anchor as a hyperparameter for every family.** It helped the MLP a lot and the CNN little; let the evidence decide per family.
* **Track bias** (mean y − ŷ) by month on validation, not just RMSE. The Stage-1 failure was a level bias, which RMSE alone hides.

### Steps
1. **Add the builders** (code below) to the §9.2 cell, right after `build_cnn`. Add a markdown subsection per family explaining the architecture (Lecture 5: many-to-one RNN, vanishing gradients → LSTM/GRU gates; Lecture on TCN: causal + dilated convolutions, receptive field).
2. **Train defaults**: `lstm_default = fit_network("LSTM", DEFAULT_HP["LSTM"], tag="default")`, and the same for SimpleRNN, GRU and TCN. Plot their learning curves.
3. **HPO plan → grid**: add entries to `GRIDS` (for example LSTM: units {32, 64, 128} × num_layers {1, 2} × anchor {False, True}; TCN: filters {16, 32, 64} × kernel_size {2, 3} × anchor). Keep the budget equal across families and state it before running. The existing grid loop works unchanged.
4. **Seed robustness** (§10.3) for the best config of each family; finalist = lowest mean validation RMSE.
5. **Comparison**: add the new rows to `NETWORK_ROWS` (§11) and the curves to `show`/`style` (Fig. 9/10).
6. **Checkpoint** the selected model, configuration and preprocessing state: §13.1 already saves `stage1_finalist.keras` and `preprocessing_state.json`. Add `stage2_finalist.keras` the same way.
7. Diagnose the **Stage-1 risk** on validation (error by week, hour of day and day type; holidays). This prepares the Stage-3 failure analysis.

Measured cost on a 2-core CPU (same as Colab free tier), with the starter code below: SimpleRNN ≈ 1 s/epoch, LSTM/GRU ≈ 2 s/epoch, TCN ≈ 2 s/epoch, Transformer ≈ 5 s/epoch. With early stopping (typically 20–60 epochs), a 12-config grid per family takes roughly 10–30 minutes. Run the grids once, then keep the outputs.

### Starter code: recurrent family and TCN (tested with the Stage-1 notebook)
```python
from functools import partial

def build_rnn(input_shape, horizon, cell="LSTM", units=64, num_layers=1, dropout=0.0, anchor=False, lr=LEARNING_RATE):
    # Many-to-one recurrent encoder: reads the 48-hour window step by step; the final hidden state
    # summarises it and the shared Dense(24) head (+ optional seasonal-naive anchor) emits the forecast.
    rnn_layer = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[cell]
    inputs = keras.Input(shape=input_shape, name="window")
    x = inputs
    for i in range(num_layers):
        last = i == num_layers - 1
        x = rnn_layer(units, return_sequences=not last, name=f"{cell.lower()}_{i + 1}")(x)
        if dropout > 0:
            x = layers.Dropout(dropout, name=f"dropout_{i + 1}")(x)
    model = keras.Model(inputs, forecast_head(x, inputs, horizon, anchor), name=cell)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def build_tcn(input_shape, horizon, filters=32, kernel_size=3, dilations=(1, 2, 4, 8, 16), dropout=0.0,
              anchor=False, lr=LEARNING_RATE):
    # Residual blocks of dilated CAUSAL convolutions (each output sees only the past).
    # Receptive field = 1 + 2*(kernel_size-1)*sum(dilations) = 125 h for the defaults, more than the 48-h window.
    inputs = keras.Input(shape=input_shape, name="window")
    x = inputs
    for d in dilations:
        y = layers.Conv1D(filters, kernel_size, padding="causal", dilation_rate=d, activation="relu", name=f"tcn_d{d}_a")(x)
        if dropout > 0:
            y = layers.Dropout(dropout, name=f"tcn_d{d}_drop")(y)
        y = layers.Conv1D(filters, kernel_size, padding="causal", dilation_rate=d, activation="relu", name=f"tcn_d{d}_b")(y)
        if x.shape[-1] != filters:                         # 1x1 conv so residual shapes match
            x = layers.Conv1D(filters, 1, padding="same", name=f"tcn_d{d}_skip")(x)
        x = layers.Add(name=f"tcn_d{d}_residual")([x, y])
    x = layers.Cropping1D(cropping=(input_shape[0] - 1, 0), name="last_step")(x)   # keep the last time step
    x = layers.Flatten(name="flatten")(x)
    model = keras.Model(inputs, forecast_head(x, inputs, horizon, anchor), name="TCN")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


MODEL_REGISTRY.update({"SimpleRNN": partial(build_rnn, cell="SimpleRNN"),
                       "LSTM": partial(build_rnn, cell="LSTM"),
                       "GRU": partial(build_rnn, cell="GRU"),
                       "TCN": build_tcn})
DEFAULT_HP.update({"SimpleRNN": {"units": 64, "num_layers": 1, "dropout": 0.0, "anchor": False},
                   "LSTM": {"units": 64, "num_layers": 1, "dropout": 0.0, "anchor": False},
                   "GRU": {"units": 64, "num_layers": 1, "dropout": 0.0, "anchor": False},
                   "TCN": {"filters": 32, "kernel_size": 3, "dilations": (1, 2, 4, 8, 16), "dropout": 0.0, "anchor": False}})
```
Note: `fit_network` caches runs by `json.dumps(hp)`. Tuples such as `dilations` become lists in JSON, which is fine.

---

## 3. Stage 3 (Lab 11, 15%): full project demonstration

### Rubric → what to show
| Criterion (pts) | Evidence |
|---|---|
| All models + end-to-end narrative (6.0) | add the Transformer (code below); the notebook reads top to bottom as one story (§6.1 order of the brief) |
| Final test comparisons (3.0) | **lock** the finalist (config + epochs), evaluate the untouched test once, one final table with every model and baseline |
| HPO evidence (2.0) | a documented **validation-only budget** for one promising model (for example 30 random-search or Optuna/KerasTuner trials over lr, units/d_model, dropout, anchor, batch size); trials table + plot; why the winner won |
| Advanced analysis (1.0) | time/frequency insight (periodogram/FFT of the training series: peaks at 24 h and 12 h, weak 168 h) + at least one **failure regime** (holidays, Eid-type days, evening ramp hours) |
| Reliability + limitations (1.0) | uncertainty bands (for example empirical residual quantiles from validation applied to test, or the 3-seed spread), robustness/sensitivity (lookback, temperature ablation, seeds), limitations |
| Live explanation & reproducibility (2.0) | GitHub commit, environment (`artifacts/environment.json`), run order (README), saved model, smoke test (§13.2) |

### Final-test protocol (lock first, then test once)
1. Choose the finalist on validation only (mean of 3 seeds).
2. Lock: architecture, hyperparameters, and the number of epochs = best validation epoch of the selected run.
3. *Optionally* refit on train + validation (Lab 3 B7): refit the scaler on train+val, rebuild windows **inside** the combined block, and train for the locked number of epochs with no early stopping. State clearly which version is evaluated.
4. Evaluate the test block **once**; produce the final table (every model and baseline, same metrics) and the per-horizon plot.
5. Do not change anything after seeing test results (brief §9.2: no cherry-picking, no altering the test set).

### Ideas that directly address the Stage-1 risk
* **Holiday/special-day flag** (future-known calendar → allowed input): 1 on Moroccan public holidays (the dict `HOLIDAYS_2017` in §11) and optionally Ramadan days. Test it as an ablation on validation.
* **Error by regime**: RMSE by hour of day, weekday vs weekend, holiday vs normal day, month. Use it to identify the failure regime.
* **Rolling-origin backtesting** (Lecture 2.5): refit the finalist at several origins in the train+val period and report mean ± spread.
* **Temperature ablation**: add a lagged temperature channel (from the same window) and compare on validation. It is allowed only as a lagged input. Expect it to interact with the seasonal shift; explain the result either way.

### Starter code: Transformer encoder (tested)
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
* Every figure and table in the report must come from a labelled notebook cell with the **same number** (Fig. 1 to Fig. 10 and Tables 1 to 11 already follow this; the PNGs are saved in `figures/`).
* Template sections: abstract · introduction & related work (cite Salam & El Hibaoui 2018) · dataset (Tables 1–3, Figs. 3–5) · methodology (evaluation contract, leakage checklist, models, HPO) · results (final table, per-horizon, failure regime) · conclusion & limitations · references · **member contributions**.

## 5. Git hygiene (individual marks depend on it)
* Every member commits their own work under their own GitHub account, with meaningful messages ("Add LSTM/GRU builders and default runs", not "update").
* Before each demo: restart → Run all → save with outputs → commit → record the commit hash.
* Never commit `fast_mode/` folders, credentials, or absolute paths (`.gitignore` already covers the first).
