# On-device check of the locked final model (NVIDIA Jetson Orin Nano Super)

Everything in this folder is **written by §35 of the main notebook** (the code lives in the notebook); do not edit it by hand.

| File | What it is |
|---|---|
| `jetson_forecast.py` | the device program: needs only Python 3 and NumPy (no TensorFlow), like the Lab-6 Jetson program |
| `final_model_numpy.npz` | the locked final model as a NumPy program (weights + layers in execution order) |
| `transformer_numpy.npz` | the screened Transformer, for comparison (multi-head attention in NumPy) |
| `deployment_bundle.npz` | the 1,681 test windows (already scaled), the true loads and the Keras forecasts |
| `final_model_*.tflite` | the final model in TensorFlow Lite (float32, float16, int8 dynamic range); timed only if LiteRT is installed |
| `deployment_manifest.json` | SHA-256 of every file, the scaler and the input description |

The program recomputes every test forecast on the device, compares it with the Keras forecast, recomputes the test RMSE, times one 24-hour forecast (2,000 repetitions) and, with `--power`, reads the board power with `tegrastats`. It writes `jetson_results.json` and `jetson_results_log.txt`, which go into `artifacts/jetson/`; re-running the notebook then adds the device rows to Table 34 and Fig. 27.

Lab-style run (laptop hotspot + SSH, as in Lab 6; full click-by-click steps in `docs/SETUP_GUIDE.md`, Part G):

```bash
# on the laptop, in the project folder
scp -r jetson aise4010@192.168.137.x:group10_jetson
# on the Jetson (ssh aise4010@192.168.137.x)
cd group10_jetson
sudo -v                          # lets the program read tegrastats (password as given by the TA)
python3 jetson_forecast.py --power
# back on the laptop, in the project's artifacts/jetson folder
scp aise4010@192.168.137.x:group10_jetson/jetson_results.json aise4010@192.168.137.x:group10_jetson/jetson_results_log.txt .
```
