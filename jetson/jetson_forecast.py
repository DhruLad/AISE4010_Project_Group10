# AISE 4010 Group 10 - on-device check of the locked final model (NVIDIA Jetson Orin Nano Super).
# Written by section 35 of AISE4010_Project_Group10.ipynb; do not edit here (edit the notebook and re-run it).
#
# Needs only Python 3 and NumPy (no TensorFlow), like the Lab-6 Jetson program. If the LiteRT runtime
# (pip package ai-edge-litert) happens to be installed, the TensorFlow Lite files are timed as well.
#
# Usage (in this folder):
#     python3 jetson_forecast.py              agreement with Keras, test RMSE and latency of every exported model (1-2 min)
#     python3 jetson_forecast.py --power      the same, plus board power from tegrastats (run `sudo -v` first)
#     python3 jetson_forecast.py --long 20000 only N back-to-back forecasts (watch them with `sudo tegrastats` in a 2nd window)
# Results: jetson_results.json and jetson_results_log.txt (copy both back into the project's artifacts/jetson/ folder).
import glob, hashlib, json, os, platform, re, shlex, subprocess, sys, time
from datetime import datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def read(path):
    try:
        with open(path, errors="ignore") as f:
            return f.read().strip("\x00\n ")
    except Exception:
        return ""


# ------------------------------------------------------------------ the model program: Keras layers in NumPy
def load_program(path):
    z = np.load(path, allow_pickle=False)
    spec = json.loads(str(z["graph"]))
    weights = {k: z[k] for k in z.files if k != "graph"}
    return spec, weights


def softmax(a, axis=-1):
    a = a - a.max(axis=axis, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=axis, keepdims=True)


def sinusoidal(n_tokens, d):
    pos = np.arange(n_tokens)[:, None]
    div = np.exp(-np.log(10000.0) * np.arange(0, d, 2) / d)
    pe = np.zeros((n_tokens, d), np.float32)
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)[:, : d // 2]
    return pe[None]


ACT = {"relu": lambda x: np.maximum(x, 0.0), "linear": lambda x: x, "tanh": np.tanh,
       "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x))}


def forward(spec, W, X):
    # runs the layers in the stored (topological) order; every layer reads the outputs of its inbound layers
    out = {}
    for L in spec["layers"]:
        name, kind, cfg = L["name"], L["class"], L["config"]
        ins = [out[i] for i in L["inbound"]] if L["inbound"] else [X]
        x = ins[0]
        w = [W[f"{name}/{i}"] for i in range(L["n_weights"])]
        if kind == "InputLayer":
            y = X
        elif kind == "Flatten":
            y = x.reshape(x.shape[0], -1)
        elif kind == "Dense":
            y = ACT[cfg.get("activation", "linear")](x @ w[0] + w[1])
        elif kind == "Activation":
            y = ACT[cfg["activation"]](x)
        elif kind == "Dropout":
            y = x                                                   # inference: dropout does nothing
        elif kind == "Add":
            y = ins[0]
            for o in ins[1:]:
                y = y + o
        elif kind == "SeasonalNaiveAnchor":
            start = x.shape[1] - cfg["season"]
            y = x[:, start:start + cfg["horizon"], cfg["target_index"]]
        elif kind == "Reshape":
            y = x.reshape((x.shape[0],) + tuple(cfg["target_shape"]))
        elif kind == "SinusoidalPositionalEncoding":
            y = x + sinusoidal(x.shape[1], x.shape[2])
        elif kind == "LayerNormalization":
            mu = x.mean(axis=-1, keepdims=True)
            var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
            y = (x - mu) / np.sqrt(var + cfg["epsilon"]) * w[0] + w[1]
        elif kind == "MultiHeadAttention":                         # Q, K, V projections, softmax(QK^T / sqrt(dk)) V, output projection
            q_in, v_in = ins[0], ins[1] if len(ins) > 1 else ins[0]
            q = np.einsum("btd,dhk->bthk", q_in, w[0]) + w[1]
            k = np.einsum("btd,dhk->bthk", v_in, w[2]) + w[3]
            v = np.einsum("btd,dhk->bthk", v_in, w[4]) + w[5]
            a = softmax(np.einsum("bqhk,bshk->bhqs", q, k) / np.sqrt(q.shape[-1]))
            y = np.einsum("bhqs,bshk->bqhk", a, v)
            y = np.einsum("bqhk,hkd->bqd", y, w[6]) + w[7]
        elif kind == "Cropping1D":
            a, b = cfg["cropping"]
            y = x[:, a:x.shape[1] - b]
        else:
            raise ValueError("layer type not supported by this program: " + kind)
        out[name] = y.astype(np.float32)
    return out[spec["output"]]


def content_sha(path):
    # SHA-256 of the content (for .npz: of the arrays, so the hash does not depend on zip timestamps)
    h = hashlib.sha256()
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        for k in sorted(z.files):
            h.update(k.encode()); h.update(np.ascontiguousarray(z[k]).tobytes())
    else:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def nan_if_none(v):
    return float("nan") if v is None else v


def time_one(fn, X, n, warmup=100):
    for i in range(warmup):
        fn(X[i % len(X)][None])
    lat = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn(X[i % len(X)][None])
        lat[i] = time.perf_counter() - t0
    return 1e3 * lat                                                 # milliseconds


# ------------------------------------------------------------------ device information and power
def device_info():
    mem = re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo"))
    pm = sh("nvpmodel -q 2>/dev/null | head -1") or sh("sudo -n nvpmodel -q 2>/dev/null | head -1")
    return {"model": read("/proc/device-tree/model") or platform.node(), "is_jetson": os.path.exists("/etc/nv_tegra_release"),
            "l4t": read("/etc/nv_tegra_release").split(",")[0], "power_mode": pm, "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "ram_total_MB": round(int(mem.group(1)) / 1024) if mem else None,
            "os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__}


def rss_mb():
    m = re.search(r"VmRSS:\s+(\d+)", read("/proc/self/status"))
    return round(int(m.group(1)) / 1024, 1) if m else None


POWER_RAIL = re.compile(r"(?:VDD_IN|VIN_SYS_5V0|POM_5V_IN) (\d+)mW")     # whole-board input power (rail name depends on the Jetson model)
STAMP = re.compile(r"(\d\d)-(\d\d)-(\d{4}) (\d\d):(\d\d):(\d\d)")          # time stamp at the start of each tegrastats line


def tegrastats(action, logfile=None):
    for prefix in ("", "sudo -n "):
        cmd = prefix + ("tegrastats --start --interval 200 --logfile " + shlex.quote(logfile) if action == "start" else "tegrastats --stop")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode == 0:
            return True
    return False


def parse_tegrastats(path):
    # one row per reading: (time stamp in s or None, board power mW, RAM used MB, mean CPU load %)
    rows = []
    for line in read(path).splitlines():
        p = POWER_RAIL.search(line)
        if not p:
            continue
        s = STAMP.search(line)
        t = time.mktime((int(s.group(3)), int(s.group(1)), int(s.group(2)), int(s.group(4)), int(s.group(5)), int(s.group(6)), 0, 0, -1)) if s else None
        r = re.search(r"RAM (\d+)/(\d+)MB", line)
        c = re.search(r"CPU \[([^\]]*)\]", line)
        loads = [int(v) for v in re.findall(r"(\d+)%@", c.group(1))] if c else []
        rows.append((t, int(p.group(1)), int(r.group(1)) if r else None, float(np.mean(loads)) if loads else None))
    return rows


def split_phases(rows, t0, t1, t2):
    # idle = [t0, t1), forecasting = [t1, t2). Time stamps are whole seconds, so keep the readings that lie fully inside
    # a phase (skipping its first second); without usable time stamps, split the readings by the share of time.
    if rows and all(r[0] is not None for r in rows):
        idle = [r for r in rows if t0 + 1 <= r[0] and r[0] + 1 <= t1]
        load = [r for r in rows if t1 + 1 <= r[0] and r[0] + 1 <= t2]
        if idle and load:
            return idle, load, "time stamps"
    k = int(len(rows) * (t1 - t0) / (t2 - t0))
    return rows[1:max(k - 1, 1)], rows[k + 2:], "share of time"


# ------------------------------------------------------------------ main
def main():
    args = sys.argv[1:]
    out_file = args[args.index("--out") + 1] if "--out" in args else os.path.join(HERE, "jetson_results.json")
    n_lat = int(args[args.index("--n") + 1]) if "--n" in args else 2000
    dev = device_info()
    say("Device:", json.dumps(dev))
    b = np.load(os.path.join(HERE, "deployment_bundle.npz"), allow_pickle=False)
    X, y_kw, mean, std = b["X_test"].astype(np.float32), b["y_test_kw"], float(b["scaler"][0]), float(b["scaler"][1])
    refs = {k[len("keras_pred_kw__"):]: b[k] for k in b.files if k.startswith("keras_pred_kw__")}
    programs = sorted(glob.glob(os.path.join(HERE, "*_numpy.npz")))
    final_name = str(b["final_name"]) if "final_name" in b.files else None
    if not programs:
        say("No *_numpy.npz program in this folder: copy the whole jetson folder from the notebook run.")
        return
    main_prog = programs[0]                                          # final_model_numpy.npz sorts first when it exists

    if "--long" in args:                                             # Lab-6 style long run for tegrastats watching
        n = int(args[args.index("--long") + 1])
        spec, W = load_program(main_prog)
        say("Running", n, "back-to-back forecasts with", spec["name"], "... (watch `sudo tegrastats` in a second window)")
        t0 = time.perf_counter()
        for i in range(n):
            forward(spec, W, X[i % len(X)][None])
        say("done: %.3f ms per forecast" % (1e3 * (time.perf_counter() - t0) / n))
        return

    results = {"run_at": datetime.now().isoformat(timespec="seconds"), "device": dev, "n_test_windows": int(len(X)),
               "latency_repeats": n_lat, "numpy_runs": [], "litert_runs": [], "power": None,
               "files_sha256": {os.path.basename(p): content_sha(p)
                                for p in sorted(glob.glob(os.path.join(HERE, "*.npz")) + glob.glob(os.path.join(HERE, "*.tflite")))}}
    rss0 = rss_mb()
    for path in programs:
        spec, W = load_program(path)
        t0 = time.perf_counter()
        pred_kw = forward(spec, W, X).astype(np.float64) * std + mean
        t_batch = time.perf_counter() - t0
        ref = refs.get(spec["name"])
        lat = time_one(lambda x: forward(spec, W, x), X, n_lat)
        r = {"model": spec["name"], "file": os.path.basename(path), "params": spec["params"],
             "size_kB": round(os.path.getsize(path) / 1e3, 1), "runtime": "NumPy " + np.__version__,
             "max_abs_diff_vs_keras_kW": float(np.abs(pred_kw - ref).max()) if ref is not None else None,
             "test_RMSE_kW": float(np.sqrt(np.mean((y_kw - pred_kw) ** 2))),
             "latency_median_ms": float(np.median(lat)), "latency_p99_ms": float(np.percentile(lat, 99)),
             "batch_throughput_windows_per_s": float(len(X) / t_batch), "process_RSS_MB": rss_mb()}
        results["numpy_runs"].append(r)
        say("%-28s NumPy: max|diff vs Keras| %.4f kW | test RMSE %.1f kW | median %.3f ms, p99 %.3f ms per forecast | %.0f windows/s (batch)"
            % (spec["name"], nan_if_none(r["max_abs_diff_vs_keras_kW"]), r["test_RMSE_kW"], r["latency_median_ms"],
               r["latency_p99_ms"], r["batch_throughput_windows_per_s"]))

    try:                                                             # optional: the TensorFlow Lite files with LiteRT
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
        ref = refs.get(final_name)                                   # the .tflite files hold the final model
        for path in sorted(glob.glob(os.path.join(HERE, "*.tflite"))):
            for th in (1, os.cpu_count() or 1):
                it = Interpreter(model_path=path, num_threads=th)
                i_in, i_out = it.get_input_details()[0], it.get_output_details()[0]
                it.resize_tensor_input(i_in["index"], list(X.shape)); it.allocate_tensors()
                it.set_tensor(i_in["index"], X); it.invoke()
                pred_kw = it.get_tensor(i_out["index"]).astype(np.float64) * std + mean
                it.resize_tensor_input(i_in["index"], [1] + list(X.shape[1:])); it.allocate_tensors()

                def one(x, it=it, i_in=i_in, i_out=i_out):
                    it.set_tensor(i_in["index"], x); it.invoke(); return it.get_tensor(i_out["index"])
                lat = time_one(one, X, n_lat)
                r = {"file": os.path.basename(path), "threads": th, "size_kB": round(os.path.getsize(path) / 1e3, 1),
                     "max_abs_diff_vs_keras_kW": float(np.abs(pred_kw - ref).max()) if ref is not None else None,
                     "test_RMSE_kW": float(np.sqrt(np.mean((y_kw - pred_kw) ** 2))),
                     "latency_median_ms": float(np.median(lat)), "latency_p99_ms": float(np.percentile(lat, 99))}
                results["litert_runs"].append(r)
                say("%-28s LiteRT %d thread(s): max|diff| %.4f kW | median %.3f ms" % (r["file"], th, nan_if_none(r["max_abs_diff_vs_keras_kW"]), r["latency_median_ms"]))
    except ImportError:
        say("LiteRT not installed: TensorFlow Lite files skipped (optional; NumPy results above are the main check).")

    if "--power" in args:                                            # whole-board power: 5 s idle, then 10 s of forecasts
        say("Measuring board power with tegrastats: 5 s idle, then 10 s of forecasts ...")
        logf = os.path.join(HERE, "tegrastats.log")
        tegrastats("stop")                                           # no leftover tegrastats from an earlier run
        if os.path.exists(logf):
            os.remove(logf)
        if tegrastats("start", logf):
            t0 = time.time()
            time.sleep(5.0)
            spec, W = load_program(main_prog)
            t1 = time.time()
            n, t_end = 0, t1 + 10.0
            while time.time() < t_end:
                forward(spec, W, X[n % len(X)][None]); n += 1
            t2 = time.time()
            tegrastats("stop")
            time.sleep(1.0)                                          # let tegrastats finish writing its log
            rows = parse_tegrastats(logf)
            idle, load, split = split_phases(rows, t0, t1, t2)
            if idle and load:
                p_idle, p_load = float(np.mean([r[1] for r in idle])), float(np.mean([r[1] for r in load]))
                ram, cpu = [r[2] for r in load if r[2] is not None], [r[3] for r in load if r[3] is not None]
                results["power"] = {"model": spec["name"], "idle_VDD_IN_mW": p_idle, "load_VDD_IN_mW": p_load,
                                    "forecasts_in_10_s": n, "ms_per_forecast": 1e3 * (t2 - t1) / n,
                                    "approx_energy_above_idle_mJ_per_forecast": (p_load - p_idle) * (t2 - t1) / n,
                                    "ram_used_MB": float(np.median(ram)) if ram else None,
                                    "mean_cpu_load_pct_load": float(np.mean(cpu)) if cpu else None,
                                    "samples_idle": len(idle), "samples_load": len(load), "phases_split_by": split}
                say("Power (VDD_IN, whole board): idle %.0f mW, while forecasting %.0f mW, %d forecasts in 10 s (%d + %d readings)"
                    % (p_idle, p_load, n, len(idle), len(load)))
            else:
                lines = read(logf).splitlines()
                say("Power skipped: tegrastats wrote %d line(s) to %s, %d with a whole-board power reading (need some in each phase)."
                    % (len(lines), logf, len(rows)))
                if lines:
                    say("First tegrastats line:", lines[0][:400])
        else:
            say("tegrastats could not be started (run `sudo -v` first, then this program again). Power skipped.")
    else:
        say("Board power not measured (add --power, after `sudo -v`, to measure it).")

    results["process_RSS_MB_before_models"] = rss0
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(os.path.dirname(out_file), os.path.basename(out_file).replace(".json", "_log.txt")), "w") as f:
        f.write("\n".join(LOG) + "\n")
    say("Saved", out_file)


if __name__ == "__main__":
    main()
