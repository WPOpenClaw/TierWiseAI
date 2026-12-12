
import json, sys, time, os, subprocess, statistics, hashlib, threading, glob
from pathlib import Path
from tierwiseai.spec_ab import _wait_ready, _stop, free_port
from tierwiseai.bench import session_order
from tierwiseai.telemetry import NVIDIA_SMI_QUERY
O = Path(r"E:\TierWise\results\2026-12-12_coding_session_study")
M = r"E:\TierWise\models"; R = r"E:\TierWise\results"
PLE = M + r"\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
SERVER = r"E:\TierWise\llama\bin\llama-server.exe"
REP = ["-ngl", "99", "--fit", "off", "-ot", r"\.weight\.cold$=CPU"]
CONFIGS = {
 "coding-repack": (R + r"\repack-2026-12-12-q4km-coding.gguf", REP),
 "agentic-repack": (R + r"\repack-2026-12-12-q4km-agentic.gguf", REP),
 "stock-q4km-fit-on": (M + r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", ["--fit", "on"]),
}
tag, ca, cb = sys.argv[1], sys.argv[2], sys.argv[3]
FILES = sorted(glob.glob(str(O / "eval_sessions" / "*.txt"))); NPRED = 256
def post(url, body, timeout=1800):
    import urllib.request
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
def num(s):
    try: return float(s)
    except Exception: return None
tele_csv = O / ("gpu-telemetry-%s.csv" % tag)
samples = []; stop_evt = threading.Event()
def sampler():
    with tele_csv.open("w", encoding="utf-8") as f:
        f.write("wall_epoch," + NVIDIA_SMI_QUERY + "\n")
        while not stop_evt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=" + NVIDIA_SMI_QUERY, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
                parts = [p.strip() for p in out.split(",")]
                t = time.time(); f.write("%.2f,%s\n" % (t, out)); f.flush()
                samples.append((t, {"power_w": num(parts[1]), "mem": num(parts[6]), "plim": num(parts[7]) if parts[7] not in ("[N/A]","") else None, "elim": num(parts[8]) if parts[8] not in ("[N/A]","") else None, "temp": num(parts[2]), "clk": num(parts[4])}))
            except Exception: pass
            stop_evt.wait(1.0)
th = threading.Thread(target=sampler, daemon=True); th.start()
T_SESSION0 = time.time()
order = session_order("abba"); seen = set(); runs = []
cfgs = {"A": ca, "B": cb}
for i, label in enumerate(order):
    name = cfgs[label]; model, args = CONFIGS[name]; state = "cold" if label not in seen else "warm"; seen.add(label)
    port = free_port()
    argv = [SERVER, "-m", model, "--ple", PLE, "-c", "4096", "--parallel", "1", "--host", "127.0.0.1", "--port", str(port)] + args
    log = O / ("server-%s-run%d-%s-%s.log" % (tag, i + 1, label, name))
    row = {"run_index": i, "label": label, "config_name": name, "state": state, "argv": argv, "samples": []}
    with log.open("wb") as lf:
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT); t0 = time.time()
        try:
            if not _wait_ready(p, "http://127.0.0.1:%d" % port, 900):
                row["status"] = "failed"; row["error"] = "not ready, exit %s" % p.poll()
            else:
                row["ready_s"] = round(time.time() - t0, 1); row["status"] = "ok"
                post("http://127.0.0.1:%d/completion" % port, {"prompt": "Hello", "n_predict": 8, "temperature": 0, "cache_prompt": False})
                t_run0 = time.time()
                for fp in FILES:
                    text = Path(fp).read_text(encoding="utf-8"); t1 = time.time()
                    d = post("http://127.0.0.1:%d/completion" % port, {"prompt": text, "n_predict": NPRED, "temperature": 0, "cache_prompt": False, "seed": 0, "ignore_eos": True})
                    wall = time.time() - t1; tm = d.get("timings") or {}
                    row["samples"].append({"prompt": os.path.basename(fp)[:-4], "prompt_n": tm.get("prompt_n"), "prompt_tok_s": tm.get("prompt_per_second"), "gen_n": tm.get("predicted_n"), "gen_tok_s": tm.get("predicted_per_second"), "wall_s": wall, "text_sha256": hashlib.sha256((d.get("content") or "").encode()).hexdigest()})
                t_run1 = time.time()
        except Exception as e:
            row["status"] = "failed"; row["error"] = repr(e)[:400]
        finally:
            _stop(p)
    if row.get("status") == "ok":
        w = [s for t, s in samples if t_run0 <= t <= t_run1]
        pw = [x["power_w"] for x in w if x["power_w"] is not None]; tp = [x["temp"] for x in w if x["temp"] is not None]
        row["power_draw_w_mean"] = statistics.fmean(pw) if pw else None; row["power_draw_w_max"] = max(pw) if pw else None
        row["vram_peak_mib"] = max([x["mem"] for x in w if x["mem"] is not None] or [None]) if w else None
        row["power_limit_w"] = next((x["plim"] for x in w if x["plim"] is not None), None)
        row["enforced_power_limit_w"] = next((x["elim"] for x in w if x["elim"] is not None), None)
        row["sm_clock_mhz_mean"] = statistics.fmean([x["clk"] for x in w if x["clk"] is not None] or [0])
        row["temp_c_min"] = min(tp) if tp else None; row["temp_c_max"] = max(tp) if tp else None
        g = [s["gen_tok_s"] for s in row["samples"] if s.get("gen_tok_s")]; pp = [s["prompt_tok_s"] for s in row["samples"] if s.get("prompt_tok_s")]; wl = [s["wall_s"] for s in row["samples"]]
        row["gen_tokens_per_second"] = statistics.fmean(g); row["prompt_tokens_per_second"] = statistics.fmean(pp); row["latency_s"] = statistics.fmean(wl)
    runs.append(row)
    print("RUN", i + 1, label, name, state, row.get("status"), row.get("error"), "ready", row.get("ready_s"), "gen_mean", row.get("gen_tokens_per_second"), "pp_mean", row.get("prompt_tokens_per_second"), "Tmax", row.get("temp_c_max"), "elim", row.get("enforced_power_limit_w"), flush=True)
    time.sleep(5)
stop_evt.set(); th.join(timeout=5)
wall_total = time.time() - T_SESSION0
(O / ("abba-measurements-%s.json" % tag)).write_text(json.dumps([{k: r.get(k) for k in ("gen_tokens_per_second", "prompt_tokens_per_second", "latency_s", "power_limit_w", "enforced_power_limit_w")} for r in runs], indent=1), encoding="utf-8")
(O / ("abba-runs-detail-%s.json" % tag)).write_text(json.dumps({"schema": "tierwise.abba_runs_detail/1", "tag": tag, "config_a": ca, "config_b": cb, "ctx": 4096, "n_predict": NPRED, "eval_sessions": [os.path.basename(f)[:-4] for f in FILES], "sampling": "temperature 0, seed 0, ignore_eos, cache_prompt false, one 8-token warm-up excluded", "session_wall_time_s": wall_total, "server": SERVER, "runs": runs}, indent=1), encoding="utf-8")
print("DONE", tag, "wall_s", round(wall_total, 1), flush=True)
