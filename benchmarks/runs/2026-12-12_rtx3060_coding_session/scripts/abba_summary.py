
import json, statistics, sys
sys.path.insert(0, r"E:\TierWise\repo\src")
from tierwiseai.bench import run_alternating_session, write_report
S=r"E:\TierWise\results\2026-12-12_coding_session_study"
out={}
for tag in ("session1-codingrepack-vs-agenticrepack","session2-codingrepack-vs-stock","session2b-codingrepack-vs-stock-rerun"):
    d=json.load(open(S+"\\abba-runs-detail-"+tag+".json")); m=json.load(open(S+"\\abba-measurements-"+tag+".json"))
    rep=run_alternating_session({"name":d["config_a"]},{"name":d["config_b"]},measurements=m)
    write_report(S+"\\abba-"+tag+".json", rep)
    runs=d["runs"]; A=[r for r in runs if r["label"]=="A"]; B=[r for r in runs if r["label"]=="B"]
    ga=statistics.fmean(r["gen_tokens_per_second"] for r in A); gb=statistics.fmean(r["gen_tokens_per_second"] for r in B)
    pa=statistics.fmean(r["prompt_tokens_per_second"] for r in A); pb=statistics.fmean(r["prompt_tokens_per_second"] for r in B)
    s={"config_a":d["config_a"],"config_b":d["config_b"],"gen_a":ga,"gen_b":gb,"gen_b_minus_a":gb-ga,"gen_pct":100*(gb-ga)/ga,
       "pp_a":pa,"pp_b":pb,"pp_b_minus_a":pb-pa,"pp_pct":100*(pb-pa)/pa,"abba_v1_gen_delta":rep["deltas"]["gen_tok_s_mean"],"abba_v1_pp_delta":rep["deltas"]["prompt_tok_s_mean"],
       "wall_s":d["session_wall_time_s"],"temp_min":min(r["temp_c_min"] for r in runs),"temp_max":max(r["temp_c_max"] for r in runs),
       "enforced_power_limit_w":sorted(set(r["enforced_power_limit_w"] for r in runs)),"power_limit_w":sorted(set(str(r["power_limit_w"]) for r in runs)),
       "power_draw_mean_by_run":[round(r["power_draw_w_mean"],1) for r in runs],"vram_peak_by_run":[r["vram_peak_mib"] for r in runs],
       "per_run_gen":[round(r["gen_tokens_per_second"],3) for r in runs],"text_hashes_identical_across_A_B":len({tuple(x["text_sha256"] for x in r["samples"]) for r in runs})==1,
       "distinct_output_hash_sets":len({tuple(x["text_sha256"] for x in r["samples"]) for r in runs})}
    out[tag]=s
json.dump(out,open(S+"\\abba-summary-all-sessions.json","w"),indent=1)
for k,v in out.items(): print(k, json.dumps({a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()}))
