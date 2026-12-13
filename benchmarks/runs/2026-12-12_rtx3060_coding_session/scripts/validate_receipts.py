
import json, glob, sys
sys.path.insert(0, r"E:\TierWise\repo\src")
from tierwiseai.receipt import validate_receipt, canonical_bytes
S = r"E:\TierWise\results\2026-12-12_coding_session_study"
def hasfloat(o):
    if isinstance(o, float): return True
    if isinstance(o, dict): return any(hasfloat(v) for v in o.values())
    if isinstance(o, list): return any(hasfloat(v) for v in o)
    return False
lines=[]
for f in sorted(glob.glob(S + r"\receipt-*.json")):
    r = json.load(open(f))
    try: validate_receipt(r); v = "validate_receipt OK"
    except Exception as e: v = "validate FAIL: " + repr(e)[:300]
    try: canonical_bytes(r); c = "canonical OK"
    except Exception as e: c = "canonical FAIL " + repr(e)[:100]
    lines.append("%s %s %s %s %s floats=%s" % (f.split("\\")[-1], r.get("schema_version"), r.get("stage"), v, c, hasfloat(r)))
d = json.load(open(S + r"\quality-gate-coding-repack-vs-stock-forced-kl.json")); c = d["comparisons"][0]; o = c["overall"]
lines.append("kl_mode=%s verdict=%s kl_verdict=%s kl_status=%s support=%s" % (c.get("kl_mode"), c.get("verdict"), o.get("kl_verdict"), o.get("kl_status"), o.get("kl_support")))
lines.append(json.dumps({k: o.get(k) for k in ("kl_divergence","kl_divergence_max","top1_agreement","kl_positions","kl_leftover_positions","kl_closed_positions","kl_intersection_positions","top1_hits","top1_n")}))
lines.append(json.dumps(c.get("error_bars")))
for row in c["domains"]: lines.append(json.dumps({k: row.get(k) for k in ("domain","kl_divergence","kl_divergence_max","top1_agreement","kl_verdict","kl_leftover_positions","kl_closed_positions","kl_intersection_positions")}))
rq = json.load(open(S + r"\receipt-qgate-coding-repack-vs-stock-forced-kl.json")); lines.append(json.dumps(rq["metrics"])[:1500])
open(S + r"\receipt-validation.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines))
