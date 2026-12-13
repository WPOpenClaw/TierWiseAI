
import sys, glob, os
sys.path.insert(0, r"E:\TierWise\repo\src")
from tierwiseai.trace import read_trace, write_trace
S=r"E:\TierWise\results\2026-12-12_coding_session_study"
for d,out in (("capture_profile_n160","coding_profile_merged.mct1"),("capture_eval_n160","coding_eval_merged.mct1"),("capture_control_agentic_n160","control_agentic_merged.mct1")):
    files=sorted(glob.glob(S+"\\"+d+"\\*.mct1")); recs=[]; g=None; nl=None; nu=None
    for f in files:
        t=read_trace(f)
        if g is None: g=t["groups"]; nl=t["n_layer"]; nu=t["n_expert_used"]
        else: assert t["groups"]==g and t["n_layer"]==nl, f
        recs += [(r["layer"], r["experts_per_token"], r["ids"]) for r in t["records"]]
    write_trace(S+"\\"+out, nl, nu, g, recs)
    t2=read_trace(S+"\\"+out); print(out, len(files), "files", len(t2["records"]), "records")
