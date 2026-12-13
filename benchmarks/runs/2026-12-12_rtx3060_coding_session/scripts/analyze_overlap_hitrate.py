
import json, glob, os, sys, random, statistics
sys.path.insert(0, r"E:\TierWise\repo\src")
from tierwiseai.trace import read_trace
S=r"E:\TierWise\results\2026-12-12_coding_session_study"; R=r"E:\TierWise\results"
def load_rep(p):
    j=json.load(open(p)); L=j["layers"]
    return j, {int(k):(v["n_hot"], list(v["order"][:v["n_hot"]])) for k,v in L.items()}
jc,C=load_rep(S+r"\repack-report-coding.json"); ja,A=load_rep(R+r"\repack-report-2026-12-12-q4km-agentic.json")
prof=lambda p:{int(k):v for k,v in json.load(open(p))["layers"].items()}
Pc=prof(S+r"\profile-coding-2026-12-12.json"); Pa=prof(R+r"\profile-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf-agentic.json")
Pe=prof(S+r"\profile-coding-heldout-eval-2026-12-12.json"); Pk=prof(S+r"\profile-control-agentic-n160-2026-12-12.json")
layers=sorted(C); assert layers==sorted(A)==sorted(Pe), (len(C),len(A),len(Pe))
def cov(H,P,ls=layers):
    tot=sum(sum(P[l]) for l in ls); hit=sum(P[l][e] for l in ls for e in H[l][1] if e<len(P[l])); return hit/tot
def hot(H): return {l:set(H[l][1]) for l in layers}
hc,ha=hot(C),hot(A)
nh=lambda H:[H[l][0] for l in layers]
inter=sum(len(hc[l]&ha[l]) for l in layers); uni=sum(len(hc[l]|ha[l]) for l in layers)
def topk_hot(P,H): # per-layer top-k by profile P using same per-layer n_hot as H
    return {l:(H[l][0], sorted(range(len(P[l])), key=lambda e:(-P[l][e],e))[:H[l][0]]) for l in layers}
Kc=topk_hot(Pk,A)   # control: agentic n160 profile, agentic repack per-layer slot counts
Kcc=topk_hot(Pk,C)
tot_e=sum(sum(Pe[l]) for l in layers)
unif=sum(H_n/256*sum(Pe[l]) for l,H_n in ((l,A[l][0]) for l in layers))/tot_e
unif_c=sum(C[l][0]/256*sum(Pe[l]) for l in layers)/tot_e
# per-session eval counts
def sess_counts(d):
    out={}
    for f in sorted(glob.glob(S+"\\"+d+"\\*.mct1")):
        t=read_trace(f); c={l:[0]*256 for l in layers}
        for r in t["records"]:
            for e in r["ids"]: c[r["layer"]][e]+=1
        out[os.path.basename(f)[:-5]]=c
    return out
SE=sess_counts("capture_eval_n160")
SP=sess_counts("capture_profile_n160")
chk=all(sum(SE[s][l][e] for s in SE)==Pe[l][e] for l in layers for e in range(256)); print("eval per-session counts sum to eval profile:",chk)
def cov_s(H,c): 
    return sum(c[l][e] for l in layers for e in H[l][1])/sum(sum(c[l]) for l in layers)
def agg(H,names):
    tot=sum(sum(SE[s][l]) for s in names for l in layers); hit=sum(SE[s][l][e] for s in names for l in layers for e in H[l][1]); return hit/tot
random.seed(20261212); names=list(SE)
def boot(H,n=2000):
    v=[]; 
    for _ in range(n): v.append(agg(H,[random.choice(names) for _ in names]))
    v.sort(); return v[int(.025*n)],v[int(.975*n)]
# paired bootstrap on coding-agentic difference
dv=[]
for _ in range(2000):
    s=[random.choice(names) for _ in names]; dv.append(agg(C,s)-agg(A,s))
dv.sort()
per_sess={s:{"coding_repack":cov_s(C,SE[s]),"agentic_repack":cov_s(A,SE[s]),"decode_tokens":sum(SE[s][0])/8} for s in names}
# leave-one-session-out within profile set (hot set from other 16 sessions with coding repack per-layer n_hot)
loo=[]
for held in SP:
    P2={l:[sum(SP[s][l][e] for s in SP if s!=held) for e in range(256)] for l in layers}
    H2=topk_hot(P2,C); loo.append(cov_s(H2,SP[held]))
res={"schema":"coding_session_study.expert_overlap_and_hitrate/1",
 "profile_method":"MCT1 trace of decode-step routing (LLAMA_MOE_CACHE_TRACE); prompt-prefill batches are NOT recorded by the trace. Each count is one routed expert choice of one generated token.",
 "n_layers":len(layers),
 "coding_repack":{"n_hot_total":sum(nh(C)),"per_layer_min":min(nh(C)),"per_layer_max":max(nh(C)),"estimated_gpu_mib":jc.get("estimated_gpu_mib"),"profile_decode_tokens_per_layer":sum(Pc[0])/8},
 "agentic_repack":{"n_hot_total":sum(nh(A)),"per_layer_min":min(nh(A)),"per_layer_max":max(nh(A)),"estimated_gpu_mib":ja.get("estimated_gpu_mib"),"profile_decode_tokens_per_layer":sum(Pa[0])/8},
 "overlap":{"shared_hot_experts":inter,"union":uni,"jaccard":inter/uni,"coding_only":sum(nh(C))-inter,"agentic_only":sum(nh(A))-inter,"per_layer_jaccard_min":min(len(hc[l]&ha[l])/len(hc[l]|ha[l]) for l in layers),"per_layer_jaccard_max":max(len(hc[l]&ha[l])/len(hc[l]|ha[l]) for l in layers)},
 "in_sample_profile_derived_coverage":{"coding_repack_on_coding_profile":cov(C,Pc),"agentic_repack_on_agentic_profile":cov(A,Pa),"coding_repack_reported_effective_hot_coverage":jc.get("effective_hot_coverage"),"agentic_repack_reported_effective_hot_coverage":ja.get("effective_hot_coverage")},
 "out_of_sample_on_coding_eval_prompts":{"eval_decode_tokens_per_layer":sum(Pe[0])/8,"eval_sessions":len(names),
   "coding_repack_hit_rate":cov(C,Pe),"coding_repack_hit_rate_ci95_session_bootstrap":boot(C),
   "agentic_repack_hit_rate":cov(A,Pe),"agentic_repack_hit_rate_ci95_session_bootstrap":boot(A),
   "coding_minus_agentic":cov(C,Pe)-cov(A,Pe),"coding_minus_agentic_ci95_session_bootstrap":[dv[50],dv[1949]],
   "uniform_baseline_same_slots_as_coding":unif_c,"uniform_baseline_same_slots_as_agentic":unif,
   "control_agentic_n160_profile_same_slots_as_agentic_repack":cov(Kc,Pe),"control_agentic_n160_profile_same_slots_as_coding_repack":cov(Kcc,Pe),
   "control_note":"analytic only: top-k per layer from a general agentic profile (agentic.txt + agentic_tools.txt, 160 decode tokens each, 321 tokens/layer) - no GGUF built",
   "per_session":per_sess},
 "other_hit_rates":{"coding_repack_on_agentic_profile":cov(C,Pa),"agentic_repack_on_coding_profile_insample_set":cov(A,Pc),"agentic_repack_on_control_agentic_n160":cov(A,Pk)},
 "leave_one_session_out_within_profile_set":{"mean":statistics.fmean(loo),"min":min(loo),"max":max(loo),"note":"hot set rebuilt from 16 of 17 profile sessions with the coding repack per-layer n_hot, scored on the held-out session"}}
json.dump(res,open(S+r"\expert_overlap_and_hitrate.json","w"),indent=1)
def f(x): return "%.4f"%x if isinstance(x,float) else x
print(json.dumps(res,default=f,indent=1)[:6000])
