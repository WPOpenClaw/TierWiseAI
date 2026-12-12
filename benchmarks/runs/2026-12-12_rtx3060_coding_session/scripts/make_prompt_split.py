
import json, glob, hashlib, re, os
S=r"E:\TierWise\results\2026-12-12_coding_session_study"
R=r"E:\TierWise\repo\src\tierwiseai\prompts"
def load(d): return {os.path.basename(f):open(f,encoding="utf-8").read() for f in sorted(glob.glob(d+r"\*.txt"))}
P=load(S+r"\profile_sessions"); E=load(S+r"\eval_sessions")
def sep(d): return "\n\n".join(t.strip() for t in d.values())+"\n"
open(S+r"\coding_profile_prompts.txt","w",encoding="utf-8",newline="\n").write(sep(P))
open(S+r"\coding_eval_prompts.txt","w",encoding="utf-8",newline="\n").write(sep(E))
def sh(t,n=8):
    w=re.findall(r"\w+",t.lower()); return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}
sp=sh(sep(P)); se=sh(sep(E))
rep={}
for f in ("agentic.txt","coding.txt","code.txt","agentic_tools.txt"):
    t=open(R+"\\"+f,encoding="utf-8").read(); s=sh(t); rep[f]={"vs_profile":len(s&sp),"vs_eval":len(s&se)}
lines=lambda d:{l.strip() for t in d.values() for l in t.splitlines() if len(l.strip())>15}
man={"schema":"coding_session_study.prompt_split/1",
 "profile":{"file":"coding_profile_prompts.txt","sessions":list(P),"chars":len(sep(P)),"sha256":hashlib.sha256(sep(P).encode()).hexdigest()},
 "eval":{"file":"coding_eval_prompts.txt","sessions":list(E),"chars":len(sep(E)),"sha256":hashlib.sha256(sep(E).encode()).hexdigest(), "per_session_sha256":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in E.items()}},
 "leak_check":{"shared_8gram_shingles_profile_vs_eval":len(sp&se),"shared_nontrivial_lines_profile_vs_eval":len(lines(P)&lines(E)),"shared_session_files":sorted(set(P)&set(E)),"shared_8gram_with_repo_prompts":rep}}
json.dump(man,open(S+r"\prompt_split_manifest.json","w"),indent=1)
print(json.dumps(man["leak_check"]), man["profile"]["chars"], man["eval"]["chars"])
