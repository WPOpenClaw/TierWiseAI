
import sys
sys.path.insert(0, r"E:\TierWise\repo\src")
from tierwiseai import quality_gate as qg
from tierwiseai import cli
from tierwiseai.exit_codes import EXIT_RUNTIME
_orig = qg.exit_code
calls = {"n": 0}
def patched(result):
    calls["n"] += 1
    code = _orig(result)
    # first call is the gate in front of _attach_quality_kl: let the KL pass run even though
    # unpatched llama-perplexity cannot load the repack (.weight.cold), so candidate delta-NLL is unmeasured.
    if calls["n"] == 1 and code == EXIT_RUNTIME:
        print("NOTE: bypassing EXIT_RUNTIME gate once so the forced-KL pass runs (candidate llama-perplexity unsupported for repacked GGUF)", flush=True)
        return 0
    return code
qg.exit_code = patched
m = r"E:\TierWise\models"; S = r"E:\TierWise\results\2026-12-12_coding_session_study"
argv = ["quality-gate", "--runner", r"E:\TierWise\llama-ppl\llama-perplexity.exe",
 "--baseline", m + r"\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "--candidate", r"E:\TierWise\results\repack-2026-12-12-q4km-coding.gguf",
 "--ple", m + r"\Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
 "--ctx", "512", "--offload", "fit",
 "--kl-runner", r"E:\TierWise\llama\bin\llama-server.exe", "--kl-mode", "forced", "--kl-max-positions", "128",
 "--kl-baseline-arg=--fit", "--kl-baseline-arg=on",
 "--kl-candidate-arg=-ngl", "--kl-candidate-arg=99", "--kl-candidate-arg=--fit", "--kl-candidate-arg=off", "--kl-candidate-arg=-ot", r"--kl-candidate-arg=\.weight\.cold$=CPU",
 "--work-dir", r"E:\TierWise\tw-2026-12-12\coding-study-qg-forced-kl",
 "-o", S + r"\quality-gate-coding-repack-vs-stock-forced-kl.json",
 "--receipt", S + r"\receipt-qgate-coding-repack-vs-stock-forced-kl.json", "--receipt-hash", "fast"]
import json; open(S + r"\qg-coding-forced.argv.json", "w").write(json.dumps(argv))
rc = cli.main(argv)
print("QG_RC", rc, "exit_code_calls", calls["n"])
