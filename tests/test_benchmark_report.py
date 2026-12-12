"""The offline report repeats the 2026-12-10 bench. It does not invent a figure."""

import json
import re
from pathlib import Path
from statistics import mean

from tierwiseai.concentration import gini, top_share
from tierwiseai.telemetry import parse_telemetry
from tierwiseai.textio import read_text

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "benchmarks/runs/2026-12-10_1604_rtx3060-laptop-6gb"
HTML = ROOT / "docs/benchmark-report.html"
QWEN = "Qwen3-30B-A3B-Q4_K_M.gguf"
SUITE = (
    "coding",
    "math",
    "science",
    "agentic",
    "reasoning",
    "terminal_sysadmin",
    "writing",
)


def _html() -> str:
    return HTML.read_text(encoding="utf-8")


def _payload() -> dict:
    html = _html()
    match = re.search(
        r'<script type="application/json" id="benchmark-data">(.*?)</script>',
        html,
    )
    assert match, "benchmark-data JSON missing"
    return json.loads(match.group(1))


def _results() -> dict:
    return json.loads((RUN / "RESULTS.json").read_text(encoding="utf-8"))


def test_report_is_standalone():
    html = _html()
    assert "<script src" not in html
    assert "<link " not in html
    assert "<img " not in html
    # Plain <a href> links (and their link text) load nothing; only URLs the page
    # fetches would break offline use.
    html_without_links = re.sub(r"<a\s[^>]*>.*?</a>", "", html, flags=re.S)
    urls = re.findall(r"https?://[^\"'\s)]+", html_without_links)
    assert urls == ["http://www.w3.org/2000/svg"]


def test_rows_are_the_results_medians():
    payload = _payload()
    results = _results()
    assert [row["key"] for row in payload["domains"]] == list(SUITE)
    writing = payload["domains"][-1]
    assert writing["key"] == "writing"
    assert writing["aaReference"] is False
    assert writing["aaFamily"] == ""
    assert "Not an Artificial Analysis benchmark family" in writing["description"]
    assert "upstream taxonomy reference only" in _html()
    assert "not an AA benchmark family" in _html()

    by_key = {
        (row["model"], row["prompt_name"], row["mode"]): row for row in results["rows"]
    }
    assert len(payload["runs"]) == len(results["rows"]) == 56
    for run in payload["runs"]:
        source = by_key[(run["model"], run["domain"], run["mode"])]
        assert run["status"] == source["status"]
        assert run["hostFallback"] is bool(source["host_fallback_seen"])
        if source["status"] != "ok":
            assert run["ok"] is False
            assert run["gen"] is None
            continue
        assert run["ok"] is True
        assert run["wall"] == source["wall_s"]
        assert run["load"] == source["load_s"]
        assert run["compute"] == source["compute_s"]
        assert run["prompt"] == source["prompt_tokens_per_second"]
        assert run["gen"] == source["gen_tokens_per_second"]
        assert run["vram"] == source["vram_peak_mib"]
        assert run["coverage"] == source["hot_coverage"]
        assert run["nHot"] == source["n_hot_total"]
        assert run["nExperts"] == source["n_experts_total"]


def test_heatmap_matches_json_and_results():
    payload = _payload()
    results = _results()
    heatmap = json.loads((RUN / "heatmap.json").read_text(encoding="utf-8"))
    stored = results["meta"]["heatmap"]["domains"]
    assert {row["group"] for row in payload["heatmap"]} == {"suite", "legacy", "olmoe"}
    suite = [row for row in payload["heatmap"] if row["group"] == "suite"]
    assert [row["domain"] for row in suite] == list(SUITE)
    for row in payload["heatmap"]:
        key = row["domain"] if row["group"] != "olmoe" else f"olmoe-1b-7b-0924-q4_k_m__{row['domain']}"
        scores = list(heatmap[key].values())
        k = max(1, round(0.2 * len(scores)))
        assert row["experts"] == len(scores) == stored[key]["expert_count"]
        assert row["gini"] == stored[key]["concentration"]["gini"]
        assert row["topShare"] == stored[key]["concentration"]["top_share"]
        assert round(gini(scores), 4) == row["gini"]
        assert round(top_share(scores, k), 4) == row["topShare"]
        assert row["hottest"] == stored[key]["hottest"]["id"]
    science = next(row for row in suite if row["domain"] == "science")
    writing = next(row for row in suite if row["domain"] == "writing")
    reasoning = next(row for row in suite if row["domain"] == "reasoning")
    assert science["gini"] == 0.8206
    assert science["topShare"] == 0.8759
    assert writing["gini"] == 0.7282
    assert reasoning["gini"] == 0.7323
    repacked = {
        run["domain"]: run
        for run in payload["runs"]
        if run["model"] == QWEN and run["mode"] == "repacked"
    }
    assert repacked["science"]["nHot"] == 989
    assert repacked["science"]["vram"] == 4161
    assert repacked["science"]["coverage"] == 0.8
    assert repacked["writing"]["coverage"] == 0.75
    assert repacked["reasoning"]["coverage"] == 0.75
    assert "0.8206" in payload["concentrationLead"]
    assert "989" in payload["concentrationLead"]
    assert "4,161" in payload["concentrationLead"]
    assert "0.7282" in payload["concentrationStep"]
    assert "0.7323" in payload["concentrationStep"]


def test_power_panel_is_the_telemetry_log():
    payload = _payload()
    results = _results()
    samples = parse_telemetry(read_text(RUN / "gpu-telemetry.csv"))
    qwen = [
        row
        for row in results["rows"]
        if row["model"] == QWEN and row["status"] == "ok"
    ]
    stock_peak = {row["vram_peak_mib"] for row in qwen if row["mode"] == "stock"}
    assert stock_peak == {5957}
    other_peaks = {
        row["vram_peak_mib"]
        for row in qwen
        if row["mode"] != "stock"
    }
    assert max(other_peaks) < 5900
    stock_samples = [sample for sample in samples if (sample["memory_used_mib"] or 0) >= 5900]
    r80_peaks = {
        float(row["vram_peak_mib"])
        for row in qwen
        if row["mode"] == "repacked" and row["hot_coverage"] == 0.8
    }
    r80_samples = [sample for sample in samples if sample["memory_used_mib"] in r80_peaks]
    stock_power = mean(sample["power_w"] for sample in stock_samples)
    stock_temp = mean(sample["temp_c"] for sample in stock_samples)
    r80_power = mean(sample["power_w"] for sample in r80_samples)
    r80_temp = mean(sample["temp_c"] for sample in r80_samples)
    stock_gen = mean(row["gen_tokens_per_second"] for row in qwen if row["mode"] == "stock")
    r80_gen = mean(
        row["gen_tokens_per_second"]
        for row in qwen
        if row["mode"] == "repacked" and row["hot_coverage"] == 0.8
    )
    stock_tpw = stock_gen / stock_power
    r80_tpw = r80_gen / r80_power
    recorded = payload["efficiency"]
    assert recorded["stock"]["samples"] == len(stock_samples) == 293
    assert recorded["stock"]["avgPowerW"] == stock_power
    assert recorded["stock"]["avgTempC"] == stock_temp
    assert recorded["repacked80"]["samples"] == len(r80_samples) == 205
    assert recorded["repacked80"]["avgPowerW"] == r80_power
    assert recorded["repacked80"]["avgTempC"] == r80_temp
    assert recorded["ratio"] == r80_tpw / stock_tpw
    assert recorded["tempDeltaC"] == r80_temp - stock_temp
    assert round(stock_power, 1) == 45.5
    assert round(stock_temp, 1) == 64.9
    assert round(r80_power, 1) == 38.4
    assert round(r80_temp, 1) == 57.3
    assert round(stock_tpw, 2) == 0.10
    assert round(r80_tpw, 2) == 0.65
    assert round(r80_tpw / stock_tpw, 1) == 6.4
    assert round(r80_temp - stock_temp, 1) == -7.6
    joined = " ".join(card["value"] for card in payload["cards"] + recorded["cards"])
    assert "6.4×" in joined
    assert "-7.6 °C" in joined
    assert "45.5 W" in joined
    assert "38.4 W" in joined
    assert "0.10" in joined
    assert "0.65" in joined
    # 0.6549 rounds to 0.65. Do not present it as 0.66.
    assert "0.66" not in joined
    per_domain = {row["domain"]: row for row in recorded["perDomain"]}
    assert list(per_domain) == list(SUITE)
    for domain, row in per_domain.items():
        source = next(
            item
            for item in qwen
            if item["prompt_name"] == domain and item["mode"] == "repacked"
        )
        window = [sample for sample in samples if sample["memory_used_mib"] == float(source["vram_peak_mib"])]
        assert row["samples"] == len(window)
        assert row["avgPowerW"] == mean(sample["power_w"] for sample in window)
        assert row["nHot"] == source["n_hot_total"]
        assert row["vram"] == source["vram_peak_mib"]
        assert row["coverage"] == source["hot_coverage"]
        assert row["gen"] == source["gen_tokens_per_second"]
        assert row["tokPerWatt"] == source["gen_tokens_per_second"] / row["avgPowerW"]
    assert len(payload["telemetry"]["samples"]) == len(samples)


RUN_1212 = ROOT / "benchmarks/runs/2026-12-12_rtx3060_head2head_strata"


def _section_1212() -> str:
    html = _html()
    start = html.index('id="h2h-2026-12-12"')
    end = html.index('id="qwen4-0042"')
    return html[start:end]


def test_2026_12_12_section_matches_committed_run_files():
    section = _section_1212()
    head = json.loads((RUN_1212 / "head2head-2026-12-12-q4km.json").read_text(encoding="utf-8"))
    assert len(head["rows"]) == 5
    for row in head["rows"]:
        assert f"{row['gen_tok_s_mean']:.2f}" in section
        assert f"{row['prompt_tok_s_mean']:.1f}" in section
        assert f"{row['vram_used_mib_after_warmup']:,}" in section
        assert f"{row['ready_s']:.1f}" in section
    strata = json.loads((RUN_1212 / "strata-2026-12-12-qwen4.json").read_text(encoding="utf-8"))
    for row in strata["rows"]:
        assert f"{row['gen_tok_s_mean']:.2f}" in section
        assert f"{row['prompt_tok_s_mean']:.1f}" in section
        assert f"{row['ready_s']:.1f}" in section
    tierwise = head["rows"][0]
    assert tierwise["config"] == "tierwise-repack-b13104patched"
    gain = tierwise["gen_tok_s_mean"] / strata["rows"][0]["gen_tok_s_mean"] - 1
    assert f"+{gain * 100:.1f}%" in section
    assert f"{strata['rows'][0]['ready_s'] / tierwise['ready_s']:.1f}x sooner" in _html()


def test_2026_12_12_forced_kl_numbers_match_run_files():
    section = _section_1212()
    gate = json.loads(
        (RUN_1212 / "quality-gate-2026-12-12-q2kxl-forced-kl.json").read_text(encoding="utf-8")
    )
    overall = gate["comparisons"][0]["overall"]
    assert overall["kl_mode"] == "forced"
    assert f"{overall['kl_divergence']:.4f}" in section
    assert f"{overall['top1_agreement'] * 100:.1f}%" in section
    assert f"{overall['delta_nll']:.4f}" in section
    for domain in gate["comparisons"][0]["domains"]:
        assert f"{domain['kl_divergence']:.4f}" in section
        assert f"{domain['kl_divergence_max']:.4f}" in section
    forced = json.loads(
        (RUN_1212 / "forced-kl-2026-12-12-q4km-repack-vs-stock.json").read_text(encoding="utf-8")
    )["result"]
    assert f"{forced['overall']['kl_divergence']:.4f}" in section
    assert f"{forced['overall']['top1_agreement'] * 100:.1f}%" in section
    for domain in forced["domains"].values():
        assert f"{domain['kl_divergence']:.4f}" in section
    floor = json.loads(
        (RUN_1212 / "greedy-logit-check-2026-12-12-q4km-stock-cmoe-repeat-floor.json").read_text(
            encoding="utf-8"
        )
    )["overall"]
    assert floor["kl_divergence"] == 0 and floor["top1_agreement"] == 1


def test_2026_12_12_section_does_not_claim_bit_exact_outputs():
    section = _section_1212()
    assert "not claimed to be bit-exact" in section
    assert "numerically equivalent" in section
    assert "lossless on weights" in section
