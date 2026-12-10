"""Per-domain heatmap capture, merge, and RESULTS reporting.

The Windows CUDA zip ships llama-completion.exe and not llama-imatrix.exe.
Capture plans prefer an imatrix binary when one is on disk and otherwise
set LLAMA_MOE_CACHE_TRACE. Timed bench rows are not part of this pass.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

from tierwiseai.cli import main
from tierwiseai.heatmap import (
    HeatmapError,
    assemble_heatmap_captures,
    heatmap_from_layer_counts,
    import_routing_capture,
    load_heatmap,
    load_routing_capture,
)
from tierwiseai.trace import write_trace
from tierwiseai.windows_bench import (
    HEATMAP_CACHE_MIB,
    HEATMAP_CTX,
    HEATMAP_N_PREDICT,
    HEATMAP_TRACE_ENV,
    HEATMAP_UBATCH,
    build_results,
    heatmap_capture_plan,
    patched_capabilities,
)

HELP = """
usage: llama-completion [options]
--fit
-ot, --override-tensor
--moe-cache-mib N
--ubatch-size N
--no-conversation
--single-turn
--ignore-eos
--moe-cache-seed FILE
"""

IMATRIX_HELP = """
usage: llama-imatrix [options]
-m model
-f file
-o file
--output-format {gguf,dat}
--no-ppl
--chunks N
"""


def _groups():
    return [
        {
            "device": 0,
            "n_expert": 4,
            "layers": [0, 1],
            "split": 1.0,
            "split_sum": 1.0,
            "host_bytes": 100,
            "dev_host_bytes": 80,
            "alignment": 32,
            "nb2": [40, 40],
        }
    ]


def _write_trace(path: Path, records):
    write_trace(path, n_layer=2, n_expert_used=2, groups=_groups(), records=records)


def _write_imatrix(path: Path, counts):
    writer = GGUFWriter(str(path), "qwen3moe")
    writer.add_string("general.type", "imatrix")
    array = np.array(counts, dtype=np.float32)
    writer.add_tensor("blk.3.ffn_gate_exps.counts", array)
    writer.add_tensor("blk.3.ffn_up_exps.counts", array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _rows(fallback=False):
    return [
        {
            "model": "Qwen3-30B-A3B-Q4_K_M.gguf",
            "prompt_name": "physics",
            "mode": "stock",
            "status": "ok",
            "wall_s": 1.0,
            "prompt_tokens_per_second": None,
            "gen_tokens_per_second": None,
            "vram_peak_mib": None,
            "host_fallback_seen": fallback,
            "spill_inferred": False,
            "expert_us_estimate": None,
            "exit_code": 0,
        }
    ]


def test_layer_counts_keep_per_layer_keys_and_zeros():
    built = heatmap_from_layer_counts(
        {0: [3.0, 1.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0, 1.0]},
        "physics",
    )
    physics = built["physics"]
    assert physics["L0.expert_0"] == 50.0
    assert physics["L0.expert_2"] == 0.0
    assert physics["L1.expert_1"] == round(100.0 / 6.0, 4)
    assert "L2.expert_0" not in physics
    assert "expert_0" not in physics
    assert next(iter(physics)) == "L0.expert_0"
    with pytest.raises(HeatmapError, match="no expert activations"):
        heatmap_from_layer_counts({0: [0.0, 0.0]}, "physics")


def test_empty_mct1_is_rejected(tmp_path: Path):
    path = tmp_path / "empty.mct1"
    _write_trace(path, [])
    with pytest.raises(HeatmapError, match="no expert activations"):
        load_routing_capture(path, "physics")


def test_mct1_and_imatrix_import_merge_by_model_size(tmp_path: Path):
    trace = tmp_path / "physics.mct1"
    _write_trace(
        trace,
        [(0, 2, (0, 1)), (0, 2, (0, 0)), (1, 2, (3, 1))],
    )
    imatrix = tmp_path / "sysadmin.gguf"
    _write_imatrix(imatrix, [0, 0, 9, 1])
    root = tmp_path / "heatmap-capture"
    dest = tmp_path / "heatmap.json"
    qwen = "Qwen3-30B-A3B-Q4_K_M.gguf"
    olmoe = "olmoe-1b-7b-0924-q4_k_m.gguf"
    import_routing_capture(
        trace, "physics", model=qwen, capture_root=root, into=dest, nbytes=18_000
    )
    import_routing_capture(
        trace, "agentic_tools", model=qwen, capture_root=root, into=dest, nbytes=18_000
    )
    import_routing_capture(
        imatrix, "sysadmin_devops", model=qwen, capture_root=root, into=dest, nbytes=18_000
    )
    # Smaller model, same physics domain. Bare name stays with the larger file.
    small_trace = tmp_path / "physics-small.mct1"
    _write_trace(small_trace, [(0, 2, (3, 3)), (1, 2, (3, 3))])
    heatmap = import_routing_capture(
        small_trace, "physics", model=olmoe, capture_root=root, into=dest, nbytes=4_000
    )
    assert heatmap["physics"]["L0.expert_0"] == 50.0
    assert heatmap["olmoe-1b-7b-0924-q4_k_m__physics"]["L0.expert_3"] == 50.0
    assert "Qwen3-30B-A3B-Q4_K_M__physics" not in heatmap
    sysadmin = heatmap["sysadmin_devops"]
    assert sysadmin["L3.expert_2"] == 90.0
    assert sysadmin["L3.expert_0"] == 0.0
    assert set(heatmap) >= {"physics", "agentic_tools", "sysadmin_devops"}
    loaded, kind = load_routing_capture(trace, "physics")
    assert kind == "mct1"
    assert "L1.expert_3" in loaded["physics"]
    _loaded_i, kind_i = load_routing_capture(imatrix, "sysadmin_devops")
    assert kind_i == "imatrix"
    fragment = root / "Qwen3-30B-A3B-Q4_K_M" / "physics.json"
    assert load_heatmap(fragment)["physics"]["L0.expert_0"] == 50.0
    meta = json.loads((root / "Qwen3-30B-A3B-Q4_K_M" / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"]["physics"] == "mct1"
    assert meta["source"]["sysadmin_devops"] == "imatrix"
    assert meta["bytes"] == 18_000


def test_assemble_is_empty_without_fragments_and_cli_roundtrip(tmp_path: Path):
    dest = tmp_path / "heatmap.json"
    assert assemble_heatmap_captures(tmp_path / "missing", into=dest) == {}
    assert not dest.exists()
    trace = tmp_path / "code.mct1"
    _write_trace(trace, [(0, 2, (1, 1))])
    root = tmp_path / "caps"
    assert (
        main(
            [
                "heatmap",
                "import",
                "--domain",
                "code",
                "--input",
                str(trace),
                "--model",
                r"E:\TierWise\models\Qwen3-30B-A3B-Q4_K_M.gguf",
                "--bytes",
                "100",
                "--capture-root",
                str(root),
                "--into",
                str(dest),
            ]
        )
        == 0
    )
    assert load_heatmap(dest)["code"]["L0.expert_1"] == 100.0
    assert (root / "Qwen3-30B-A3B-Q4_K_M" / "code.json").is_file()
    assert main(["heatmap", "assemble", "--capture-root", str(root), "--into", str(dest)]) == 0
    junk = tmp_path / "notes.txt"
    junk.write_text("not a capture\n", encoding="ascii")
    assert main(["heatmap", "import", "--domain", "code", "--input", str(junk), "--model", "m.gguf", "--capture-root", str(root), "--into", str(dest)]) == 2


def test_capture_plan_uses_mct1_on_the_shipped_zip_and_imatrix_when_present(tmp_path: Path):
    help_path = tmp_path / "help.txt"
    help_path.write_text(HELP, encoding="ascii")
    root = tmp_path / "heatmap-capture"
    runner = r"E:\TierWise\llama\bin\llama-completion.exe"
    model = r"E:\TierWise\models\Qwen3-30B-A3B-Q4_K_M.gguf"
    prompt = str(tmp_path / "physics.txt")
    plan = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="physics",
        help_text=HELP,
        capture_root=root,
    )
    assert plan["skip"] is False
    assert [item["method"] for item in plan["attempts"]] == ["mct1"]
    attempt = plan["attempts"][0]
    argv = attempt["argv"]
    assert argv[0] == runner
    assert argv[argv.index("-n") + 1] == str(HEATMAP_N_PREDICT)
    assert argv[argv.index("-c") + 1] == str(HEATMAP_CTX)
    assert argv[argv.index("--moe-cache-mib") + 1] == str(HEATMAP_CACHE_MIB)
    assert argv[argv.index("--ubatch-size") + 1] == str(HEATMAP_UBATCH)
    assert argv[argv.index("--fit") + 1] == "off"
    assert argv[argv.index("-ot") + 1] == r"\.ffn_.*_exps\.=CPU"
    assert argv[argv.index("-f") + 1] == prompt
    assert "--ignore-eos" in argv
    assert argv[argv.index("-n") + 1] != "512"
    assert attempt["env"][HEATMAP_TRACE_ENV].endswith("physics.mct1")
    assert "llama-imatrix.exe" in attempt["note"]
    assert "LLAMA_MOE_CACHE_TRACE" in attempt["note"]
    assert "not a timed benchmark" in attempt["note"]

    imatrix = tmp_path / "llama-imatrix.exe"
    imatrix.write_bytes(b"")
    both = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="sysadmin_devops",
        help_text=HELP,
        capture_root=root,
        imatrix_exe=str(imatrix),
        imatrix_help=IMATRIX_HELP,
    )
    assert [item["method"] for item in both["attempts"]] == ["imatrix", "mct1"]
    imatrix_argv = both["attempts"][0]["argv"]
    assert imatrix_argv[0] == str(imatrix)
    assert "--output-format" in imatrix_argv
    assert imatrix_argv[imatrix_argv.index("--output-format") + 1] == "gguf"
    assert "--no-ppl" in imatrix_argv
    assert imatrix_argv[imatrix_argv.index("--chunks") + 1] == "4"
    assert imatrix_argv[imatrix_argv.index("-o") + 1].endswith("sysadmin_devops.imatrix.gguf")

    unavailable = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="code",
        help_text="usage --fit -ot\n",
        capture_root=root,
    )
    assert unavailable["attempts"] == []
    assert "moe-cache-mib" in unavailable["reason"]

    # A fragment skips the binary until -Force.
    fragment = Path(plan["fragment"])
    fragment.parent.mkdir(parents=True, exist_ok=True)
    fragment.write_text(json.dumps({"physics": {"L0.expert_1": 100.0}}), encoding="utf-8")
    skipped = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="physics",
        help_text=HELP,
        capture_root=root,
    )
    assert skipped["skip"] is True
    assert skipped["attempts"] == []
    forced = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="physics",
        help_text=HELP,
        capture_root=root,
        force=True,
    )
    assert forced["skip"] is False
    assert forced["attempts"][0]["method"] == "mct1"

    out = tmp_path / "plan.json"
    assert (
        main(
            [
                "heatmap",
                "capture-plan",
                "--runner",
                runner,
                "--model",
                model,
                "--prompt-file",
                prompt,
                "--domain",
                "writing_general",
                "--help-file",
                str(help_path),
                "--capture-root",
                str(root),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["attempts"][0]["env"][HEATMAP_TRACE_ENV].endswith("writing_general.mct1")
    narrow = HELP.replace("--ubatch-size N\n", "")
    no_ubatch = heatmap_capture_plan(
        runner=runner,
        model=model,
        prompt_file=prompt,
        domain="code",
        help_text=narrow,
        capture_root=root,
        force=True,
    )
    assert "--ubatch-size" not in no_ubatch["attempts"][0]["argv"]
    assert "-ub" not in no_ubatch["attempts"][0]["argv"]


def test_results_status_and_capabilities_follow_the_patched_binary(tmp_path: Path):
    stock = patched_capabilities("usage --fit -ot\n", "CUDA0: NVIDIA\n")
    assert stock["host_fallback"] is False
    assert stock["hot_cold_tensors"] is False
    observed = patched_capabilities(
        "usage --fit -ot\n",
        "CUDA0: NVIDIA\n",
        rows=[{"host_fallback_seen": True}],
    )
    assert observed["host_fallback"] is True
    assert observed["hot_cold_tensors"] is False
    windows = patched_capabilities(
        "--moe-cache-seed FILE\n--moe-cache-mib N\n",
        "CUDA0: NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB) pci=0000:01:00.0\n",
    )
    assert windows == {
        "pci_listing": True,
        "moe_cache_seed": True,
        "host_fallback": True,
        "hot_cold_tensors": True,
    }
    cpu = patched_capabilities("--moe-cache-seed FILE\n", "CPU\n")
    assert cpu["hot_cold_tensors"] is True
    assert cpu["host_fallback"] is False
    assert cpu["pci_listing"] is False

    text, payload = build_results(
        _rows(fallback=True),
        patches={"note": "patched cuda"},
        help_text="--moe-cache-seed FILE\n",
        list_devices="CUDA0: NVIDIA pci=0000:01:00.0\n",
        domains="physics,code",
        generated_at="2026-12-10T00:00:00Z",
    )
    assert payload["meta"]["heatmap"] == {"status": "not_captured", "domains": ["physics", "code"]}
    assert payload["meta"]["patched_capabilities"]["host_fallback"] is True
    assert payload["meta"]["patched_capabilities"]["hot_cold_tensors"] is True
    assert "not captured on this binary" not in text
    assert "Heatmap: not captured." in text

    unpatched, unpatched_payload = build_results(
        _rows(fallback=False),
        patches={"note": "stock"},
        help_text="usage --fit\n",
        list_devices="CUDA0: NVIDIA\n",
        domains="physics",
        generated_at="2026-12-10T00:00:00Z",
    )
    assert unpatched_payload["meta"]["heatmap"]["status"] == "not_captured_on_unpatched_binary"
    assert unpatched_payload["meta"]["patched_capabilities"]["host_fallback"] is False
    assert "Heatmap: not captured on this binary." in unpatched


def test_results_markdown_compares_layers_across_domains(tmp_path: Path):
    root = tmp_path / "heatmap-capture"
    dest = tmp_path / "heatmap.json"
    qwen = "Qwen3-30B-A3B-Q4_K_M.gguf"
    sysadmin = tmp_path / "sys.mct1"
    agentic = tmp_path / "agent.mct1"
    # Layer 11 is hot for sysadmin. Layer 2 is hot for agentic tools.
    write_trace(
        sysadmin,
        n_layer=12,
        n_expert_used=2,
        groups=[
            {
                "device": 0,
                "n_expert": 4,
                "layers": [11],
                "split": 1.0,
                "split_sum": 1.0,
                "host_bytes": 10,
                "dev_host_bytes": 8,
                "alignment": 32,
                "nb2": [4],
            }
        ],
        records=[(11, 2, (1, 1)), (11, 2, (1, 0))],
    )
    write_trace(
        agentic,
        n_layer=12,
        n_expert_used=2,
        groups=[
            {
                "device": 0,
                "n_expert": 4,
                "layers": [2],
                "split": 1.0,
                "split_sum": 1.0,
                "host_bytes": 10,
                "dev_host_bytes": 8,
                "alignment": 32,
                "nb2": [4],
            }
        ],
        records=[(2, 2, (3, 3))],
    )
    import_routing_capture(sysadmin, "sysadmin_devops", model=qwen, capture_root=root, into=dest, nbytes=10)
    import_routing_capture(agentic, "agentic_tools", model=qwen, capture_root=root, into=dest, nbytes=10)
    loaded = load_heatmap(dest)
    assert loaded["sysadmin_devops"]["L11.expert_1"] == 75.0
    assert loaded["agentic_tools"]["L2.expert_3"] == 100.0
    text, payload = build_results(
        [],
        patches={"note": "patched"},
        help_text=HELP,
        list_devices="CUDA0 pci=0000:01:00.0\n",
        domains="sysadmin_devops,agentic_tools,physics",
        heatmap_path=str(dest),
        generated_at="2026-12-10T00:00:00Z",
    )
    heat = payload["meta"]["heatmap"]
    assert heat["status"] == "captured"
    assert heat["domains"]["sysadmin_devops"]["top_layers"][0] == {"layer": 11, "score": 100.0}
    assert heat["domains"]["agentic_tools"]["top_layers"][0]["layer"] == 2
    assert heat["domains"]["sysadmin_devops"]["hottest"]["id"] == "L11.expert_1"
    assert heat["domains"]["agentic_tools"]["concentration"]["layers_observed"] == 1
    assert heat["missing_domains"] == ["physics"]
    assert "L11 100.00%" in text
    assert "L2 100.00%" in text
    sys_row = next(line for line in text.splitlines() if line.startswith("| sysadmin_devops |"))
    agent_row = next(line for line in text.splitlines() if line.startswith("| agentic_tools |"))
    assert "L11.expert_1" in sys_row
    assert "L2.expert_3" in agent_row
    assert "Missing domains: physics." in text
    assert "not tokens/s" in text
