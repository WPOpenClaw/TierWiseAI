from tierwiseai.bench import scenarios
from tierwiseai.gguf_model import is_lookup_tensor, synthetic_moe
from tierwiseai.planner import build_plan
from tierwiseai.probe import parse_list_devices, probe_mock
from tierwiseai.profile import mock_profile
from sim.hardware import load


def _qwen4():
    return synthetic_moe(
        n_layer=2,
        n_expert=8,
        expert_bytes=32 * 1024 * 1024,
        layer_dense_bytes=0,
        global_dense_bytes=0,
        architecture="qwen4exp",
        lookup_bytes=2_000_000,
        lookup_tensors=["per_layer_token_embd.weight", "blk.0.ple_value.weight"],
    )


def test_lookup_names_are_not_expert_tensors():
    assert is_lookup_tensor("per_layer_token_embd.weight")
    assert is_lookup_tensor("blk.3.ple_key.weight")
    assert is_lookup_tensor("blk.3.engram_kv.weight")
    assert not is_lookup_tensor("blk.3.ffn_gate_exps.weight")


def test_lookup_table_is_pinned_to_cpu_and_cache_uses_the_reported_band():
    plan = build_plan(probe_mock(), _qwen4(), mock_profile(n_expert=8), calibration=None)
    command = plan["command"]
    assert "per_layer_token_embd=CPU" in command
    assert "ple_=CPU" in command
    assert "engram_=CPU" in command
    assert "per_layer_token_embd=CUDA" not in command
    assert "per_layer_token_embd=ROCm" not in command
    assert plan["lookup_tier"] == "cpu"
    assert plan["load_mode"] == "none"
    assert "--load-mode none" in command
    assert plan["cache"]["moe_cache_mib"] == 14 * 1024
    assert plan["cache"]["source"] == "qwen4-owner-report-band"
    assert "unverified" in " ".join(plan["cache"]["notes"]).lower()


def test_explicit_cache_mib_overrides_the_band():
    plan = build_plan(
        probe_mock(), _qwen4(), mock_profile(n_expert=8), calibration=None, cache_mib=512
    )
    assert plan["cache"]["moe_cache_mib"] == 512
    assert plan["cache"]["source"] == "user"


def test_huge_lookup_table_stays_off_gpu_and_uses_lazy_nvme_read():
    model = _qwen4()
    model.lookup_bytes = 200 * 1024**3
    plan = build_plan(probe_mock(), model, mock_profile(n_expert=8), calibration=None)
    assert plan["lookup_tier"] == "nvme"
    assert "per_layer_token_embd=CPU" in plan["command"]
    assert plan["lazy_mode"] == "on"
    assert plan["load_mode"] is None
    assert "--load-mode none" not in plan["command"]


def test_vulkan_command_and_rocm_alternate_are_both_available():
    plan = build_plan(
        probe_mock(),
        synthetic_moe(),
        mock_profile(),
        calibration=None,
        rdna_backend="vulkan",
    )
    assert "Vulkan0" in plan["command"]
    assert "ROCm0" not in plan["command"]
    assert "ROCm0" in plan["rdna_alternate_command"]
    rows = scenarios(probe_mock(), synthetic_moe(), mock_profile())
    names = [row["name"] for row in rows]
    assert "tuned-vulkan" in names


def test_mtp_drafts_are_capped_at_two_with_a_crash_warning():
    base = synthetic_moe(n_layer=1, expert_bytes=1024 * 1024, layer_dense_bytes=0, global_dense_bytes=0)
    high = build_plan(probe_mock(), base, mock_profile(), calibration=None, spec_draft_n_max=5)
    assert high["spec_draft_n_max"] == 2
    assert "--spec-draft-n-max 2" in high["command"]
    assert any("crash" in warning.lower() for warning in high["warnings"])
    one = build_plan(probe_mock(), base, mock_profile(), calibration=None, spec_draft_n_max=1)
    assert one["spec_draft_n_max"] == 1
    assert not any("crash" in warning.lower() for warning in one["warnings"])
    assert "--spec-type draft-mtp" in one["command"]


def test_slot_reserve_reduces_parallel_and_nvidia_defaults_to_f16():
    plan = build_plan(
        probe_mock(),
        synthetic_moe(),
        mock_profile(),
        calibration=None,
        n_parallel=4,
        slot_state_mib=20_000,
    )
    assert plan["parallel"] == 1
    assert "--parallel 1" in plan["command"]
    assert any("Parallel slots reduced" in warning for warning in plan["warnings"])
    fitted = build_plan(probe_mock(), synthetic_moe(), mock_profile(), calibration=None)
    assert fitted["kv_type"] == "f16"
    amd = build_plan(
        load("amd-only-4xr9700"),
        synthetic_moe(n_layer=1, expert_bytes=1024 * 1024, layer_dense_bytes=0, global_dense_bytes=0),
        mock_profile(),
        calibration=None,
    )
    assert amd["kv_type"] == "q8_0"


def test_vulkan_list_devices_pair_when_rocm_is_absent():
    text = "Available devices:\n  Vulkan0: AMD Radeon AI PRO R9700 (32768 MiB, 32768 MiB free) pci=0000:41:00.0\n"
    parsed = parse_list_devices(text)
    assert parsed[0]["name"] == "Vulkan0"
