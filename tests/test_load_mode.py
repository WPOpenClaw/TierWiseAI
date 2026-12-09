"""RAM-gated --load-mode auto, and the lazy-mode exception."""

import copy

import pytest

from tierwiseai.errors import UserFacingError
from tierwiseai.gguf_model import synthetic_moe
from tierwiseai.planner import build_plan, load_none_headroom, resolve_load_mode
from tierwiseai.probe import probe_laptop_3060, probe_mock
from tierwiseai.profile import empty_profile
from tierwiseai.units import GIB


MODEL_BYTES = int(18.6 * GIB)


def _model_18_6():
    return synthetic_moe(
        n_layer=1,
        n_expert=8,
        n_expert_used=2,
        expert_bytes=MODEL_BYTES,
        layer_dense_bytes=0,
        global_dense_bytes=0,
        n_embd=64,
        n_head=4,
        n_head_kv=2,
        head_dim=16,
    )


def _cpu_plan(hardware, **kwargs):
    # policy=cpu keeps expert tensors on the host, which is the case the gate
    # is about. An 18.6 GiB layer can fit on a 32 GiB R9700, so the EPYC fixture
    # would otherwise have no CPU override to gate.
    return build_plan(
        hardware,
        _model_18_6(),
        empty_profile(),
        calibration=None,
        n_ctx=2048,
        n_parallel=1,
        policy="cpu",
        **kwargs,
    )


def _load_value(plan):
    argv = plan["argv"]
    if "--load-mode" not in argv:
        return None
    return argv[argv.index("--load-mode") + 1]


def test_headroom_predicate_matches_the_32gb_and_256gb_examples():
    laptop = probe_laptop_3060()
    epyc = probe_mock()
    assert laptop["ram"]["total_bytes"] == 32 * GIB
    assert epyc["ram"]["total_bytes"] == 256 * GIB
    fits_laptop, _ = load_none_headroom(laptop, MODEL_BYTES)
    fits_epyc, _ = load_none_headroom(epyc, MODEL_BYTES)
    assert fits_laptop is False
    assert fits_epyc is True
    need = max(2 * MODEL_BYTES, MODEL_BYTES + 16 * GIB)
    assert 32 * GIB < need
    assert 256 * GIB >= need


def test_32gb_laptop_with_18_6gb_model_stays_on_mmap():
    plan = _cpu_plan(probe_laptop_3060())
    assert any(layer["device"] == "CPU" for layer in plan["layers"])
    assert plan["load_mode"] is None
    assert _load_value(plan) is None
    assert "--load-mode none" not in plan["command"]
    assert any("headroom is tight" in warning for warning in plan["warnings"])
    spilled = build_plan(
        probe_laptop_3060(),
        _model_18_6(),
        empty_profile(),
        calibration=None,
        n_ctx=2048,
        n_parallel=1,
    )
    assert any(layer["device"] == "CPU" for layer in spilled["layers"])
    assert spilled["load_mode"] is None
    assert "--load-mode none" not in spilled["command"]


def test_256gb_epyc_with_18_6gb_model_emits_load_mode_none():
    plan = _cpu_plan(probe_mock())
    assert plan["load_mode"] == "none"
    assert _load_value(plan) == "none"
    assert plan["load_mode_headroom"] is True
    assert any("Emitted --load-mode none" in warning for warning in plan["warnings"])


def test_explicit_mmap_and_none_override_auto():
    laptop = _cpu_plan(probe_laptop_3060(), load_mode="none")
    assert _load_value(laptop) == "none"
    epyc = _cpu_plan(probe_mock(), load_mode="mmap")
    assert _load_value(epyc) == "mmap"
    assert epyc["load_mode"] == "mmap"
    assert "--load-mode none" not in epyc["command"]
    auto = _cpu_plan(probe_mock(), load_mode="auto")
    assert _load_value(auto) == "none"


def test_reported_free_ram_can_allow_load_none_on_a_32gb_host():
    hardware = probe_laptop_3060()
    hardware["ram"] = dict(hardware["ram"])
    hardware["ram"]["available_bytes"] = MODEL_BYTES + 12 * GIB
    allowed, reason = load_none_headroom(hardware, MODEL_BYTES)
    assert allowed is True
    assert "Available RAM" in reason
    plan = build_plan(
        hardware,
        _model_18_6(),
        empty_profile(),
        calibration=None,
        n_ctx=2048,
        n_parallel=1,
        policy="cpu",
    )
    assert _load_value(plan) == "none"


def test_free_ram_under_model_plus_12gib_does_not_open_the_gate():
    hardware = probe_laptop_3060()
    hardware["ram"] = dict(hardware["ram"])
    hardware["ram"]["available_bytes"] = MODEL_BYTES + 12 * GIB - 1
    allowed, _reason = load_none_headroom(hardware, MODEL_BYTES)
    assert allowed is False


def test_lazy_mode_never_emits_load_mode_none():
    model = _model_18_6()
    model.architecture = "qwen4exp"
    model.lookup_bytes = 200 * GIB
    model.lookup_tensors = ["per_layer_token_embd.weight"]
    plan = build_plan(probe_mock(), model, empty_profile(), calibration=None, policy="cpu")
    assert plan["lazy_mode"] == "on"
    assert plan["load_mode"] is None
    assert "--load-mode none" not in plan["command"]
    assert "--lazy-mode" in plan["argv"]
    assert plan["argv"][plan["argv"].index("--lazy-mode") + 1] == "on"
    explicit_mmap = build_plan(
        probe_mock(),
        model,
        empty_profile(),
        calibration=None,
        policy="cpu",
        load_mode="mmap",
    )
    assert explicit_mmap["lazy_mode"] == "on"
    assert _load_value(explicit_mmap) == "mmap"


def test_explicit_load_none_with_lazy_mode_is_an_error():
    model = _model_18_6()
    model.lookup_bytes = 200 * GIB
    model.lookup_tensors = ["per_layer_token_embd.weight"]
    with pytest.raises(UserFacingError, match="lazy"):
        build_plan(
            probe_mock(),
            model,
            empty_profile(),
            calibration=None,
            load_mode="none",
        )


def test_resolve_load_mode_refuses_the_invalid_pair_and_keeps_mmap_by_default():
    with pytest.raises(UserFacingError, match="mmap"):
        resolve_load_mode("none", cpu_tensors=True, lazy_required=True, headroom=True, headroom_reason="")
    load, lazy, _warnings = resolve_load_mode(
        "auto",
        cpu_tensors=True,
        lazy_required=False,
        headroom=False,
        headroom_reason="tight",
    )
    assert load is None and lazy is None
    forced, forced_lazy, _warnings = resolve_load_mode(
        None,
        cpu_tensors=False,
        lazy_required=False,
        headroom=True,
        headroom_reason="plenty",
    )
    assert forced is None and forced_lazy is None
    # Copy so later edits of the fixture cannot leak into this assertion.
    assert copy.deepcopy(probe_laptop_3060())["ram"]["total_bytes"] == 32 * GIB
