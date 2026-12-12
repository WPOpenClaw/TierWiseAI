"""Float-free tierwise.receipt.v1 documents and runner exit codes."""

import json
from pathlib import Path

import pytest

from tierwiseai import receipt as rc
from tierwiseai.cli import main
from tierwiseai.exit_codes import EXIT_GATE, EXIT_OK, EXIT_RUNTIME, EXIT_USAGE
from tierwiseai.profile import Profile, save_profile
from test_repack import _write_qwen


FORBIDDEN = {
    "prompt",
    "response",
    "message",
    "messages",
    "completion",
    "reasoning",
    "chain_of_thought",
    "llm_output",
    "narrative",
    "assistant",
    "system",
    "user_text",
    "justification_prose",
}
REQUIRED = {
    "schema_version",
    "review_status",
    "stage",
    "run_id",
    "scope",
    "purpose",
    "destination",
    "data_classes",
    "oversight_required",
    "evidence_refs",
    "artifacts",
    "flags",
    "metrics",
}


def _walk(obj):
    assert not isinstance(obj, float)
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in FORBIDDEN
            _walk(value)
    elif isinstance(obj, list):
        for value in obj:
            _walk(value)


def _assert_gate_receipt(doc):
    _walk(doc)
    assert REQUIRED <= set(doc)
    assert doc["schema_version"] == "tierwise.receipt.v1"
    assert doc["review_status"] == "working-draft"
    assert doc["purpose"] == "model_optimisation_verification"
    assert doc["destination"] == "ezai_local_inference"
    assert doc["oversight_required"] is False
    assert doc["scope"] == f"tierwise.{doc['stage']}"
    assert doc["evidence_refs"]
    for digest in doc["evidence_refs"]:
        assert len(digest) == 64 and digest == digest.lower()
        int(digest, 16)
    assert set(doc["evidence_refs"]) == set(doc["artifacts"].values())
    assert isinstance(doc["metrics"]["passed"], bool)
    rc.canonical_bytes(doc)


def test_canonical_bytes_rejects_floats():
    with pytest.raises(ValueError, match="float"):
        rc.canonical_bytes({"kl": 0.1})
    with pytest.raises(ValueError, match="forbidden"):
        rc.validate_receipt({"prompt": "secret", "schema_version": rc.SCHEMA_VERSION})
    nested = {"metrics": {"rows": [{"message": "hello"}]}}
    with pytest.raises(ValueError, match="forbidden"):
        rc._walk(nested, 1, top=True)


def test_fast_fingerprint_is_sha256_of_a_sample_not_the_file(tmp_path):
    blob = tmp_path / "model.gguf"
    blob.write_bytes(b"A" * 50 + b"B" * 50)
    full = rc.sha256_file(blob)
    fast = rc.fingerprint_file(blob, sample=16)
    assert full != fast
    assert len(full) == len(fast) == 64
    again = rc.fingerprint_file(blob, sample=16)
    assert fast == again


def test_fixed_point_helpers_never_return_floats():
    assert rc.e6(0.001234) == 1234
    assert rc.bps(1.0) == 10000
    assert rc.x100(35.53) == 3553
    assert rc.e6(float("inf")) is None
    assert rc.canonical_decimal(0.05) == "0.05"
    assert isinstance(rc.canonical_decimal(0.1), str)


def test_builder_requires_gate_fields_and_depth_limit():
    artifacts = {"corpus_sha256": "ab" * 32}
    flags = {"max_delta_nll": "0.05", "repeats": 2, "require_text_stable": False}
    metrics = {"passed": True, "quality_gate_passed": True, "status": "pass", "kl_div_e6": 12, "top1_bps": 9800}
    doc = rc.build_receipt(
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags=flags,
        metrics=metrics,
        run_id="tw-test",
        created_at="2026-12-12T00:00:00Z",
        hash_methods={"corpus_sha256": rc.CORPUS_FINGERPRINT_METHOD},
    )
    _assert_gate_receipt(doc)
    assert doc["command"] == "quality-gate"
    assert doc["tierwise_version"]
    deep: dict = {"ok": True}
    cursor = deep
    for _ in range(40):
        cursor["child"] = {}
        cursor = cursor["child"]
    with pytest.raises(ValueError, match="nesting"):
        rc._walk(deep, 1, top=True)


def test_write_receipt_refuses_raw_text(tmp_path):
    secret = "ZW_PROMPT_SENTINEL_9f3a"
    artifacts = {"corpus_sha256": "cd" * 32}
    doc = rc.build_receipt(
        stage="spec_ab",
        command="spec-ab",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags={"prompt_file": "p.txt"},
        metrics={"passed": True, "spec_ab_passed": True, "status": "pass", "text_stable": True},
        run_id="tw-test",
        created_at="2026-12-12T00:00:00Z",
    )
    path = tmp_path / "receipt.json"
    rc.write_receipt(path, doc)
    leaked = dict(doc)
    leaked["metrics"] = dict(doc["metrics"])
    leaked["metrics"]["note_body"] = secret
    with pytest.raises(ValueError, match="raw input"):
        rc.write_receipt(path, leaked, sensitive=[secret])


def test_bench_mock_receipt_has_no_floats(tmp_path):
    out = tmp_path / "bench.json"
    receipt = tmp_path / "receipt.json"
    code = main(["bench", "--mock", "-o", str(out), "--receipt", str(receipt)])
    assert code == EXIT_OK
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    _assert_gate_receipt(doc)
    assert doc["stage"] == "bench"
    assert doc["metrics"]["bench_passed"] is True
    assert doc["hash_methods"]["source_model_sha256"] == rc.MOCK_MODEL_METHOD
    row = doc["metrics"]["rows"][0]
    assert isinstance(row["estimated_expert_us_x100"], int)
    assert "not tokens/s" not in receipt.read_text(encoding="utf-8")


def test_profile_task_receipt_omits_prompt_text(tmp_path):
    from tierwiseai.prompt_packs import resolve_prompt_name

    receipt = tmp_path / "receipt.json"
    code = main(["profile", "task", "--prompts", "physics", "--receipt", str(receipt)])
    assert code == EXIT_OK
    text = resolve_prompt_name("physics").read_text(encoding="utf-8")
    body = receipt.read_text(encoding="utf-8")
    assert text.strip() not in body
    assert "damped harmonic oscillator" not in body
    doc = json.loads(body)
    _assert_gate_receipt(doc)
    assert doc["stage"] == "profile"
    assert doc["metrics"]["status"] == "printed_command"
    assert doc["metrics"]["profile_passed"] is True


def test_repack_receipt_hashes_models_and_stays_float_free(tmp_path):
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    _write_qwen(src)
    profile = tmp_path / "profile.json"
    save_profile(profile, Profile(name="t", source="test", layers={0: [1.0, 50.0, 3.0, 2.0]}))
    receipt = tmp_path / "receipt.json"
    code = main([
        "repack",
        "--model",
        str(src),
        "--profile",
        str(profile),
        "-o",
        str(dst),
        "--hot-coverage",
        "0.8",
        "--receipt",
        str(receipt),
        "--receipt-hash",
        "fast",
    ])
    assert code == EXIT_OK
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    _assert_gate_receipt(doc)
    assert doc["stage"] == "repack"
    assert "source_model_fingerprint_sha256" in doc["artifacts"]
    assert "output_model_fingerprint_sha256" in doc["artifacts"]
    assert "profile_sha256" in doc["artifacts"]
    assert doc["hash_methods"]["source_model_fingerprint_sha256"] == rc.FINGERPRINT_METHOD
    assert doc["hash_methods"]["profile_sha256"] == "sha256"
    assert isinstance(doc["metrics"]["hot_coverage_e6"], int)
    assert doc["flags"]["hot_coverage"] == "0.8"
    raw_profile = profile.read_text(encoding="utf-8")
    assert raw_profile not in receipt.read_text(encoding="utf-8")


def test_exit_code_constants_are_distinct():
    assert [EXIT_OK, EXIT_GATE, EXIT_USAGE, EXIT_RUNTIME] == [0, 1, 2, 3]
