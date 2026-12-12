"""KL and top-1 agreement, including b13104 generated-token logprobs."""

import json
import math
import textwrap

import pytest

from tierwiseai import logprobs as lp
from tierwiseai.quality_gate import compare


def _ln(prob: float) -> float:
    return math.log(prob)


def test_full_vocab_kl_matches_the_definition():
    ref = {"A": _ln(0.5), "B": _ln(0.5)}
    cand = {"A": _ln(0.9), "B": _ln(0.1)}
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert lp.kl_full(ref, cand) == pytest.approx(expected)
    scored = lp.score_pair([ref], [cand], ref_support="full", cand_support="full", max_kl=2.0, min_top1=0.5, warn_fraction=0.5)
    assert scored["kl_support"] == lp.SUPPORT_FULL
    assert scored["kl_divergence"] == pytest.approx(expected)
    assert scored["top1_agreement"] == 1.0  # both rank A first
    assert scored["kl_verdict"] == "pass"


def test_topk_that_sums_to_one_is_not_reported_as_full_vocab():
    ref = [{"A": _ln(0.7), "B": _ln(0.2), "C": _ln(0.1)}]
    cand = [{"A": _ln(0.6), "B": _ln(0.3), "C": _ln(0.1)}]
    scored = lp.score_pair(ref, cand, ref_support="topk", cand_support="topk", max_kl=1.0, min_top1=0.5, warn_fraction=0.5)
    assert scored["kl_support"] == lp.SUPPORT_TOPK
    # The intersection is the whole head, so the number matches a renormalized KL, and the label does not say full_vocab.
    assert scored["kl_divergence"] == pytest.approx(lp.kl_intersection(ref[0], cand[0]))
    assert scored["kl_support"] != lp.SUPPORT_FULL


def test_topk_kl_drops_tokens_that_only_one_side_returned():
    ref = {"A": _ln(0.5), "B": _ln(0.4), "C": _ln(0.1)}
    cand = {"A": _ln(0.5), "B": _ln(0.1), "D": _ln(0.4)}
    value = lp.kl_intersection(ref, cand)
    keys = ["A", "B"]
    # Renormalize onto the intersection only. C and D are not given a fabricated mass.
    def renorm(dist):
        raw = [math.exp(dist[key]) for key in keys]
        total = sum(raw)
        return [item / total for item in raw]
    p, q = renorm(ref), renorm(cand)
    expected = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    assert value == pytest.approx(expected)
    assert lp.top1_token(ref) == "A"
    assert lp.top1_token(cand) == "A"
    disagree = lp.score_pair(
        [ref, ref],
        [{"B": -0.1, "A": -2.0, "C": -3.0}, {"B": -0.1, "A": -2.0, "C": -3.0}],
        ref_support="topk",
        cand_support="topk",
        max_kl=0.1,
        min_top1=0.9,
        warn_fraction=0.5,
    )
    assert disagree["top1_agreement"] == 0.0
    assert disagree["kl_verdict"] == "fail"
    assert disagree["kl_divergence_max"] == pytest.approx(disagree["kl_divergence"])


def test_full_vocab_mass_that_is_not_one_downgrades_instead_of_inventing_kl():
    ref = {"A": -0.1, "B": -2.0}
    cand = {"A": -0.2, "B": -1.5}
    assert lp.kl_full(ref, cand) == "downgrade"
    scored = lp.score_pair([ref], [cand], ref_support="full", cand_support="full", max_kl=1.0, min_top1=0.5, warn_fraction=0.5)
    assert scored["kl_support"] == lp.SUPPORT_TOPK
    assert scored["kl_divergence"] == pytest.approx(lp.kl_intersection(ref, cand))


def test_zero_candidate_mass_is_infinite_not_a_stand_in():
    ref = {"A": _ln(1.0)}
    cand = {"B": _ln(1.0)}
    assert lp.kl_full(ref, cand) == math.inf
    scored = lp.score_pair([ref], [cand], ref_support="full", cand_support="full", max_kl=0.1, min_top1=0.5, warn_fraction=0.5)
    assert scored["kl_infinite"] is True
    assert scored["kl_divergence"] is None
    assert scored["kl_verdict"] == "fail"


def test_v1_and_completion_parsers_keep_topk_support():
    v1 = {
        "choices": [
            {
                "logprobs": {
                    "tokens": ["Yes"],
                    "token_logprobs": [-0.2],
                    "top_logprobs": [{"Yes": -0.2, "No": -1.6}],
                }
            }
        ]
    }
    support, positions = lp.parse_logprob_response(v1)
    assert support == "topk"
    assert positions == [{"Yes": pytest.approx(-0.2), "No": pytest.approx(-1.6)}]
    completion = {
        "completion_probabilities": [
            {
                "content": "Yes",
                "probs": [
                    {"tok_str": "Yes", "prob": 0.5, "id": 1},
                    {"tok_str": "No", "prob": 0.25, "id": 2},
                ],
            }
        ]
    }
    support, positions = lp.parse_logprob_response(completion)
    assert support == "topk"
    assert positions[0]["Yes"] == pytest.approx(math.log(0.5))
    assert positions[0]["No"] == pytest.approx(math.log(0.25))
    # A head that sums to 1 is still top-k. The parser does not promote it.
    assert support != "full"


def test_compare_uses_kl_thresholds_without_removing_delta_nll():
    base = {
        "label": "ref",
        "domains": {
            "math": {
                "status": "ok",
                "chunk_nll": [1.0, 1.0, 1.0, 1.0],
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "tokens_scored": 4,
            }
        },
    }
    cand = {
        "label": "cand",
        "domains": {
            "math": {
                "status": "ok",
                "chunk_nll": [1.01, 1.01, 1.01, 1.01],
                "mean_nll": 1.01,
                "ppl": math.exp(1.01),
                "tokens_scored": 4,
            }
        },
    }
    ref = [{"A": -0.1, "B": -2.0}, {"A": -0.1, "B": -2.0}]
    other = [{"B": -0.1, "A": -2.0}, {"B": -0.1, "A": -2.0}]
    cmp = compare(
        base,
        cand,
        max_delta_nll=0.05,
        logprobs={"baseline": {"math": ref}, "candidate": {"math": other}, "ref_support": "topk", "cand_support": "topk"},
        max_kl=0.5,
        min_top1=0.9,
    )
    assert cmp["domains"][0]["delta_nll"] == pytest.approx(0.01)
    assert cmp["domains"][0]["nll_status"] == "pass"
    assert cmp["domains"][0]["top1_agreement"] == 0.0
    assert cmp["domains"][0]["kl_support"] == lp.SUPPORT_TOPK
    assert cmp["verdict"] == "fail"
    text = __import__("tierwiseai.quality_gate", fromlist=["format_comparison"]).format_comparison(cmp)
    assert "KL support: topk_intersection_renormalized" in text
    assert "not the full-vocabulary KL" in text
    absent = compare(base, cand, max_delta_nll=0.05)
    assert absent["verdict"] == "pass"
    assert absent["overall"]["kl_status"] == "not_measured"
    assert absent["overall"]["kl_divergence"] is None


def test_kl_logits_mode_is_an_enum_not_prose(tmp_path):
    path = tmp_path / "kl.json"
    path.write_text(
        json.dumps(
            {
                "schema": "tierwise.kl_logits/1",
                "support": "topk",
                "mode": "greedy-prefix",
                "models": {"ref": {"math": [[{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.0}]]}},
            }
        ),
        encoding="utf-8",
    )
    loaded = lp.load_kl_logits(path)
    assert loaded["ref"]["kl_mode"] == "greedy-prefix"
    path.write_text(
        json.dumps(
            {
                "schema": "tierwise.kl_logits/1",
                "models": {"ref": {"math": [[{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.0}]]}},
            }
        ),
        encoding="utf-8",
    )
    assert lp.load_kl_logits(path)["ref"]["kl_mode"] == lp.KL_MODE_LOGITS


def test_collect_empty_logprobs_stay_unavailable(tmp_path):
    import stat

    script = tmp_path / "llama-server"
    script.write_text(
        "#!" + __import__("sys").executable + "\n"
        + textwrap.dedent(
            """
            import json, sys
            from http.server import BaseHTTPRequestHandler, HTTPServer
            argv = sys.argv[1:]
            port = int(argv[argv.index("--port") + 1])

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass
                def _send(self, doc):
                    body = json.dumps(doc).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def do_GET(self):
                    self._send({"status": "ok"})
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", "0"))
                    self.rfile.read(n)
                    if self.path.split("?", 1)[0].endswith("/tokenize"):
                        self._send({"tokens": [{"id": 1, "piece": "Hello"}, {"id": 2, "piece": " world"}]})
                        return
                    self._send({"completion_probabilities": [], "choices": [{"logprobs": None}]})

            HTTPServer(("127.0.0.1", port), H).serve_forever()
            """
        ),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    collected = lp.collect_from_server(
        str(script),
        "model.gguf",
        [("math", "Hello world")],
        endpoint="completion",
        mode=lp.KL_MODE_FORCED,
        max_positions=2,
        ready_timeout_s=10,
        log_dir=tmp_path / "logs",
        extra=["--fit", "on"],
    )
    assert collected["kl_mode"] == "forced"
    assert collected["status"] == "failed"
    assert "--fit" in collected["argv"] and "on" in collected["argv"]
    row = collected["domains"]["math"]
    assert row["status"] == "unavailable" and row["positions"] == []
    assert "not a KL of 0" in row["error"]
    scored = lp.score_pair([], [], ref_support="topk", cand_support="topk", max_kl=0.1, min_top1=0.9, warn_fraction=0.5)
    assert scored["kl_divergence"] is None and scored["kl_status"] == "unavailable"


def test_request_body_asks_for_one_generated_token_not_echo():
    from tierwiseai.errors import UserFacingError

    path, body = lp.completion_request("forced text", n_predict=1, topk=5, endpoint="v1")
    assert path == "/v1/completions"
    assert body["max_tokens"] == 1 and body["logprobs"] == 5
    assert body["post_sampling_probs"] is False
    assert "echo" not in body
    path, body = lp.request_body("forced text", topk=5, endpoint="completion")
    assert path == "/completion"
    assert body["n_predict"] == 1 and body["n_probs"] == 5
    assert body["post_sampling_probs"] is False
    assert "echo" not in body
    path, body = lp.completion_request("seed", n_predict=4, topk=3, endpoint="completion", greedy=True)
    assert body["n_predict"] == 4 and body["ignore_eos"] is True
    with pytest.raises(UserFacingError, match="n_predict 0"):
        lp.completion_request("seed", n_predict=0, topk=5, endpoint="completion")


def test_b13104_content_and_completion_probabilities_parse_as_topk():
    row = {
        "token": "Yes",
        "logprob": -0.2,
        "top_logprobs": [
            {"token": "Yes", "logprob": -0.2, "id": 1},
            {"token": "No", "logprob": -1.6, "id": 2},
        ],
    }
    support, positions = lp.parse_logprob_response({"completion_probabilities": [row]})
    assert support == "topk"
    assert positions == [{"Yes": pytest.approx(-0.2), "No": pytest.approx(-1.6)}]
    support, positions = lp.parse_logprob_response({"choices": [{"logprobs": {"content": [row, row]}}]})
    assert support == "topk" and len(positions) == 2
    # echo accepted, logprobs left null: no distribution to score.
    support, positions = lp.parse_logprob_response({"choices": [{"text": "The capital", "logprobs": None}]})
    assert positions == [] and support == "topk"
    support, positions = lp.parse_logprob_response({"completion_probabilities": []})
    assert positions == []


def test_tokenize_pieces_and_prefix_caps():
    pieces = lp.parse_tokenize_pieces(
        {"tokens": [{"id": 1, "piece": "The"}, {"id": 2, "piece": [32, 99]}, {"id": 3, "piece": "at"}]}
    )
    assert pieces == ["The", " c", "at"]
    assert lp.parse_tokenize_pieces({"tokens": [1, 2, 3]}) == []
    text_pieces = ["a", "b", "c", "d", "e"]
    assert lp.forced_prefixes(text_pieces, ctx=512, max_positions=2) == ["a", "ab"]
    assert lp.forced_prefixes(text_pieces, ctx=4, max_positions=0) == ["a", "ab"]
    assert lp.forced_prefixes(["only"], ctx=512, max_positions=0) == []
    assert lp.greedy_count(0, 512) == 128
    assert lp.greedy_count(0, 10) == 8
    assert lp.greedy_count(4, 512) == 4
    assert lp.greedy_prompt(text_pieces, "ignored", ctx=8, n_predict=4) == "ab"


def _dist(*pairs: tuple[str, float]) -> dict[str, float]:
    return {token: math.log(prob) for token, prob in pairs}


def _mass(dist: dict[str, float]) -> float:
    return sum(math.exp(value) for value in dist.values())


def _score_kwargs() -> dict:
    return {"ref_support": "topk", "cand_support": "topk", "max_kl": 2.0, "min_top1": 0.5, "warn_fraction": 0.5}


def test_mixed_confident_and_tail_positions_use_leftover_bucket():
    """A confident head must not rescore an unrenormalized run as intersection KL."""
    tail_ref = _dist(("A", 0.50), ("B", 0.40))
    tail_cand = _dist(("A", 0.45), ("B", 0.30))
    tail_ref_b = _dist(("A", 0.40), ("B", 0.20))
    tail_cand_b = _dist(("A", 0.30), ("B", 0.10))
    closed_ref = _dist(("A", 0.90), ("B", 0.095))
    closed_cand = _dist(("A", 0.80), ("B", 0.20))
    closed_ref_b = _dist(("A", 0.70), ("B", 0.30))
    closed_cand_b = _dist(("A", 0.60), ("B", 0.40))
    assert _mass(tail_ref) < 0.95 and _mass(tail_cand) < 0.95
    assert _mass(tail_ref_b) < 0.95 and _mass(tail_cand_b) < 0.95
    assert _mass(closed_ref) >= 0.99 and _mass(closed_cand) >= 0.99
    assert _mass(closed_ref_b) == pytest.approx(1.0) and _mass(closed_cand_b) == pytest.approx(1.0)
    assert lp.kl_leftover_bucket(closed_ref_b, closed_cand_b) is None
    tail_kl = (
        0.50 * math.log(0.50 / 0.45)
        + 0.40 * math.log(0.40 / 0.30)
        + 0.10 * math.log(0.10 / 0.25)
    )
    tail_kl_b = (
        0.40 * math.log(0.40 / 0.30)
        + 0.20 * math.log(0.20 / 0.10)
        + 0.40 * math.log(0.40 / 0.60)
    )
    # Reported probabilities, no leftover bin: both residuals are inside 0.01.
    closed_kl = 0.90 * math.log(0.90 / 0.80) + 0.095 * math.log(0.095 / 0.20)
    closed_kl_b = 0.70 * math.log(0.70 / 0.60) + 0.30 * math.log(0.30 / 0.40)
    assert lp.kl_leftover_bucket(closed_ref, closed_cand, allow_closed=True) == pytest.approx(closed_kl)
    assert not math.isinf(closed_kl)
    refs = [tail_ref, closed_ref, closed_ref_b, tail_ref_b]
    cands = [tail_cand, closed_cand, closed_cand_b, tail_cand_b]
    scored = lp.score_pair(refs, cands, **_score_kwargs())
    assert scored["kl_support"] == lp.SUPPORT_LEFTOVER
    assert scored["kl_infinite"] is False
    assert scored["kl_position_methods"] == [
        lp.POSITION_LEFTOVER,
        lp.POSITION_CLOSED,
        lp.POSITION_CLOSED,
        lp.POSITION_LEFTOVER,
    ]
    assert scored["kl_leftover_positions"] == 2
    assert scored["kl_closed_positions"] == 2
    assert scored["kl_intersection_positions"] == 0
    assert scored["kl_positions"] == 4
    assert scored["kl_divergence"] == pytest.approx((tail_kl + closed_kl + closed_kl_b + tail_kl_b) / 4)
    collapsed = sum(lp.kl_intersection(ref, cand) for ref, cand in zip(refs, cands)) / 4
    assert abs(scored["kl_divergence"] - collapsed) > 1e-4
    # Without another position that has a tail, the same confident heads stay on the intersection.
    alone = lp.score_pair([closed_ref, closed_ref_b], [closed_cand, closed_cand_b], **_score_kwargs())
    assert alone["kl_support"] == lp.SUPPORT_TOPK
    assert alone["kl_position_methods"] == [lp.POSITION_INTERSECTION, lp.POSITION_INTERSECTION]
    kwargs = dict(_score_kwargs(), domain_names=["math", "code"])
    domains = lp.score_domains(
        {"math": [closed_ref, closed_ref_b], "code": [tail_ref, tail_ref_b]},
        {"math": [closed_cand, closed_cand_b], "code": [tail_cand, tail_cand_b]},
        **kwargs,
    )
    assert domains["domains"]["math"]["kl_support"] == lp.SUPPORT_LEFTOVER
    assert domains["domains"]["code"]["kl_support"] == lp.SUPPORT_LEFTOVER
    assert domains["overall"]["kl_support"] == lp.SUPPORT_LEFTOVER
    assert domains["domains"]["math"]["kl_position_methods"] == [lp.POSITION_CLOSED, lp.POSITION_CLOSED]
    assert domains["domains"]["code"]["kl_position_methods"] == [lp.POSITION_LEFTOVER, lp.POSITION_LEFTOVER]
    assert domains["overall"]["kl_divergence"] == pytest.approx((closed_kl + closed_kl_b + tail_kl + tail_kl_b) / 4)
    assert "leftover_closed" in domains["semantics"]
    from tierwiseai.quality_gate import _format_position_support

    line = _format_position_support(domains["overall"])
    assert line == "KL positions: 2 leftover, 2 closed-head residual, 0 intersection"


def test_renormalized_and_invalid_streams_stay_on_intersection():
    renorm_ref = _dist(("A", 0.7), ("B", 0.2), ("C", 0.1))
    renorm_cand = _dist(("A", 0.6), ("B", 0.3), ("C", 0.1))
    assert _mass(renorm_ref) == pytest.approx(1.0) and _mass(renorm_cand) == pytest.approx(1.0)
    scored = lp.score_pair([renorm_ref, renorm_ref], [renorm_cand, renorm_cand], **_score_kwargs())
    assert scored["kl_support"] == lp.SUPPORT_TOPK
    assert scored["kl_position_methods"] == [lp.POSITION_INTERSECTION, lp.POSITION_INTERSECTION]
    assert scored["kl_leftover_positions"] == 0
    assert scored["kl_closed_positions"] == 0
    assert scored["kl_intersection_positions"] == 2
    assert scored["kl_divergence"] == pytest.approx(lp.kl_intersection(renorm_ref, renorm_cand))
    # Every head within 0.01 of 1, none below 0.95: still no observable tail.
    near = _dist(("A", 0.90), ("B", 0.095))
    other = _dist(("A", 0.70), ("B", 0.295))
    assert _mass(near) >= 0.99 and _mass(other) >= 0.99
    near_scored = lp.score_pair([near, near], [other, other], **_score_kwargs())
    assert near_scored["kl_support"] == lp.SUPPORT_TOPK
    over = {"A": _ln(0.9), "B": _ln(0.9)}
    assert _mass(over) > 1.01
    invalid = lp.score_pair([over, over], [over, over], **_score_kwargs())
    assert invalid["kl_support"] == lp.SUPPORT_TOPK
    assert invalid["kl_position_methods"] == [lp.POSITION_INTERSECTION, lp.POSITION_INTERSECTION]
    assert invalid["kl_divergence"] == pytest.approx(0.0)
    missing = lp.score_pair(
        [renorm_ref, {}],
        [renorm_cand, {"A": _ln(0.5)}],
        **_score_kwargs(),
    )
    assert missing["kl_support"] == lp.SUPPORT_TOPK
    assert missing["kl_position_methods"] == [lp.POSITION_INTERSECTION, lp.POSITION_UNSCORED]
    assert missing["kl_divergence"] == pytest.approx(lp.kl_intersection(renorm_ref, renorm_cand))
    # One invalid head does not throw away leftover scores from a position that has a tail.
    tail_ref = _dist(("A", 0.50), ("B", 0.40))
    tail_cand = _dist(("A", 0.45), ("B", 0.30))
    mixed = lp.score_pair([tail_ref, over], [tail_cand, over], **_score_kwargs())
    tail_kl = 0.50 * math.log(0.50 / 0.45) + 0.40 * math.log(0.40 / 0.30) + 0.10 * math.log(0.10 / 0.25)
    assert mixed["kl_support"] == lp.SUPPORT_LEFTOVER
    assert mixed["kl_position_methods"] == [lp.POSITION_LEFTOVER, lp.POSITION_INTERSECTION]
    assert mixed["kl_intersection_positions"] == 1
    assert mixed["kl_positions"] == 1
    assert mixed["kl_divergence"] == pytest.approx(tail_kl)
    from tierwiseai.quality_gate import _format_position_support

    assert _format_position_support(mixed) == (
        "KL positions: 1 leftover, 0 closed-head residual, 1 intersection "
        "(intersection positions are not in the leftover mean)"
    )


def test_mixed_leftover_receipt_is_float_free_and_legacy_receipts_still_validate():
    from tierwiseai import receipt as rc

    tail_ref = _dist(("A", 0.40), ("B", 0.20))
    tail_cand = _dist(("A", 0.30), ("B", 0.10))
    closed_ref = _dist(("A", 0.70), ("B", 0.30))
    closed_cand = _dist(("A", 0.60), ("B", 0.40))
    kwargs = dict(_score_kwargs(), domain_names=["math", "code"])
    scored = lp.score_domains(
        {"math": [closed_ref], "code": [tail_ref]},
        {"math": [closed_cand], "code": [tail_cand]},
        **kwargs,
    )
    assert scored["overall"]["kl_support"] == lp.SUPPORT_LEFTOVER
    assert scored["overall"]["kl_closed_positions"] == 1
    assert scored["overall"]["kl_leftover_positions"] == 1
    overall = dict(scored["overall"])
    overall["error_bars"] = scored["error_bars"]
    overall["kl_mode"] = "forced"

    def _row(name: str) -> dict:
        row = dict(scored["domains"][name])
        row["domain"] = name
        row["status"] = "pass"
        row["delta_nll"] = 0.0
        return row

    result = {
        "models": [],
        "comparisons": [
            {
                "candidate": "repacked",
                "baseline": "stock",
                "verdict": "pass",
                "overall": overall,
                "domains": [_row("math"), _row("code")],
            }
        ],
    }
    metrics = rc.quality_gate_metrics(result)

    def _walk(obj):
        assert not isinstance(obj, float)
        if isinstance(obj, dict):
            for value in obj.values():
                _walk(value)
        elif isinstance(obj, list):
            for value in obj:
                _walk(value)

    _walk(metrics)
    assert metrics["kl_support"] == lp.SUPPORT_LEFTOVER
    assert metrics["kl_leftover_positions"] == 1
    assert metrics["kl_closed_positions"] == 1
    assert metrics["kl_intersection_positions"] == 0
    assert isinstance(metrics["kl_div_e6"], int)
    math_row = metrics["candidates"][0]["domains"][0]
    assert math_row["domain"] == "math"
    assert math_row["kl_closed_positions"] == 1
    assert math_row["kl_leftover_positions"] == 0
    assert "kl_position_methods" not in metrics
    artifacts = {"corpus_sha256": "ab" * 32}
    doc = rc.build_receipt(
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags={"kl_mode": "forced", "max_kl": "0.10"},
        metrics=metrics,
        run_id="tw-mixed-kl",
        created_at="2026-12-12T00:00:00Z",
    )
    rc.validate_receipt(doc)
    rc.canonical_bytes(doc)
    assert doc["schema_version"] == "tierwise.receipt.v1"
    assert "kl_position_methods" not in json.dumps(doc)
    legacy = rc.build_receipt(
        stage="quality_gate",
        command="quality-gate",
        data_classes=["model_weights", "eval_corpus"],
        artifacts=artifacts,
        flags={"max_delta_nll": "0.05"},
        metrics={"passed": True, "quality_gate_passed": True, "status": "pass", "kl_div_e6": 12, "top1_bps": 9800},
        run_id="tw-legacy",
        created_at="2026-12-12T00:00:00Z",
    )
    rc.validate_receipt(legacy)
    rc.canonical_bytes(legacy)
    assert "kl_closed_positions" not in legacy["metrics"]
    poisoned = dict(metrics)
    poisoned["kl_closed_positions"] = 0.5
    with pytest.raises(ValueError, match="float"):
        rc.canonical_bytes(poisoned)
