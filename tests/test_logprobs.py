"""Forced-token KL and top-1 agreement, including top-k logprob responses."""

import math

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


def test_request_body_asks_for_echoed_prompt_tokens():
    path, body = lp.request_body("forced text", topk=5, endpoint="v1")
    assert path == "/v1/completions"
    assert body["echo"] is True and body["max_tokens"] == 0 and body["logprobs"] == 5
    path, body = lp.request_body("forced text", topk=5, endpoint="completion")
    assert path == "/completion"
    assert body["echo"] is True and body["n_predict"] == 0 and body["n_probs"] == 5
