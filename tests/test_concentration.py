import math

from tierwiseai.concentration import (
    classify_layer,
    gini,
    hot_expert_count,
    normalized_entropy,
    top_share,
)
from tierwiseai.gguf_model import is_expert_tensor


def test_gini_and_entropy_extremes():
    assert gini([1, 1, 1, 1]) == 0
    n = 32
    assert gini([1] + [0] * (n - 1)) == 1 - 1 / n
    assert normalized_entropy([1, 1, 1, 1]) == 1
    assert normalized_entropy([1, 0, 0, 0]) == 0


def test_skewed_versus_spread():
    skewed = [1000.0] + [1.0] * 31
    assert classify_layer(skewed) == "skewed"
    assert top_share(skewed, math.ceil(0.2 * 32)) > 0.8
    spread = [1.0] * 32
    assert classify_layer(spread) == "spread"
    assert classify_layer(None) == "unknown"
    assert classify_layer([0, 0, 0, 0]) == "empty"
    assert hot_expert_count(spread, 0.8) == 26
    assert hot_expert_count(skewed, 0.8) == 1


def test_expert_tensor_names_follow_llama_cpp():
    assert is_expert_tensor("blk.3.ffn_gate_exps")
    assert is_expert_tensor("blk.3.ffn_up_exps")
    assert is_expert_tensor("blk.3.ffn_down_exps")
    assert is_expert_tensor("blk.3.ffn_gate_up_exps")
    assert is_expert_tensor("blk.3.ffn_up_chexps")
    assert is_expert_tensor("blk.3.ffn_gate_exps.weight")
    assert not is_expert_tensor("blk.3.ffn_gate_shexp")
    assert not is_expert_tensor("blk.3.ffn_gate_inp")
    assert not is_expert_tensor("blk.3.attn_q")
    assert not is_expert_tensor("blk.3.ffn_gate_exps.counts")
    assert is_expert_tensor("blk.15.ffn_gate_exps")
