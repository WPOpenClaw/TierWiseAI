from tierwiseai.learning import (
    advance_streak,
    disposition,
    ema_update,
    improves,
    ingest_window,
    new_state,
    ready,
)
from tierwiseai.trace import counts_from_trace, read_trace, write_trace


def test_mct1_roundtrip(tmp_path):
    path = tmp_path / "trace.bin"
    groups = [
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
    records = [(0, 2, (0, 1)), (0, 2, (0, 0)), (1, 2, (3, 1))]
    write_trace(path, n_layer=2, n_expert_used=2, groups=groups, records=records)
    trace = read_trace(path)
    assert trace["n_layer"] == 2
    assert trace["groups"][0]["expert_bytes"] == 80
    counts = counts_from_trace(trace)
    assert counts[0] == [3.0, 1.0, 0.0, 0.0]
    assert counts[1] == [0.0, 1.0, 0.0, 1.0]
    assert 2 not in counts


def test_truncated_trace_raises(tmp_path):
    path = tmp_path / "bad.bin"
    path.write_bytes(b"MCT1" + b"\x00\x00")
    try:
        read_trace(path)
    except ValueError as exc:
        assert "MCT1" in str(exc)
    else:
        raise AssertionError("expected TraceError")


def test_ema_half_life_and_hysteresis():
    assert abs(ema_update(0.0, 1.0, tokens=50_000, half_life=50_000) - 0.5) < 1e-12
    assert improves(5.0, 10.0, 0.15)
    assert not improves(9.0, 10.0, 0.15)
    streak = 0
    for _ in range(3):
        streak = advance_streak(streak, True)
    assert ready(streak, 3)
    assert advance_streak(streak, False) == 0
    assert disposition(True, idle=False) == "defer_until_idle"
    assert disposition(True, idle=True) == "restart"
    assert disposition(False, idle=True) == "hold"


def test_ingest_window_proposes_after_three_better_windows():
    state = new_state()
    counts = {0: [10.0, 0.0, 0.0, 0.0]}

    def time_s(layer, device):
        return 10.0 if device == "CPU" else 5.0

    updated = state
    for _ in range(3):
        updated = ingest_window(
            updated,
            counts,
            tokens=1000,
            incumbent={0: "CPU"},
            time_s=time_s,
            devices=["CPU", "CUDA0"],
        )
    assert updated["should_replan"] is True
    assert updated["proposals"][0]["candidate"] == "CUDA0"
    assert updated["streak"]["0"] == 3
