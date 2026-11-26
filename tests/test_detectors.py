"""Small hand-made streams where I know what each detector should do."""

import pytest

from robustmon.detectors import CUSUMDetector, EWMADetector, Reference, WindowDetector, make

REF = Reference(mean=0.9, std=0.1)


def feed(detector, values):
    return [(i, a) for i, v in enumerate(values) if (a := detector.update(v))]


@pytest.mark.parametrize("name", ["window", "ewma", "cusum"])
def test_quiet_on_a_stream_that_looks_like_the_baseline(name):
    assert feed(make(name, REF), [0.9] * 2000) == []


@pytest.mark.parametrize("name", ["window", "ewma", "cusum"])
def test_detects_a_clear_drop_then_the_recovery(name):
    alerts = feed(make(name, REF), [0.9] * 500 + [0.5] * 500 + [0.9] * 500)
    kinds = [a for _, a in alerts]
    assert kinds == ["DEGRADED", "RECOVERED"]
    degraded_at, recovered_at = alerts[0][0], alerts[1][0]
    assert 500 <= degraded_at < 1000
    assert recovered_at >= 1000


def test_window_detector_only_decides_at_the_end_of_a_block():
    d = WindowDetector(REF, window=10, k=3.0, consecutive=1)
    alerts = feed(d, [0.2] * 10)
    assert alerts == [(9, "DEGRADED")]


def test_window_detector_needs_consecutive_bad_blocks():
    d = WindowDetector(REF, window=10, k=3.0, consecutive=2)
    # one bad block between two good ones: no alert
    assert feed(d, [0.9] * 10 + [0.2] * 10 + [0.9] * 10) == []


def test_cusum_accumulates_a_small_but_persistent_drop():
    # a drop of 1 std per event: k_ref = 0.5 lets 0.5 per event pile up, so h = 8 is crossed
    # after 17 events, while a single very low value is not enough
    d = CUSUMDetector(REF, k_ref=0.5, h=8.0)
    assert feed(d, [0.9] * 10 + [0.1] + [0.9] * 10) == []
    alerts = feed(CUSUMDetector(REF, k_ref=0.5, h=8.0), [0.8] * 40)
    assert alerts[0] == (16, "DEGRADED")


def test_ewma_recovery_line_is_easier_than_the_alarm_line():
    d = EWMADetector(REF, lam=0.1, L=3.0)
    assert d.recovery_line > d.alarm_line
    assert d.alarm_line < REF.mean


def test_memory_is_constant():
    assert [make(n, REF).memory() for n in ("window", "ewma", "cusum")] == [3, 1, 1]
