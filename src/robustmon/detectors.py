"""Three label-free detectors, all fed with the same thing: the confidence of each prediction.

Why this file exists: the first version of the monitor (monitor.py) used one rule, windows of
50 events. It worked, but I could not say if it was a good choice or just the first one I tried.
So here I put it next to two classic sequential detectors and compare them on the same streams:

    WindowDetector   average over fixed blocks of w events (the rule of monitor.py, labels removed)
    EWMADetector     exponentially weighted moving average (smooth, reacts at every event)
    CUSUMDetector    cumulative sum of small deviations (Page, 1954), made to catch small shifts

They all share the same interface, update(confidence) -> "DEGRADED" | "RECOVERED" | None,
so the comparison code does not care which one it is running.

All of them only need the mean and the standard deviation of the confidence on clean data
(the "baseline"). Nothing here ever looks at a true label.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    """What "normal" looks like: confidence statistics measured once on clean data."""
    mean: float
    std: float


class Detector:
    """Common part: the OK / DEGRADED state, so each detector only decides 'bad or not'."""

    name = "detector"

    def __init__(self, ref: Reference) -> None:
        self.ref = ref
        self.state = "OK"
        self.events_seen = 0

    def update(self, confidence: float) -> str | None:
        raise NotImplementedError

    def _switch(self, new_state: str) -> str:
        self.state = new_state
        return "DEGRADED" if new_state == "DEGRADED" else "RECOVERED"

    # rough memory footprint, in numbers kept between two events (used in the comparison table)
    def memory(self) -> int:
        raise NotImplementedError


class WindowDetector(Detector):
    """Mean confidence over non-overlapping blocks of `window` events.

    A block is bad when its mean is below  mean - k * std / sqrt(window). I divide by sqrt(window)
    because the mean of w values fluctuates sqrt(w) times less than a single value.
    `consecutive` bad blocks are needed before alerting, same for recovering.
    """

    name = "window"

    def __init__(self, ref: Reference, window: int = 50, k: float = 3.0, consecutive: int = 2) -> None:
        super().__init__(ref)
        self.window, self.k, self.consecutive = window, k, consecutive
        self.threshold = ref.mean - k * ref.std / math.sqrt(window)
        # I only keep a running sum, not the list of values: same result, constant memory
        self._sum = 0.0
        self._count = 0
        self._streak = 0

    def update(self, confidence: float) -> str | None:
        self.events_seen += 1
        self._sum += confidence
        self._count += 1
        if self._count < self.window:
            return None  # nothing to decide in the middle of a block
        block_mean = self._sum / self._count
        self._sum, self._count = 0.0, 0

        bad = block_mean < self.threshold
        wanted = "DEGRADED" if bad else "OK"
        if wanted == self.state:
            self._streak = 0
            return None
        self._streak += 1
        if self._streak >= self.consecutive:
            self._streak = 0
            return self._switch(wanted)
        return None

    def memory(self) -> int:
        return 3  # running sum, counter, streak


class EWMADetector(Detector):
    """Exponentially weighted moving average of the confidence.

    z <- lam * confidence + (1 - lam) * z, starting at the clean mean.
    With a small lam the average is smooth and slow, with a big lam it is reactive but noisy.
    Alert when z goes below  mean - L * sigma_z, where sigma_z = std * sqrt(lam / (2 - lam)) is
    the standard deviation of z in steady state (classic EWMA control chart).

    To avoid flickering around the line, recovery uses a second, easier line (half way back),
    the same idea as a thermostat.
    """

    name = "ewma"

    def __init__(self, ref: Reference, lam: float = 0.1, L: float = 3.0) -> None:
        super().__init__(ref)
        self.lam, self.L = lam, L
        sigma_z = ref.std * math.sqrt(lam / (2 - lam))
        self.alarm_line = ref.mean - L * sigma_z
        self.recovery_line = ref.mean - 0.5 * L * sigma_z
        self.z = ref.mean

    def update(self, confidence: float) -> str | None:
        self.events_seen += 1
        self.z = self.lam * confidence + (1 - self.lam) * self.z
        if self.state == "OK" and self.z < self.alarm_line:
            return self._switch("DEGRADED")
        if self.state == "DEGRADED" and self.z > self.recovery_line:
            return self._switch("OK")
        return None

    def memory(self) -> int:
        return 1  # only z


class CUSUMDetector(Detector):
    """One-sided CUSUM on the drop of confidence (Page, 1954).

    Each event adds its standardized drop  x = (mean - confidence) / std  minus a small allowance
    k_ref. S <- max(0, S + x - k_ref). On clean data x is around 0, so S keeps falling back to 0.
    When confidence drops even a little but for a long time, the small excesses pile up and S
    crosses h. That is why CUSUM is good at catching small, persistent shifts.

    Recovery: while degraded I cap S at h, then wait for S to drain back to 0. Without the cap,
    a long degraded period would make S huge and the recovery alert would come very late.
    """

    name = "cusum"

    def __init__(self, ref: Reference, k_ref: float = 0.5, h: float = 8.0) -> None:
        super().__init__(ref)
        self.k_ref, self.h = k_ref, h
        self.s = 0.0

    def update(self, confidence: float) -> str | None:
        self.events_seen += 1
        x = (self.ref.mean - confidence) / self.ref.std
        self.s = max(0.0, self.s + x - self.k_ref)
        if self.state == "OK" and self.s > self.h:
            return self._switch("DEGRADED")
        if self.state == "DEGRADED":
            self.s = min(self.s, self.h)
            if self.s == 0.0:
                return self._switch("OK")
        return None

    def memory(self) -> int:
        return 1  # only S


def make(name: str, ref: Reference, **params) -> Detector:
    """Small factory, so the experiments can describe a detector with a name and a dict."""
    return {"window": WindowDetector, "ewma": EWMADetector, "cusum": CUSUMDetector}[name](ref, **params)
