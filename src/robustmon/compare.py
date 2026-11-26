"""Comparison of the three label-free detectors (window, EWMA, CUSUM).

The question I want to answer: for the same level of false alarms, which algorithm notices the
degradation first, and what does it cost?

How I measure it, for each random seed:
  1. false alarms: a long stream of 10 000 clean events. Any DEGRADED alert there is a false
     alarm, reported per 10 000 events.
  2. delays: the usual 1 600-event stream (clean, mild noise, strong noise, clean). Detection
     delay = events between the start of the mild noise and the alert. Recovery delay = events
     between the end of the noise and the RECOVERED alert.
  3. cost: numbers kept in memory between two events, and measured time per event.

The confidences are computed in one vectorised pass (much faster than going through the bus),
with the same noise model and the same calibration as the pipeline. The detectors never see
the noise level or the labels.
"""

import json
import time
from pathlib import Path

import numpy as np

from . import model
from .detectors import Reference, make
from .noise import DEFAULT_SCHEDULE, Phase

SEEDS = range(20)
CLEAN_LONG = (Phase(10_000, 0.0),)

# "Textbook" thresholds: the values you find in control-chart courses (they assume the signal is
# roughly Gaussian). My first run used them and got a lot of false alarms, see the report.
TEXTBOOK = {
    "window": {"window": 50, "k": 3.0, "consecutive": 2},
    "ewma": {"lam": 0.1, "L": 3.0},
    "cusum": {"k_ref": 0.5, "h": 8.0},
}

# Candidate thresholds, from the most sensitive to the most cautious. Calibration keeps the
# first one that gives zero false alarm on the calibration streams.
GRIDS = {
    "window": [{"window": 50, "k": k, "consecutive": 2} for k in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)],
    "ewma": [{"lam": 0.1, "L": L} for L in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0)],
    "cusum": [{"k_ref": 0.5, "h": h} for h in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0)],
}

# streams used only to choose thresholds, never to report results (different seeds)
CALIBRATION_SEEDS = range(2000, 2020)

COLORS = {"window": "#7A1F2E", "ewma": "#2E6F95", "cusum": "#3C7A3B"}
LABELS = {"window": "Fixed windows (50)", "ewma": "EWMA (λ = 0.1)", "cusum": "CUSUM (k = 0.5)"}


def confidence_stream(clf, x_pool, schedule, seed):
    """Confidences of the model on a stream degraded according to `schedule`."""
    rng = np.random.default_rng(seed)
    n = sum(p.events for p in schedule)
    sigmas = np.concatenate([np.full(p.events, p.sigma) for p in schedule])
    x = x_pool[rng.integers(len(x_pool), size=n)]
    noisy = np.clip(x + rng.normal(size=x.shape) * sigmas[:, None], 0.0, 1.0)
    return clf.predict_proba(noisy).max(axis=1)


def run(detector, confidences):
    """Feed a whole stream, return the list of (event_index, alert)."""
    alerts = []
    for i, c in enumerate(confidences):
        alert = detector.update(float(c))
        if alert:
            alerts.append((i, alert))
    return alerts


def schedule_marks(schedule=DEFAULT_SCHEDULE):
    """Index of the first noisy event and of the first clean event after the noise."""
    start, first_noisy, end_noisy = 0, None, None
    for p in schedule:
        if p.sigma > 0 and first_noisy is None:
            first_noisy = start
        start += p.events
        if p.sigma > 0:
            end_noisy = start
    return first_noisy, end_noisy


def measure(name, params, ref, clf, x_pool, seeds=SEEDS):
    first_noisy, end_noisy = schedule_marks()
    false_alarms, delays, recoveries, missed = [], [], [], 0
    for seed in seeds:
        clean = confidence_stream(clf, x_pool, CLEAN_LONG, 1000 + seed)
        false_alarms.append(sum(1 for _, a in run(make(name, ref, **params), clean) if a == "DEGRADED"))

        alerts = run(make(name, ref, **params), confidence_stream(clf, x_pool, DEFAULT_SCHEDULE, seed))
        detect = next((i for i, a in alerts if a == "DEGRADED" and i >= first_noisy), None)
        recover = next((i for i, a in alerts if a == "RECOVERED" and i >= end_noisy), None)
        if detect is None:
            missed += 1
        else:
            delays.append(detect - first_noisy + 1)
        if recover is not None:
            recoveries.append(recover - end_noisy + 1)
    per_10k = 10_000 / CLEAN_LONG[0].events
    return {
        "detector": name,
        "params": params,
        "false_alarms_per_10k": float(np.mean(false_alarms)) * per_10k,
        "runs_with_false_alarm": int(sum(1 for f in false_alarms if f > 0)),
        "detection_delay_median": float(np.median(delays)) if delays else None,
        "detection_delay_mean": float(np.mean(delays)) if delays else None,
        "detection_delay_range": [int(min(delays)), int(max(delays))] if delays else None,
        "missed_detections": missed,
        "recovery_delay_median": float(np.median(recoveries)) if recoveries else None,
    }


def calibrate(name, ref, clf, x_pool):
    """Most sensitive threshold of the grid with no false alarm on the calibration streams.

    I do this on separate clean streams (other seeds) so that the false alarms reported later
    are measured on data the threshold has never seen. Otherwise the result would be too nice.
    """
    streams = [confidence_stream(clf, x_pool, CLEAN_LONG, s) for s in CALIBRATION_SEEDS]
    for params in GRIDS[name]:
        if all(not any(a == "DEGRADED" for _, a in run(make(name, ref, **params), c)) for c in streams):
            return params
    return GRIDS[name][-1]


def time_per_event(name, params, ref, confidences):
    detector = make(name, ref, **params)
    start = time.perf_counter()
    run(detector, confidences)
    return (time.perf_counter() - start) / len(confidences) * 1e6, detector.memory()


def main(out_dir="docs", seed=0):
    clf, (x_test, y_test) = model.train(seed)
    half = len(x_test) // 2
    # same calibration as the pipeline: first half of the clean test split
    calib = clf.predict_proba(x_test[:half]).max(axis=1)
    ref = Reference(float(calib.mean()), float(calib.std()))
    pool = x_test[half:]

    timing_stream = confidence_stream(clf, pool, CLEAN_LONG, 7)

    def row_for(name, params, setting):
        row = measure(name, params, ref, clf, pool)
        row["setting"] = setting
        row["us_per_event"], row["memory_numbers"] = time_per_event(name, params, ref, timing_stream)
        return row

    calibrated = {name: calibrate(name, ref, clf, pool) for name in GRIDS}
    textbook = [row_for(n, p, "textbook") for n, p in TEXTBOOK.items()]
    table = [row_for(n, p, "calibrated") for n, p in calibrated.items()]
    curves = {name: [measure(name, p, ref, clf, pool) for p in grid] for name, grid in GRIDS.items()}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"reference": {"mean": ref.mean, "std": ref.std}, "seeds": len(SEEDS),
               "calibration_seeds": len(CALIBRATION_SEEDS), "textbook": textbook, "table": table, "curves": curves}
    (out / "compare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("textbook thresholds:")
    print_table(textbook)
    print("calibrated thresholds (zero false alarm on separate clean streams):")
    print_table(table)
    plot_timeline(clf, pool, ref, calibrated, out / "compare_timeline.png")
    plot_tradeoff(curves, table, out / "compare_tradeoff.png")
    print(f"written: {out / 'compare_summary.json'}, compare_timeline.png, compare_tradeoff.png")


def print_table(table):
    print(f"{'detector':8} {'FA/10k':>7} {'runs w/ FA':>10} {'delay med':>9} {'range':>11} {'missed':>6} {'recov med':>9} {'µs/evt':>7} {'memory':>6}")
    for r in table:
        rng = f"{r['detection_delay_range'][0]}-{r['detection_delay_range'][1]}" if r["detection_delay_range"] else "-"
        print(f"{r['detector']:8} {r['false_alarms_per_10k']:7.2f} {r['runs_with_false_alarm']:10d} "
              f"{r['detection_delay_median']:9.1f} {rng:>11} {r['missed_detections']:6d} "
              f"{r['recovery_delay_median']:9.1f} {r['us_per_event']:7.2f} {r['memory_numbers']:6d}")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_timeline(clf, pool, ref, settings, path, seed=0):
    """One stream, the three detectors: where does each one raise and clear its alert?"""
    plt = _plt()
    conf = confidence_stream(clf, pool, DEFAULT_SCHEDULE, seed)
    # a light moving average only for the eye, the detectors get the raw values
    # ("valid" mode so the curve does not dive at both ends because of missing neighbours)
    smooth = np.convolve(conf, np.ones(25) / 25, mode="valid")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    top.plot(conf, color="#BBBBBB", linewidth=0.6, label="each prediction")
    top.plot(np.arange(12, 12 + len(smooth)), smooth, color="#222222", linewidth=1.2, label="moving average (25), for the eye")
    top.axhline(ref.mean, color="#222222", linestyle=":", linewidth=1, label="clean mean")
    start = 0
    for p in DEFAULT_SCHEDULE:
        if p.sigma > 0:
            top.axvspan(start, start + p.events, color="#7A1F2E", alpha=0.06 + 0.12 * p.sigma)
            top.text(start + p.events / 2, 0.08, f"noise σ = {p.sigma}", ha="center", fontsize=8)
        start += p.events
    top.set_ylim(0, 1.05)
    top.set_ylabel("confidence")
    top.legend(loc="lower left", fontsize=7, framealpha=0.9)
    top.set_title("The same stream seen by three detectors (no labels used)")

    for row, name in enumerate(settings):
        alerts = run(make(name, ref, **settings[name]), conf)
        degraded_from = None
        for i, a in alerts:
            if a == "DEGRADED":
                degraded_from = i
            elif degraded_from is not None:
                bottom.barh(row, i - degraded_from, left=degraded_from, color=COLORS[name], height=0.55)
                degraded_from = None
        if degraded_from is not None:
            bottom.barh(row, len(conf) - degraded_from, left=degraded_from, color=COLORS[name], height=0.55)
    bottom.set_yticks(range(len(settings)), [LABELS[n] for n in settings], fontsize=8)
    bottom.invert_yaxis()
    bottom.set_xlabel("event number")
    bottom.set_title("Periods flagged DEGRADED", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tradeoff(curves, table, path):
    """The real question: false alarms against detection delay, for each threshold."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, points in curves.items():
        pts = [(p["false_alarms_per_10k"], p["detection_delay_median"]) for p in points if p["detection_delay_median"] is not None]
        xs, ys = zip(*pts)
        # +0.05 so that "0 false alarm" can still be drawn on a log axis
        ax.plot([x + 0.05 for x in xs], ys, marker="o", color=COLORS[name], label=LABELS[name])
    for r in table:
        ax.scatter(r["false_alarms_per_10k"] + 0.05, r["detection_delay_median"], s=140, facecolors="none",
                   edgecolors=COLORS[r["detector"]], linewidths=1.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("false alarms per 10 000 clean events (+0.05, log scale)")
    ax.set_ylabel("median detection delay (events)")
    ax.set_title("Trade-off: reacting fast vs. not crying wolf\n(each point is one threshold, circles = setting used in the table)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
