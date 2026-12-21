from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import pairwise
from statistics import median_low

from .config import Peak
from .types import EPS


@dataclass(frozen=True)
class PeakResult:
    count: int = 0
    start: float | None = None
    hold: float = 0.0
    snapshot: int | None = None
    warnings: tuple[str, ...] = ()


def find_peak(
    ts: list[float], counts: list[int], start: float, cfg: Peak, end: float | None = None
) -> PeakResult:
    """Snapshot index refers to the combined context and current window."""
    first = bisect_left(ts, start)
    if first == len(ts):
        return PeakResult(warnings=("no_samples",))
    breaks = [0] + [i for i in range(1, len(ts)) if ts[i] - ts[i - 1] > cfg.max_gap_s + EPS] + [len(ts)]
    smooth = []
    half = cfg.median_window_s / 2
    for a, b in pairwise(breaks):
        for t in ts[a:b]:
            left = bisect_left(ts, t - half - EPS, a, b)
            right = bisect_right(ts, t + half + EPS, a, b)
            smooth.append(median_low(counts[left:right]))
    duration = (ts[-1] if end is None else end) - start
    short = duration < cfg.min_hold_s - EPS and ts[-1] - ts[0] < cfg.min_hold_s - EPS
    warnings: tuple[str, ...] = ("window_shorter_than_min_hold",) if short else ()
    skipped = False
    for k in range(max(smooth[first:]), 0, -1):
        candidates = []
        for a, b in pairwise(breaks):
            i = a
            while i < b:
                if smooth[i] < k:
                    i += 1
                    continue
                left = i
                while i < b and smooth[i] >= k:
                    i += 1
                right = i - 1
                if right < first or (not short and ts[right] - ts[left] < cfg.min_hold_s - EPS):
                    continue
                begin = max(ts[left], start)
                eligible = [j for j in range(max(left, first), i) if counts[j] >= k]
                if not eligible:
                    skipped = True
                    continue
                middle = (begin + ts[right]) / 2
                snap = min(eligible, key=lambda j: (counts[j] != k, abs(ts[j] - middle), j))
                candidates.append((round(ts[right] - begin, 8), -begin, snap))
        if candidates:
            hold, neg_begin, snap = max(candidates)
            if skipped or counts[snap] != k:
                warnings += ("snapshot_count_mismatch",)
            return PeakResult(k, -neg_begin, hold, snap, warnings)
    return PeakResult(warnings=warnings + (("snapshot_count_mismatch",) if skipped else ()))


def select_coarse_window(
    samples: list[tuple[float, int]],
    duration_s: float,
    window_s: float = 12.0,
    *,
    prefer_latest: bool = True,
) -> tuple[float, float, float, int]:
    """Select a focused analysis range [start, end] around the strongest stable occupancy peak."""
    duration = max(0.0, float(duration_s))
    span = min(max(1.0, float(window_s)), duration) if duration > 0 else 0.0
    if not samples or duration <= span + EPS:
        peak_t = samples[len(samples) // 2][0] if samples else 0.0
        peak_n = max((c for _, c in samples), default=0)
        return 0.0, duration, peak_t, peak_n

    ts = [t for t, _ in samples]
    counts = [c for _, c in samples]
    n = len(counts)
    smooth = [
        median_low(counts[max(0, i - 1) : min(n, i + 2)])
        for i in range(n)
    ]
    best_count = max(smooth)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if smooth[i] < best_count:
            i += 1
            continue
        left = i
        while i < n and smooth[i] >= best_count:
            i += 1
        runs.append((left, i - 1))

    # Prefer the longest contiguous plateau at peak occupancy; break ties toward
    # the most recent plateau (better for upcoming 30-minute AC control) or earliest.
    def run_key(run: tuple[int, int]) -> tuple[float, float]:
        left, right = run
        hold = ts[right] - ts[left]
        recency = ts[right] if prefer_latest else -ts[left]
        return (round(hold, 6), recency)

    left, right = max(runs, key=run_key)
    peak_t = (ts[left] + ts[right]) / 2.0
    # Bias slightly before peak_t so tracks warm up past min_track_age_s before hitting peak.
    start = peak_t - span * 0.45
    end = start + span
    if start < 0.0:
        start = 0.0
        end = min(duration, span)
    elif end > duration:
        end = duration
        start = max(0.0, duration - span)
    return round(start, 3), round(end, 3), round(peak_t, 3), int(best_count)
