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
