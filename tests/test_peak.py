import random
from statistics import median_low

import pytest

from roomsense.config import load_config
from roomsense.peak import find_peak

CFG = load_config().peak


def run(pairs, context=0, cfg=CFG):
    counts = [c for c, n in pairs for _ in range(n)]
    return find_peak([(i - context) / 5 for i in range(len(counts))], counts, 0, cfg)


@pytest.mark.parametrize(
    "pairs,context,expected",
    [
        ([(3, 300)], 0, (3, 0, 59.8)),
        ([(0, 300)], 0, (0, None, 0)),
        ([(2, 100), (5, 1), (2, 100)], 0, (2, 0, 40)),
        ([(3, 100), (4, 8), (3, 100)], 0, (3, 0, 41.4)),
        ([(3, 100), (4, 11), (3, 100)], 0, (4, 20, 2)),
        ([(3, 100), (4, 10), (3, 100)], 0, (3, 0, 41.8)),
        ([(3, 50), (2, 1), (3, 50)], 0, (3, 0, 20)),
        ([(3, 50), (2, 2), (3, 50)], 0, (3, 0, 20.2)),
        ([(2, 50), (4, 20), (2, 50), (4, 40), (2, 50)], 0, (4, 24, 7.8)),
        ([(1, 50), (2, 50), (3, 50), (2, 50)], 0, (3, 20, 9.8)),
        ([(4, 5), (2, 295)], 0, (2, 0, 59.8)),
        ([(4, 15), (2, 295)], 10, (4, 0, 0.8)),
        ([(3, 5)], 0, (3, 0, 0.8)),
        ([(i, 5) for i in range(11)], 0, (8, 8, 2.8)),
    ],
    ids=[f"PK-{i:02d}" for i in range(1, 15)],
)
def test_examples(pairs, context, expected):
    result = run(pairs, context)
    assert (result.count, result.start, result.hold) == expected
    if sum(n for _, n in pairs) < 11:
        assert "window_shorter_than_min_hold" in result.warnings


def test_gap_pk15():
    ts = [i / 5 for i in range(62 + 1) if i not in range(53, 60)]
    result = find_peak(ts, [3 if t < 10 else 4 for t in ts], 0, CFG)
    assert result.count == 3


def test_randomized_pk16():
    rng = random.Random(823)
    longer = CFG.model_copy(update={"min_hold_s": 3})
    for _ in range(3000):
        counts = [rng.randrange(5) for _ in range(rng.randint(17, 45))]
        ts = [i / 5 for i in range(len(counts))]
        p = find_peak(ts, counts, 0, CFG)
        # Independent oracle: each block spanning exactly 2s contains eleven samples.
        sm = [median_low(counts[max(0, i - 2) : i + 3]) for i in range(len(counts))]
        assert p.count == max(min(sm[i : i + 11]) for i in range(len(sm) - 10))
        assert min(counts) <= p.count <= max(counts)
        assert find_peak(ts, counts, 0, longer).count <= p.count


def test_short_peak_starts_when_observed():
    result = run([(0, 3), (1, 4)])
    assert result.start == 0.6 and result.snapshot >= 3


def test_snapshot_closest_exact_and_fallback():
    assert run([(2, 6), (3, 1), (2, 6)]).snapshot == 5
    result = run([(2, 10), (3, 5), (0, 30)], context=10)
    # >=2 held with prior context, but only 3 raw tracks in current peak segment.
    assert result.count == 2 and result.snapshot >= 10
    assert result.warnings == ("snapshot_count_mismatch",)


def test_earliest_tie_and_no_samples():
    assert run([(2, 20), (0, 20), (2, 20)]).start == 0
    assert find_peak([-1.0], [5], 0, CFG).warnings == ("no_samples",)
