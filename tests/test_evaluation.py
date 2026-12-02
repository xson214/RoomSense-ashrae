from copy import deepcopy

from test_output import make_doc

from tools.evaluate import compare, match_boxes


def test_compare_is_independent_of_ids_and_flags_missing_annotation():
    pred = make_doc()
    gt = deepcopy(pred)
    gt["people"][0]["person_id"] = 121
    assert compare(pred, gt)["matched"] == 1
    gt["occupancy"]["snapshot_time"] = gt["occupancy"]["peak_time"]
    assert "attribute_comparison" in compare(pred, gt)
    gt["frames"] = [{"time": pred["occupancy"]["snapshot_time"], "people": []}]
    result = compare(pred, gt)
    assert result["unmatched_predictions"] == 1 and result["matched"] == 0


def test_one_to_one_pairing_with_misses():
    a, b, c = (0, 0, 3, 3), (20, 20, 24, 25), (40, 40, 45, 45)
    assert match_boxes([a, b], [b, c, a]) == [(0, 2), (1, 0)]
