from test_output import make_doc

from roomsense.control30m import (
    ControlPolicy,
    decide_ac_control,
    map_occupancy_level,
    smooth_sensor,
)


def test_occupancy_mapping_and_sensor_smoothing():
    assert map_occupancy_level(0, 20) == 0
    assert map_occupancy_level(4, 20) == 1
    assert map_occupancy_level(10, 20) == 2
    assert map_occupancy_level(16, 20) == 3
    assert smooth_sensor(28.5) == 28.5
    assert smooth_sensor([28.1, 28.2, 39.0, 28.0, 28.3]) == 28.2


def test_vacant_room_switches_to_eco_mode():
    doc = make_doc()
    doc["occupancy"]["peak_count"] = 0
    doc["people"] = []

    res = decide_ac_control(doc, pmv=None, mpc=None, room_temp=29.0, previous_setpoint_c=24)
    assert res["decision_mode"] == "vacant_eco"
    assert res["recommended_ac_setpoint_c"] == 28
    assert res["automatic_ir_control_allowed"] is False


def test_neutral_deadband_holds_previous_setpoint():
    doc = make_doc()
    pmv = {"target_room_temperature_c": 25.5, "neutral_range_c": [24.0, 26.5]}
    mpc = {"experimental_ac_setpoint_c": 23, "status": "experimental_unvalidated"}

    res = decide_ac_control(doc, pmv, mpc, room_temp=25.7, previous_setpoint_c=25)
    assert res["decision_mode"] == "hold_neutral"
    assert res["action"] == "hold"
    assert res["recommended_ac_setpoint_c"] == 25


def test_ood_mpc_falls_back_safely_and_respects_rate_limit():
    doc = make_doc()
    pmv = {"target_room_temperature_c": 25.5, "neutral_range_c": [24.0, 26.5]}
    mpc = {
        "experimental_ac_setpoint_c": 18,
        "status": "experimental_outside_training_distribution",
        "out_of_distribution_features": [{"feature": "delta_temp_30m", "standard_deviations": 10.12}],
    }
    policy = ControlPolicy(comfort_min_c=22, comfort_max_c=27, max_step_c=2, fallback_kp=0.5)

    # room_temp=30.0, target=25.5 -> safe_raw = 25.5 - 0.5*(4.5) = 23.25 -> 23 C.
    res = decide_ac_control(doc, pmv, mpc, room_temp=30.0, previous_setpoint_c=None, policy=policy)
    assert res["decision_mode"] == "safe_fallback_ood"
    assert res["recommended_ac_setpoint_c"] == 23

    # With previous_setpoint_c=26 and max_step_c=2 -> rate-limited to 24 C.
    limited = decide_ac_control(doc, pmv, mpc, room_temp=30.0, previous_setpoint_c=26, policy=policy)
    assert limited["recommended_ac_setpoint_c"] == 24
    assert limited["action"] == "cool_down"


def test_in_distribution_mpc_used_and_clamped_to_comfort_range():
    doc = make_doc()
    pmv = {"target_room_temperature_c": 25.0, "neutral_range_c": [24.0, 26.0]}
    mpc = {"experimental_ac_setpoint_c": 20, "status": "experimental_unvalidated"}

    res = decide_ac_control(doc, pmv, mpc, room_temp=27.0, previous_setpoint_c=None)
    assert res["decision_mode"] == "mpc_in_distribution"
    # Clamped from 20 C up to comfort_min_c = 22 C.
    assert res["recommended_ac_setpoint_c"] == 22
