import json
import os
from datetime import datetime, time, timedelta
from uuid import uuid4

import pytest
from test_output import make_doc

from roomsense.database import DatabaseError, init_schema, save_analysis


@pytest.fixture(scope="module")
def postgres():
    conninfo = os.environ.get("ROOMSENSE_TEST_DATABASE_URL")
    if not conninfo:
        pytest.skip("set ROOMSENSE_TEST_DATABASE_URL to run PostgreSQL integration tests")

    import psycopg

    init_schema(conninfo)
    return conninfo, psycopg


@pytest.fixture
def test_room(postgres):
    conninfo, psycopg = postgres
    room_id = f"test_room_{uuid4().hex}"
    yield room_id
    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        connection.execute(
            "DELETE FROM roomsense.analysis_results WHERE recognition ->> 'room_id' = %s", (room_id,)
        )


def fetch_results(postgres, room_id):
    conninfo, psycopg = postgres
    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        return connection.execute(
            """
            SELECT analysis_id, source_name, peak_count, recognition, thermal_result,
                   target_room_temperature_c, experimental_ac_setpoint_c
            FROM roomsense.analysis_results
            WHERE recognition ->> 'room_id' = %s
            """,
            (room_id,),
        ).fetchall()


def test_recognition_and_thermal_updates_share_one_row(postgres, test_room):
    conninfo, _ = postgres
    init_schema(conninfo)
    document = {**make_doc(), "room_id": test_room}
    filename = "lớp-học.mp4"

    result_id = save_analysis(conninfo, document, source_name=filename)
    assert fetch_results(postgres, test_room) == [(result_id, filename, 1, document, None, None, None)]

    pmv = {"target_room_temperature_c": 25.5, "predicted_pmv": 0.062}
    thermal = {"pmv": pmv, "mpc": None}
    assert save_analysis(conninfo, document, source_name=filename, thermal=thermal) == result_id
    assert fetch_results(postgres, test_room) == [(result_id, filename, 1, document, thermal, 25.5, None)]

    thermal = {"pmv": pmv, "mpc": {"experimental_ac_setpoint_c": 23}}
    assert save_analysis(conninfo, document, source_name=filename, thermal=thermal) == result_id
    reloaded = json.loads(json.dumps(document, sort_keys=True))
    assert save_analysis(conninfo, reloaded, source_name=filename) == result_id
    assert fetch_results(postgres, test_room) == [(result_id, filename, 1, document, thermal, 25.5, 23)]


def test_distinct_analyses_can_share_room_and_recording_window(postgres, test_room):
    conninfo, _ = postgres
    first = {**make_doc(), "room_id": test_room}
    later = datetime.fromisoformat(first["generated_at"]) + timedelta(microseconds=1)
    second = {**first, "generated_at": later.isoformat()}

    first_id = save_analysis(conninfo, first, source_name="one.mp4")
    second_id = save_analysis(conninfo, second, source_name=None)

    assert first_id != second_id
    assert {row[0]: row[1:] for row in fetch_results(postgres, test_room)} == {
        first_id: ("one.mp4", 1, first, None, None, None),
        second_id: (None, 1, second, None, None, None),
    }


def test_dashboard_exposes_inputs_results_and_people(postgres, test_room):
    conninfo, psycopg = postgres
    document = {**make_doc(), "room_id": test_room}
    thermal = {
        "source_mode": "sample",
        "room_conditions": {
            "climate": "Aw", "season": "Summer", "cooling_strategy": "Air Conditioned",
            "room_humid": 62.5, "air_velocity": 0.15, "met": 1.25, "clo": 0.68,
        },
        "met_clo_source": "manual",
        "mpc_inputs": {
            "room_temp": 30.0, "outdoor_temp": 35.5, "outdoor_humid": 70.0,
            "occupancy_level": 0, "measured_time": "15:30", "hour": 15.5,
        },
        "pmv": {"target_room_temperature_c": 25.5, "predicted_pmv": 0.062},
        "mpc": {"experimental_ac_setpoint_c": 23},
        "profiles": [{
            "person_id": 1, "pose": "standing", "met": 1.2, "clo": 0.45,
            "clothing": {"upper": "short_sleeve", "lower": "long_pants", "footwear": "not_visible"},
            "assumed": {"footwear": "shoes"},
        }],
    }
    analysis_id = save_analysis(conninfo, document, source_name="dashboard.mp4", thermal=thermal)
    snapshot = datetime.fromisoformat(document["occupancy"]["snapshot_time"])
    window_start = datetime.fromisoformat(document["window"]["start"])

    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        row = connection.execute(
            """
            SELECT snapshot_offset_seconds, climate, season, cooling_strategy, room_humidity_pct,
                   air_speed_mps, met, clo, met_clo_source, room_temperature_c, outdoor_temperature_c,
                   outdoor_humidity_pct, occupancy_code, measurement_time_vn::time, mpc_hour_vn,
                   predicted_pmv, target_room_temperature_c, experimental_ac_setpoint_c, source_mode
            FROM roomsense.dashboard_results
            WHERE analysis_id = %s
            """,
            (analysis_id,),
        ).fetchone()
        people = connection.execute(
            """
            SELECT person_id, pose, upper_garment, lower_garment, footwear, met, clo, assumptions
            FROM roomsense.dashboard_people
            WHERE analysis_id = %s
            """,
            (analysis_id,),
        ).fetchall()

    assert row is not None
    assert float(row[0]) == pytest.approx((snapshot - window_start).total_seconds())
    assert row[1:] == (
        "Aw", "Summer", "Air Conditioned", 62.5, 0.15, 1.25, 0.68, "manual",
        30.0, 35.5, 70.0, 0, time(15, 30), 15.5, 0.062, 25.5, 23, "sample",
    )
    assert people == [(1, "standing", "short_sleeve", "long_pants", "not_visible",
                       1.2, 0.45, {"footwear": "shoes"})]


def test_dashboard_keeps_legacy_and_partial_mpc_inputs(postgres, test_room):
    conninfo, psycopg = postgres
    document = {**make_doc(), "room_id": test_room}
    legacy = {
        "pmv": {"target_room_temperature_c": 25.5, "predicted_pmv": 0.062},
        "mpc": {
            "experimental_ac_setpoint_c": 23,
            "inputs": {"room_temp": 30.0, "outdoor_temp": 35.0, "occupancy_level": 2, "hour": 15.5},
        },
    }
    analysis_id = save_analysis(conninfo, document, source_name="dashboard.mp4", thermal=legacy)
    init_schema(conninfo)
    query = """
        SELECT room_temperature_c, outdoor_temperature_c, occupancy_code, mpc_hour_vn, predicted_pmv,
               target_room_temperature_c, experimental_ac_setpoint_c
        FROM roomsense.dashboard_results
        WHERE analysis_id = %s
    """
    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        assert connection.execute(query, (analysis_id,)).fetchone() == (30.0, 35.0, 2, 15.5, 0.062, 25.5, 23)

    # The dashboard can clear a field even if the older MPC inputs still contain it.
    current = {**legacy, "mpc_inputs": {"room_temp": None, "outdoor_temp": 36.0, "occupancy_level": 0}}
    assert save_analysis(conninfo, document, source_name="dashboard.mp4", thermal=current) == analysis_id
    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        assert connection.execute(query, (analysis_id,)).fetchone() == (None, 36.0, 0, None, 0.062, 25.5, 23)

    incomplete = {
        "pmv": None, "mpc": None,
        "mpc_inputs": {"room_temp": 29.5, "outdoor_temp": None, "measured_time": "12:45"},
    }
    assert save_analysis(conninfo, document, source_name="dashboard.mp4", thermal=incomplete) == analysis_id
    with psycopg.connect(conninfo, connect_timeout=5) as connection:
        assert connection.execute(query, (analysis_id,)).fetchall() == [
            (29.5, None, None, None, None, None, None),
        ]
        measurement = connection.execute(
            "SELECT measurement_time_vn::time FROM roomsense.dashboard_results WHERE analysis_id = %s",
            (analysis_id,),
        ).fetchone()
    assert measurement == (time(12, 45),)


def test_database_error_hides_driver_details(monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    secret = "test-password-not-for-output"

    def fail_connection(*_args, **_kwargs):
        raise psycopg.OperationalError(f"Connection rejected, password={secret}")

    monkeypatch.setattr(psycopg, "connect", fail_connection)
    with pytest.raises(DatabaseError) as failure:
        save_analysis(f"password={secret}", make_doc(), source_name="test.mp4")

    assert secret not in str(failure.value)
