"""PostgreSQL storage for RoomSense analysis results."""

import argparse
import json
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

DATABASE_URL_ENV = "ROOMSENSE_DATABASE_URL"
SCHEMA_FILE = Path(__file__).with_name("sql") / "001_analysis_results.sql"
DASHBOARD_FILE = SCHEMA_FILE.with_name("002_dashboard_views.sql")

UPSERT_ANALYSIS = """
INSERT INTO roomsense.analysis_results AS saved
    (analysis_id, source_name, room_id, camera_id, window_start, window_end,
     generated_at, peak_count, recognition, thermal_result)
VALUES (%s, %s, %s, %s, %s::timestamptz, %s::timestamptz, %s::timestamptz, %s, %s::jsonb, %s::jsonb)
ON CONFLICT (analysis_id) DO UPDATE SET
    source_name = COALESCE(EXCLUDED.source_name, saved.source_name),
    thermal_result = COALESCE(EXCLUDED.thermal_result, saved.thermal_result),
    updated_at = now()
WHERE (saved.source_name, saved.thermal_result) IS DISTINCT FROM
      (COALESCE(EXCLUDED.source_name, saved.source_name), COALESCE(EXCLUDED.thermal_result, saved.thermal_result))
"""


class DatabaseError(RuntimeError):
    """A database failure safe to report without connection details."""


def configured_url() -> str | None:
    return os.environ.get(DATABASE_URL_ENV, "").strip() or None


@contextmanager
def _connection(conninfo):
    try:
        import psycopg
    except ImportError:
        raise DatabaseError("Psycopg is required. Install the packages in requirements.txt.") from None

    try:
        with psycopg.connect(conninfo, connect_timeout=3) as connection:
            connection.execute("SET LOCAL statement_timeout = '5s'")
            yield connection
    except psycopg.Error:
        raise DatabaseError(
            "PostgreSQL operation failed. Check the connection, database permissions, and roomsense schema."
        ) from None


def init_schema(conninfo):
    with _connection(conninfo) as connection:
        for sql_file in (SCHEMA_FILE, DASHBOARD_FILE):
            connection.execute(sql_file.read_text(encoding="utf-8"), prepare=False)


def save_analysis(conninfo, document, *, source_name, thermal=None) -> str:
    """Insert a recognition document and update its latest thermal result."""
    try:
        recognition_json = json.dumps(
            document, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        thermal_json = None if thermal is None else json.dumps(thermal, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise DatabaseError("The analysis result could not be encoded as JSON for PostgreSQL.") from None

    analysis_id = sha256(recognition_json.encode("utf-8")).hexdigest()
    with _connection(conninfo) as connection:
        connection.execute(
            UPSERT_ANALYSIS,
            (
                analysis_id, source_name, document["room_id"], document["camera_id"], document["window"]["start"],
                document["window"]["end"], document["generated_at"], document["occupancy"]["peak_count"],
                recognition_json, thermal_json,
            ),
        )
    return analysis_id


def main():
    parser = argparse.ArgumentParser(description="Initialize the RoomSense PostgreSQL schema")
    parser.add_argument("command", choices=("init",))
    parser.parse_args()
    conninfo = configured_url()
    if conninfo is None:
        parser.exit(1, f"Set {DATABASE_URL_ENV} before initializing the database.\n")
    try:
        init_schema(conninfo)
    except DatabaseError as exc:
        parser.exit(1, f"{exc}\n")
    print("RoomSense PostgreSQL schema is ready.")


if __name__ == "__main__":
    main()
