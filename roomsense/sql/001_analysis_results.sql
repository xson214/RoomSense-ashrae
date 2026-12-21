CREATE SCHEMA IF NOT EXISTS roomsense;

CREATE TABLE IF NOT EXISTS roomsense.analysis_results (
    analysis_id text PRIMARY KEY,
    source_name text,
    room_id text NOT NULL,
    camera_id text NOT NULL,
    window_start timestamptz NOT NULL,
    window_end timestamptz NOT NULL CHECK (window_end >= window_start),
    generated_at timestamptz NOT NULL,
    peak_count integer NOT NULL CHECK (peak_count >= 0),
    recognition jsonb NOT NULL,
    thermal_result jsonb,
    target_room_temperature_c double precision GENERATED ALWAYS AS (
        (thermal_result #>> '{pmv,target_room_temperature_c}')::double precision
    ) STORED,
    experimental_ac_setpoint_c integer GENERATED ALWAYS AS (
        (thermal_result #>> '{mpc,experimental_ac_setpoint_c}')::integer
    ) STORED,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS analysis_results_camera_time
    ON roomsense.analysis_results (room_id, camera_id, window_start DESC);
