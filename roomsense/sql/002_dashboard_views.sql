CREATE OR REPLACE VIEW roomsense.dashboard_results AS
WITH dashboard AS (
    SELECT results.*,
           (recognition #>> '{occupancy,snapshot_time}')::timestamptz AS snapshot_time,
           thermal_result -> 'room_conditions' AS room_conditions,
           thermal_result -> 'pmv' AS pmv,
           thermal_result -> 'mpc' AS mpc,
           CASE WHEN jsonb_typeof(thermal_result -> 'mpc_inputs') = 'object'
                THEN thermal_result -> 'mpc_inputs'
                ELSE thermal_result #> '{mpc,inputs}'
           END AS mpc_inputs,
           CASE WHEN jsonb_typeof(thermal_result -> 'profiles') = 'array'
                THEN thermal_result -> 'profiles'
           END AS profiles
    FROM roomsense.analysis_results AS results
)
SELECT analysis_id,
       source_name,
       thermal_result ->> 'source_mode' AS source_mode,
       room_id,
       camera_id,
       window_start,
       window_end,
       generated_at,
       updated_at,
       peak_count,
       snapshot_time,
       EXTRACT(EPOCH FROM (snapshot_time - window_start))::double precision AS snapshot_offset_seconds,
       recognition #>> '{quality,status}' AS recognition_status,
       recognition #> '{quality,warnings}' AS recognition_warnings,
       room_conditions ->> 'climate' AS climate,
       room_conditions ->> 'season' AS season,
       room_conditions ->> 'cooling_strategy' AS cooling_strategy,
       (room_conditions ->> 'room_humid')::double precision AS room_humidity_pct,
       (room_conditions ->> 'air_velocity')::double precision AS air_speed_mps,
       (room_conditions ->> 'met')::double precision AS met,
       (room_conditions ->> 'clo')::double precision AS clo,
       thermal_result ->> 'met_clo_source' AS met_clo_source,
       jsonb_array_length(profiles) AS profile_count,
       CASE WHEN profiles IS NOT NULL THEN (
           SELECT COUNT(*) FROM jsonb_array_elements(profiles) AS person(data)
           WHERE person.data -> 'assumed' <> '{}'::jsonb
       ) END AS assumed_people_count,
       (mpc_inputs ->> 'room_temp')::double precision AS room_temperature_c,
       (mpc_inputs ->> 'outdoor_temp')::double precision AS outdoor_temperature_c,
       (mpc_inputs ->> 'outdoor_humid')::double precision AS outdoor_humidity_pct,
       (mpc_inputs ->> 'occupancy_level')::integer AS occupancy_code,
       (mpc_inputs ->> 'measured_time')::time AS measurement_time_vn,
       (mpc_inputs ->> 'hour')::double precision AS mpc_hour_vn,
       target_room_temperature_c,
       (pmv ->> 'predicted_pmv')::double precision AS predicted_pmv,
       (pmv #>> '{neutral_range_c,0}')::double precision AS pmv_neutral_min_c,
       (pmv #>> '{neutral_range_c,1}')::double precision AS pmv_neutral_max_c,
       (pmv ->> 'at_search_boundary')::boolean AS pmv_at_search_boundary,
       (pmv ->> 'neutral_target_found')::boolean AS pmv_neutral_target_found,
       experimental_ac_setpoint_c,
       (mpc ->> 'forecast_horizon_minutes')::integer AS mpc_forecast_horizon_minutes,
       mpc ->> 'status' AS mpc_status,
       mpc -> 'out_of_distribution_features' AS mpc_out_of_distribution_features
FROM dashboard;

CREATE OR REPLACE VIEW roomsense.dashboard_people AS
SELECT result.analysis_id,
       (person.data ->> 'person_id')::integer AS person_id,
       person.data ->> 'pose' AS pose,
       person.data #>> '{clothing,upper}' AS upper_garment,
       person.data #>> '{clothing,lower}' AS lower_garment,
       person.data #>> '{clothing,footwear}' AS footwear,
       (person.data ->> 'met')::double precision AS met,
       (person.data ->> 'clo')::double precision AS clo,
       person.data -> 'assumed' AS assumptions
FROM roomsense.analysis_results AS result
CROSS JOIN LATERAL jsonb_array_elements(
    CASE WHEN jsonb_typeof(result.thermal_result -> 'profiles') = 'array'
         THEN result.thermal_result -> 'profiles'
    END
) AS person(data);
