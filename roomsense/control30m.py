"""Optimal 30-minute AC temperature control loop combining fast-peak vision, PMV, MPC, and guardrails."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from .config import DEFAULT, load_config
from .database import DatabaseError, configured_url, save_analysis
from .thermal import aggregate_profiles, estimate_people

SEVERE_VIDEO_WARNINGS = frozenset({"no_samples", "low_light", "stream_disconnected"})


@dataclass(frozen=True)
class ControlPolicy:
    room_capacity: int = 20
    comfort_min_c: int = 22
    comfort_max_c: int = 27
    vacant_eco_setpoint_c: int = 28
    deadband_c: float = 0.5
    max_step_c: int = 2
    fallback_kp: float = 0.5
    horizon_minutes: int = 30


def smooth_sensor(values: float | Sequence[float]) -> float:
    """Return a spike-resistant sensor reading (median when a recent window is supplied)."""
    if isinstance(values, (int, float)):
        return float(values)
    nums = [float(v) for v in values]
    if not nums:
        raise ValueError("sensor readings cannot be empty")
    return float(median(nums))


def map_occupancy_level(peak_count: int, room_capacity: int = 20) -> int:
    """Map detected occupancy count to MPC occupancy code 0..3 using room capacity."""
    if peak_count <= 0:
        return 0
    capacity = max(1, int(room_capacity))
    ratio = peak_count / capacity
    if ratio <= 0.30:
        return 1
    if ratio <= 0.70:
        return 2
    return 3


def decide_ac_control(
    document: dict[str, Any],
    pmv: dict[str, Any] | None,
    mpc: dict[str, Any] | None,
    *,
    room_temp: float | None = None,
    previous_setpoint_c: int | None = None,
    policy: ControlPolicy = ControlPolicy(),
) -> dict[str, Any]:
    """Produce a safe, explainable 30-minute AC setpoint recommendation with guardrails."""
    peak_count = int(document["occupancy"]["peak_count"])
    warnings = set(document.get("quality", {}).get("warnings", []))
    severe_video = sorted(warnings & SEVERE_VIDEO_WARNINGS)
    reasons: list[str] = []

    if peak_count <= 0:
        reasons.append(
            "Phòng không có người xác nhận — đề xuất chế độ chờ/tiết kiệm điện "
            f"({policy.vacant_eco_setpoint_c}°C hoặc tắt nếu trống thêm 1 chu kỳ)."
        )
        return {
            "recommended_ac_setpoint_c": policy.vacant_eco_setpoint_c,
            "decision_mode": "vacant_eco",
            "action": "eco_or_standby",
            "reasons": reasons,
            "occupancy_code_auto": 0,
            "previous_setpoint_c": previous_setpoint_c,
            "next_check_minutes": policy.horizon_minutes,
            "automatic_ir_control_allowed": False,
            "policy": asdict(policy),
        }

    occupancy_auto = map_occupancy_level(peak_count, policy.room_capacity)
    if pmv is None:
        reasons.append("Chưa tính được nhiệt độ mục tiêu PMV — giữ nguyên trạng thái hiện tại.")
        return {
            "recommended_ac_setpoint_c": previous_setpoint_c,
            "decision_mode": "no_pmv",
            "action": "keep_current",
            "reasons": reasons,
            "occupancy_code_auto": occupancy_auto,
            "previous_setpoint_c": previous_setpoint_c,
            "next_check_minutes": policy.horizon_minutes,
            "automatic_ir_control_allowed": False,
            "policy": asdict(policy),
        }

    target = float(pmv["target_room_temperature_c"])
    neutral_range = pmv.get("neutral_range_c")

    # 1. Deadband / neutral hold prevents compressor short-cycling when room is already comfortable.
    if room_temp is not None and previous_setpoint_c is not None:
        in_neutral = (
            isinstance(neutral_range, list)
            and len(neutral_range) == 2
            and float(neutral_range[0]) <= room_temp <= float(neutral_range[1])
        )
        if abs(room_temp - target) <= policy.deadband_c or (
            in_neutral and abs(room_temp - target) <= policy.deadband_c + 0.25
        ):
            held = max(policy.comfort_min_c, min(policy.comfort_max_c, int(previous_setpoint_c)))
            reasons.append(
                f"Nhiệt độ phòng hiện tại ({room_temp:.1f}°C) đã sát mục tiêu PMV ({target:.1f}°C, "
                f"sai lệch ≤ {policy.deadband_c:g}°C) — giữ nguyên {held}°C để tránh đóng/ngắt máy nén."
            )
            return {
                "recommended_ac_setpoint_c": held,
                "decision_mode": "hold_neutral",
                "action": "hold",
                "reasons": reasons,
                "occupancy_code_auto": occupancy_auto,
                "previous_setpoint_c": previous_setpoint_c,
                "next_check_minutes": policy.horizon_minutes,
                "automatic_ir_control_allowed": False,
                "policy": asdict(policy),
            }

    # 2. Choose between in-distribution MPC and safe proportional PMV fallback.
    mpc_status = mpc.get("status") if isinstance(mpc, dict) else None
    mpc_ood = mpc_status == "experimental_outside_training_distribution"
    if mpc is not None and not mpc_ood and not severe_video:
        candidate = int(mpc["experimental_ac_setpoint_c"])
        mode = "mpc_in_distribution"
        reasons.append(
            f"MPC 30 phút nằm trong vùng phân bố huấn luyện — lấy mức đề xuất MPC ({candidate}°C)."
        )
    else:
        if severe_video:
            reasons.append(
                f"Cảnh báo chất lượng hình ảnh ({', '.join(severe_video)}) — chuyển sang luật dự phòng an toàn."
            )
        if mpc_ood and isinstance(mpc, dict):
            ood_list = ", ".join(
                f"{item['feature']} ({item['standard_deviations']:.2f}σ)"
                for item in mpc.get("out_of_distribution_features", [])
            )
            reasons.append(
                f"MPC cảnh báo ngoại suy ({ood_list}) — không dùng trực tiếp đầu ra MPC, "
                "chuyển sang công thức bù nhiệt an toàn theo PMV."
            )
        if room_temp is not None:
            error = room_temp - target
            safe_raw = target - policy.fallback_kp * error
            if error > 0.5:
                safe_raw = min(safe_raw, target)
            candidate = round(safe_raw)
            mode = "safe_fallback_ood" if mpc_ood else "safe_fallback_pmv"
            if not mpc_ood:
                reasons.append(
                    f"Tính mức cài an toàn theo mục tiêu PMV {target:.1f}°C và phòng hiện tại {room_temp:.1f}°C "
                    f"(bù tỉ lệ Kp={policy.fallback_kp:g} → {candidate}°C)."
                )
        else:
            candidate = round(target)
            mode = "pmv_only"
            reasons.append(
                f"Chưa có nhiệt độ phòng hiện tại — đề xuất sơ bộ theo mục tiêu PMV ({candidate}°C)."
            )

    # 3. Clamp to operational comfort bounds [comfort_min_c, comfort_max_c].
    clamped = max(policy.comfort_min_c, min(policy.comfort_max_c, candidate))
    if clamped != candidate:
        reasons.append(
            f"Giới hạn mức cài trong dải vận hành an toàn "
            f"[{policy.comfort_min_c}, {policy.comfort_max_c}]°C ({candidate}°C → {clamped}°C)."
        )

    # 4. Rate-limit setpoint change per 30-minute cycle to prevent thermal shock.
    final_setpoint = clamped
    if previous_setpoint_c is not None:
        lo = previous_setpoint_c - policy.max_step_c
        hi = previous_setpoint_c + policy.max_step_c
        limited = max(lo, min(hi, clamped))
        if limited != clamped:
            reasons.append(
                f"Giới hạn tốc độ thay đổi tối đa ±{policy.max_step_c}°C/30 phút so với kỳ trước "
                f"({previous_setpoint_c}°C → {limited}°C thay vì {clamped}°C)."
            )
            final_setpoint = limited

    if previous_setpoint_c is None:
        action = "apply_setpoint"
    elif final_setpoint < previous_setpoint_c:
        action = "cool_down"
    elif final_setpoint > previous_setpoint_c:
        action = "warm_up"
    else:
        action = "hold"

    return {
        "recommended_ac_setpoint_c": final_setpoint,
        "decision_mode": mode,
        "action": action,
        "reasons": reasons,
        "occupancy_code_auto": occupancy_auto,
        "previous_setpoint_c": previous_setpoint_c,
        "next_check_minutes": policy.horizon_minutes,
        "automatic_ir_control_allowed": False,
        "policy": asdict(policy),
    }


def _parse_readings(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    return smooth_sensor(parts)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="RoomSense 30m — Adaptive fast-peak video analysis + PMV/MPC + safe AC control"
    )
    parser.add_argument("source", type=Path, help="Input demo video (tens of seconds to <30 minutes)")
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("out/control30m"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0")
    parser.add_argument("--full-video", action="store_true", help="Disable fast-peak two-pass scan")
    parser.add_argument("--export-mp4", action="store_true", help="Export annotated MP4 instead of snapshot JPG")
    parser.add_argument("--peak-window-s", type=float, default=12.0, help="Focused window length around peak (s)")
    parser.add_argument("--coarse-step-s", type=float, default=None, help="Coarse scan interval override (s)")
    parser.add_argument("--pmv-dir", type=Path, default=root / "artifacts_pmv" / "pmv")
    parser.add_argument("--mpc-model", type=Path, default=root / "artifacts_pmv" / "ac_mpc30m_full.pt")
    parser.add_argument("--mpc-scaler", type=Path, default=root / "artifacts_pmv" / "scaler_mpc30m_full.pkl")
    parser.add_argument("--climate", default="Aw")
    parser.add_argument("--season", default="Summer")
    parser.add_argument("--cooling", default="Air Conditioned")
    parser.add_argument("--room-humid", default="60.0", help="Single value or comma-separated recent readings")
    parser.add_argument("--air-velocity", type=float, default=0.15)
    parser.add_argument("--room-temp", default=None, help="Single value or comma-separated recent readings (C)")
    parser.add_argument("--outdoor-temp", default=None, help="Single value or comma-separated readings (C)")
    parser.add_argument("--outdoor-humid", default=None, help="Single value or comma-separated readings (%)")
    parser.add_argument("--occupancy-code", type=int, choices=(0, 1, 2, 3), default=None)
    parser.add_argument("--room-capacity", type=int, default=20)
    parser.add_argument("--previous-setpoint", type=int, default=None)
    parser.add_argument("--hour", type=float, default=None, help="Vietnam local hour (0..24), default now")
    parser.add_argument("--comfort-min", type=int, default=22)
    parser.add_argument("--comfort-max", type=int, default=27)
    parser.add_argument("--max-step", type=int, default=2)
    args = parser.parse_args()

    from artifacts_pmv import ket_hop_pmv_mpc_ngoai_troi as thermal_model

    from .pipeline import Pipeline

    cfg = load_config(args.config)
    pipeline = Pipeline(cfg, args.device)
    files = pipeline.process(
        args.source,
        args.out,
        fast_peak=not args.full_video,
        snapshot_only=not args.export_mp4,
        peak_window_s=args.peak_window_s,
        coarse_step_s=args.coarse_step_s,
    )
    if not files:
        raise RuntimeError("No recognition JSON was produced.")
    report_path = files[0]
    document = json.loads(report_path.read_text(encoding="utf-8"))
    profiles = estimate_people(document)
    estimates = aggregate_profiles(profiles) if profiles else None

    room_humid = _parse_readings(args.room_humid)
    assert room_humid is not None
    room_temp = _parse_readings(args.room_temp)
    outdoor_temp = _parse_readings(args.outdoor_temp)
    outdoor_humid = _parse_readings(args.outdoor_humid)

    policy = ControlPolicy(
        room_capacity=args.room_capacity,
        comfort_min_c=args.comfort_min,
        comfort_max_c=args.comfort_max,
        max_step_c=args.max_step,
    )

    room_conditions = {
        "climate": args.climate,
        "season": args.season,
        "cooling_strategy": args.cooling,
        "room_humid": room_humid,
        "air_velocity": args.air_velocity,
        "met": estimates["met"] if estimates else None,
        "clo": estimates["clo"] if estimates else None,
    }
    pmv = None
    if estimates is not None:
        pmv = thermal_model.get_pmv_target(thermal_model.load_pmv(args.pmv_dir), room_conditions)

    peak_count = int(document["occupancy"]["peak_count"])
    occ_code = (
        args.occupancy_code
        if args.occupancy_code is not None
        else map_occupancy_level(peak_count, policy.room_capacity)
    )
    hour = thermal_model.current_hour_vietnam() if args.hour is None else float(args.hour)
    mpc = None
    mpc_inputs = {
        "room_temp": room_temp,
        "outdoor_temp": outdoor_temp,
        "outdoor_humid": outdoor_humid,
        "occupancy_level": occ_code,
        "measured_time": f"{int(hour) % 24:02d}:{round((hour % 1) * 60) % 60:02d}",
        "hour": hour,
    }
    if (
        pmv is not None
        and room_temp is not None
        and outdoor_temp is not None
        and outdoor_humid is not None
        and args.mpc_model.is_file()
        and args.mpc_scaler.is_file()
    ):
        mpc_raw = thermal_model.get_mpc_setpoint(
            thermal_model.load_mpc(args.mpc_model, args.mpc_scaler),
            {
                "room_temp": room_temp,
                "room_humid": room_humid,
                "outdoor_temp": outdoor_temp,
                "outdoor_humid": outdoor_humid,
                "occupancy_level": occ_code,
                "hour": hour,
            },
            pmv["target_room_temperature_c"],
        )
        mpc = {
            **mpc_raw,
            "inputs": {
                "room_temp": room_temp,
                "room_humid": room_humid,
                "outdoor_temp": outdoor_temp,
                "outdoor_humid": outdoor_humid,
                "occupancy_level": occ_code,
                "hour": hour,
            },
            "status": thermal_model.mpc_status(pmv, mpc_raw),
            "forecast_horizon_minutes": thermal_model.MPC_HORIZON_MINUTES,
            "allowed_setpoint_range_c": list(thermal_model.MPC_SETPOINT_RANGE_C),
            "automatic_ir_control_allowed": False,
        }

    control = decide_ac_control(
        document,
        pmv,
        mpc,
        room_temp=room_temp,
        previous_setpoint_c=args.previous_setpoint,
        policy=policy,
    )
    thermal_report = {
        "video": args.source.name,
        "source_mode": "control30m_cli",
        "scan_summary": pipeline.last_run_meta,
        "occupancy": document["occupancy"],
        "room_conditions": room_conditions,
        "met_clo_source": "video_estimate" if estimates is not None else None,
        "video_estimates": estimates,
        "pmv": pmv,
        "profiles": profiles,
        "video_quality": document["quality"],
        "mpc": mpc,
        "mpc_inputs": mpc_inputs,
        "control_30m": control,
    }
    control_path = report_path.with_name(f"{args.source.stem}_control30m.json")
    control_path.write_text(json.dumps(thermal_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    db_url = configured_url()
    if db_url is not None:
        try:
            save_analysis(db_url, document, source_name=args.source.name, thermal=thermal_report)
        except DatabaseError as exc:
            print(f"[DB warning] {exc}")

    print("\n=== KET QUA DIEU KHIEN DIEU HOA CHU KY 30 PHUT ===")
    print(f"Video: {args.source.name} | Che do quet: {pipeline.last_run_meta.get('mode')}")
    print(
        f"Doan phan tich: {pipeline.last_run_meta.get('analyzed_range_s')} s "
        f"| Tong thoi gian: {pipeline.last_run_meta.get('total_elapsed_s')} s"
    )
    print(f"So nguoi peak: {peak_count} (ma hien dien tu dong: {occ_code})")
    if pmv is not None:
        print(f"Muc tieu phong (PMV): {pmv['target_room_temperature_c']:.1f} C (PMV={pmv['predicted_pmv']:+.3f})")
    if mpc is not None:
        print(f"De xuat MPC tho: {mpc['experimental_ac_setpoint_c']} C ({mpc['status']})")
    print(
        f"MUC CAI DE XUAT 30 PHUT (AN TOAN): {control['recommended_ac_setpoint_c']} C "
        f"[{control['decision_mode']} / {control['action']}]"
    )
    for reason in control["reasons"]:
        print(f" - {reason}")
    print(f"JSON ket qua: {control_path}")


if __name__ == "__main__":
    main()
