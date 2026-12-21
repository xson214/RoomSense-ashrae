"""Local video-to-PMV test bench."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import streamlit as st

from artifacts_pmv import ket_hop_pmv_mpc_ngoai_troi as thermal_model
from roomsense.control30m import ControlPolicy, decide_ac_control, map_occupancy_level
from roomsense.database import DATABASE_URL_ENV, DatabaseError, configured_url, save_analysis
from roomsense.thermal import aggregate_profiles, estimate_people

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts_pmv"
PMV_DIR = ARTIFACTS / "pmv"
MPC_WEIGHTS = ARTIFACTS / "ac_mpc30m_full.pt"
MPC_SCALER = ARTIFACTS / "scaler_mpc30m_full.pkl"
VIDEO_TYPES = ("mp4", "mov", "mkv", "avi", "webm")
POSE_NAMES = {
    "sitting": "Ngồi", "standing": "Đứng", "walking": "Đi bộ", "lying": "Nằm", "unknown": "Chưa rõ",
}
GARMENT_NAMES = {
    "short_sleeve": "Ngắn tay", "long_sleeve": "Dài tay", "sleeveless": "Sát nách",
    "long_pants": "Quần dài", "shorts": "Quần ngắn", "skirt_dress": "Váy",
    "shoes": "Giày", "sandals_slippers": "Sandal/dép", "barefoot_socks": "Chân trần/tất",
    "unknown": "Chưa rõ", "not_visible": "Bị che hoặc quá nhỏ",
}
GROUP_NAMES = {"met": "Met", "upper": "Áo", "lower": "Quần/váy", "footwear": "Giày/dép"}
MPC_FEATURE_NAMES = {
    "room_temp_now": "Nhiệt độ phòng hiện tại",
    "room_humid_now": "Độ ẩm trong phòng",
    "desired_temp_30m": "Nhiệt độ phòng mục tiêu",
    "delta_temp_30m": "Chênh lệch giữa mục tiêu và nhiệt độ hiện tại",
    "occupancy_now": "Mã hiện diện",
    "outdoor_temp_now": "Nhiệt độ ngoài trời",
    "outdoor_humid_now": "Độ ẩm ngoài trời",
    "hour_sin": "Giờ đo (sin)",
    "hour_cos": "Giờ đo (cos)",
}
CONTROL_MODE_NAMES = {
    "vacant_eco": "Phòng trống — chế độ tiết kiệm",
    "hold_neutral": "Vùng trung tính — giữ nguyên mức cài",
    "mpc_in_distribution": "MPC 30 phút trong vùng phân bố",
    "safe_fallback_ood": "Dự phòng an toàn (MPC ngoại suy >3σ)",
    "safe_fallback_pmv": "Dự phòng an toàn theo PMV",
    "pmv_only": "Theo mục tiêu PMV",
    "no_pmv": "Chưa có mục tiêu PMV",
}


@st.cache_resource
def video_lock():
    return Lock()


@st.cache_resource
def pmv_model():
    return thermal_model.load_pmv(PMV_DIR)


@st.cache_resource
def mpc_model():
    return thermal_model.load_mpc(MPC_WEIGHTS, MPC_SCALER)


def analyze_video(sample, uploaded, *, fast_mode=True):
    run_dir = ROOT / "out" / "thermal" / uuid4().hex
    meta_file = run_dir / "scan_meta.json"
    with TemporaryDirectory() as temp:
        if uploaded is not None:
            source = Path(temp) / f"video{Path(uploaded.name).suffix.lower()}"
            with source.open("wb") as handle:
                handle.write(uploaded.getbuffer())
        else:
            source = sample

        config = "videotest1.yaml" if sample is not None and sample.name == "videotest1.mp4" else "default.yaml"
        cmd = [
            sys.executable, "-s", "-m", "roomsense", str(source),
            "--config", str(ROOT / "configs" / config), "--out", str(run_dir),
            "--meta-out", str(meta_file),
        ]
        if fast_mode:
            cmd.extend(["--fast-peak", "--snapshot-only"])
        # Streamlit saves both results together under the original video name.
        worker_env = os.environ.copy()
        worker_env.pop(DATABASE_URL_ENV, None)
        with video_lock():
            process = subprocess.run(
                cmd, cwd=ROOT, env=worker_env, capture_output=True, text=True, encoding="utf-8",
                errors="replace", check=False,
            )
        output = run_dir / source.stem
    if process.returncode:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise RuntimeError((process.stderr or process.stdout)[-4000:])

    [report_path] = output.glob("*.json")
    document = json.loads(report_path.read_text(encoding="utf-8"))
    scan_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    annotated_mp4 = output / f"{output.name}_annotated.mp4"
    snapshot_jpg = output / f"{output.name}_snapshot.jpg"
    return {
        "document": document,
        "profiles": estimate_people(document),
        "annotated_path": annotated_mp4 if annotated_mp4.is_file() else None,
        "snapshot_path": snapshot_jpg if snapshot_jpg.is_file() else None,
        "scan_meta": scan_meta,
        "fast_mode": fast_mode,
    }


def video_input():
    st.header("Video đầu vào")
    mode = st.radio("Nguồn video", ["Video mẫu", "Tải video lên"], horizontal=True)
    sample = None
    uploaded = None
    if mode == "Video mẫu":
        samples = sorted(
            p for p in (ROOT / "video_test").glob("*") if p.is_file() and p.suffix.lower()[1:] in VIDEO_TYPES
        )
        default = next((i for i, p in enumerate(samples) if p.name == "videotest2.mp4"), 0)
        sample = st.selectbox("Chọn video", samples, index=default if samples else None, format_func=lambda p: p.name)
        if not samples:
            st.caption("Thêm video vào thư mục video_test hoặc chọn Tải video lên.")
    else:
        uploaded = st.file_uploader("Chọn tệp video", type=VIDEO_TYPES)

    fast_mode = st.toggle(
        "Chế độ nhanh tối ưu 30 phút (quét 2 pha + ảnh snapshot)",
        value=True,
        help="Tự động thích ứng với video từ vài chục giây đến <30 phút: quét keyframe tìm vùng đỉnh đông rồi chỉ phân tích sâu 12 giây quanh peak.",
    )
    name = sample.name if sample else uploaded.name if uploaded else None
    source_key = f"{sample if sample else uploaded.file_id if uploaded else None}|{fast_mode}"
    if st.button("Phân tích video", type="primary", disabled=name is None, width="stretch"):
        st.session_state.pop("video_result", None)
        with st.spinner("Đang phân tích video…"):
            try:
                run = analyze_video(sample, uploaded, fast_mode=fast_mode)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error("Không phân tích được tệp video. Hãy thử một tệp khác hoặc kiểm tra môi trường RoomSense.")
                with st.expander("Chi tiết lỗi"):
                    st.code(str(exc))
            else:
                st.session_state.video_result = {
                    "source_key": source_key, "name": name,
                    "source_mode": "sample" if sample is not None else "upload",
                    **run,
                }
    run = st.session_state.get("video_result")
    return run if run and run["source_key"] == source_key else None


def pmv_inputs(meta, estimates):
    categories = meta["categories"]
    numeric = meta["numeric_support"]
    climates = categories[thermal_model.PMV_CAT[0]]
    seasons = categories[thermal_model.PMV_CAT[1]]
    with st.expander("Điều kiện phòng dùng để tính PMV", expanded=estimates is None):
        st.caption("Giá trị mẫu để chạy thử. Thay bằng điều kiện của phòng nếu bạn có số đo.")
        left, right = st.columns(2)
        climate = left.selectbox("Khí hậu Köppen", climates, index=climates.index("Aw"))
        season = right.selectbox("Mùa trong dữ liệu PMV", seasons, index=seasons.index("Summer"))
        strategies = [s for s in categories[thermal_model.PMV_CAT[2]]
                      if f"{climate}||{s}" in meta["climate_building_support"]]
        cooling = left.selectbox("Kiểu làm mát", strategies)
        humidity = right.number_input("Độ ẩm trong phòng (%)", *numeric["Relative humidity (%)"], 60.0, 0.5)
        air_speed = left.number_input("Vận tốc gió trong phòng (m/s)", *numeric["Air velocity (m/s)"], 0.15, 0.01)
        override = estimates is not None and st.checkbox("Nhập Met và Clo thủ công")
        met, clo = (estimates["met"], estimates["clo"]) if estimates else (None, None)
        if estimates is not None and override:
            met = left.number_input("Mức hoạt động (met)", *numeric["Met"], estimates["met"], 0.01, format="%.3f")
            clo = right.number_input("Cách nhiệt trang phục (clo)", *numeric["Clo"], estimates["clo"], 0.01, format="%.3f")
    return {
        "climate": climate, "season": season, "cooling_strategy": cooling, "room_humid": humidity,
        "air_velocity": air_speed, "met": met, "clo": clo,
    }, override


def use_mpc_example():
    st.session_state.update(mpc_room_temp=30.0, mpc_outdoor_temp=35.0, mpc_outdoor_humid=70.0,
                            mpc_occupancy=2, mpc_time=time(15, 0))


def show_mpc(pmv, pmv_config, metric, *, peak_count=None):
    with st.container(border=True):
        st.subheader("Điều khiển điều hòa chu kỳ 30 phút (MPC + Bảo vệ)")
        st.caption(f"MPC {thermal_model.MPC_HORIZON_MINUTES} phút kết hợp lớp bảo vệ chống ngoại suy và chống giật máy nén.")
        missing = [path.name for path in (MPC_WEIGHTS, MPC_SCALER) if not path.is_file()]
        if missing:
            st.warning(f"Thêm tệp {', '.join(missing)} vào artifacts_pmv để tính mức cài MPC.")

        st.button("Dùng thông số MPC mẫu", on_click=use_mpc_example)
        left, right = st.columns(2)
        room_temp = left.number_input(
            "Nhiệt độ phòng hiện tại (°C)", 10.0, 45.0, value=None, step=0.5, key="mpc_room_temp"
        )
        outdoor_temp = right.number_input(
            "Nhiệt độ ngoài trời (°C)", -15.0, 55.0, value=None, step=0.5, key="mpc_outdoor_temp"
        )
        room_capacity = left.number_input(
            "Sức chứa phòng (người)", 1, 200, value=20, step=1, key="ctrl_room_capacity",
            help="Dùng để tự động quy đổi số người từ video sang mã hiện diện 0–3.",
        )
        outdoor_humid = right.number_input(
            "Độ ẩm ngoài trời (%)", 0.0, 100.0, value=None, step=0.5, key="mpc_outdoor_humid"
        )
        auto_occ = map_occupancy_level(peak_count, int(room_capacity)) if peak_count is not None else None
        occ_placeholder = (
            f"Tự động theo video (mã {auto_occ})" if auto_occ is not None else "Chọn mã 0–3"
        )
        manual_occupancy = left.selectbox(
            "Mã hiện diện theo log (0–3)", (0, 1, 2, 3), index=None, placeholder=occ_placeholder,
            key="mpc_occupancy",
            help="Để trống để tự động quy đổi từ số người peak và sức chứa phòng, hoặc chọn thủ công.",
        )
        occupancy = manual_occupancy if manual_occupancy is not None else auto_occ
        measured_time = right.time_input(
            "Giờ đo tại Việt Nam", value=None, step=60, key="mpc_time",
            help="Để trống để dùng giờ Việt Nam hiện tại.",
        )
        with st.expander("Chính sách bảo vệ 30 phút (Guardrails)", expanded=False):
            g_left, g_right = st.columns(2)
            prev_setpoint = g_left.number_input(
                "Mức cài kỳ trước (°C, tùy chọn)", 16, 30, value=None, step=1, key="ctrl_prev_setpoint",
                help="Dùng để giữ nguyên khi phòng đã ở vùng trung tính và giới hạn bước nhảy mỗi 30 phút.",
            )
            max_step = g_right.number_input(
                "Bước nhảy tối đa mỗi 30 phút (°C)", 1, 6, value=2, step=1, key="ctrl_max_step"
            )
            comfort_min = g_left.number_input("Cận dưới tiện nghi (°C)", 18, 26, value=22, step=1, key="ctrl_min")
            comfort_max = g_right.number_input("Cận trên tiện nghi (°C)", 24, 30, value=27, step=1, key="ctrl_max")
        policy = ControlPolicy(
            room_capacity=int(room_capacity),
            comfort_min_c=min(int(comfort_min), int(comfort_max)),
            comfort_max_c=max(int(comfort_min), int(comfort_max)),
            max_step_c=int(max_step),
        )
        prev_sp = int(prev_setpoint) if prev_setpoint is not None else None
        settings = {
            "room_temp": room_temp, "outdoor_temp": outdoor_temp,
            "outdoor_humid": outdoor_humid, "occupancy_level": occupancy,
        }
        dashboard_inputs = {
            **settings,
            "measured_time": measured_time.isoformat(timespec="minutes") if measured_time is not None else None,
            "hour": None,
        }
        if missing:
            return None, dashboard_inputs, policy, prev_sp
        if pmv is None:
            st.info("Phân tích video có người để lấy nhiệt độ mục tiêu cho MPC.")
            return None, dashboard_inputs, policy, prev_sp
        if None in settings.values():
            st.info("Nhập nhiệt độ phòng, nhiệt độ và độ ẩm ngoài trời để tính mức cài MPC.")
            return None, dashboard_inputs, policy, prev_sp

        hour = (measured_time.hour + measured_time.minute / 60
                if measured_time is not None else thermal_model.current_hour_vietnam())
        dashboard_inputs["hour"] = hour
        inputs = {**settings, "room_humid": pmv_config["room_humid"], "hour": hour}
        try:
            diagnostic = thermal_model.get_mpc_setpoint(mpc_model(), inputs, pmv["target_room_temperature_c"])
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Không tính được mức cài thử nghiệm. {exc}")
            return None, dashboard_inputs, policy, prev_sp

        metric.metric("MPC thô (30 phút)", f"{diagnostic['experimental_ac_setpoint_c']} °C")
        status = thermal_model.mpc_status(pmv, diagnostic)
        if status == "experimental_outside_training_distribution":
            fields = " · ".join(
                f"{MPC_FEATURE_NAMES[d['feature']]} ({d['standard_deviations']:.2f}σ)"
                for d in diagnostic["out_of_distribution_features"]
            )
            st.warning(f"MPC ngoại suy ngoài dữ liệu huấn luyện ({fields}). Lớp bảo vệ sẽ chuyển sang công thức an toàn.")
        elif status == "experimental_pmv_target_limited":
            st.warning("Nhiệt độ mục tiêu dùng để tính mức cài nằm ở biên lưới PMV hoặc chưa đạt vùng trung tính.")
        minutes = round(hour * 60)
        occ_note = f"Mã hiện diện {occupancy} ({'chọn tay' if manual_occupancy is not None else 'tự động'})"
        st.caption(
            f"Giờ dùng để tính {minutes // 60:02d}:{minutes % 60:02d} (UTC+7) · "
            f"Độ ẩm phòng {inputs['room_humid']:g}% · {occ_note}."
        )
        result = {
            **diagnostic, "inputs": inputs, "status": status,
            "forecast_horizon_minutes": thermal_model.MPC_HORIZON_MINUTES,
            "allowed_setpoint_range_c": list(thermal_model.MPC_SETPOINT_RANGE_C),
            "automatic_ir_control_allowed": False,
        }
        return result, dashboard_inputs, policy, prev_sp


def show_result(run):
    profiles = run["profiles"] if run else []
    estimates = aggregate_profiles(profiles) if profiles else None
    with st.container(border=True):
        first, second, third = st.columns(3)
        target_metric, mpc_metric, safe_metric = first.empty(), second.empty(), third.empty()
        target_metric.metric("Mục tiêu phòng (PMV)", "—")
        mpc_metric.metric("MPC thô (30 phút)", "—")
        safe_metric.metric("Đề xuất 30 phút (An toàn)", "—")
        if run:
            occupancy = run["document"]["occupancy"]
            snap = occupancy["snapshot_time"]
            context = f"{occupancy['peak_count']} người tại mức đông ổn định"
            if snap:
                start = run["document"]["window"]["start"]
                offset = (datetime.fromisoformat(snap) - datetime.fromisoformat(start)).total_seconds()
                context += f" · Mốc lấy tư thế +{offset:.1f} s"
            scan_meta = run.get("scan_meta") or {}
            if scan_meta.get("total_elapsed_s") is not None:
                rng = scan_meta.get("analyzed_range_s")
                mode_label = (
                    f"Quét 2 pha ({scan_meta.get('coarse_samples', 0)} mốc → đoạn {rng[0]:.1f}–{rng[1]:.1f}s)"
                    if scan_meta.get("mode") == "fast_peak_two_pass" and rng
                    else "Phân tích nhanh 1 pha"
                    if scan_meta.get("mode") == "fast_single_pass"
                    else "Phân tích đầy đủ toàn clip"
                )
                context += f" · {mode_label} · {scan_meta['total_elapsed_s']:.1f}s"
            st.caption(context)

    meta = json.loads((PMV_DIR / "metadata.json").read_text(encoding="utf-8"))
    config, override = pmv_inputs(meta, estimates)
    pmv = None
    if profiles:
        try:
            pmv = thermal_model.get_pmv_target(pmv_model(), config)
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Không tính được nhiệt độ mục tiêu. {exc}")
        else:
            target_metric.metric("Mục tiêu phòng (PMV)", f"{pmv['target_room_temperature_c']:.1f} °C")
            st.caption(
                f"PMV dự đoán {pmv['predicted_pmv']:+.3f} · {config['met']:.3f} met · {config['clo']:.3f} clo"
                f" · {'Met/Clo nhập tay' if override else 'Met/Clo ước lượng từ video'}"
            )
            if pmv["neutral_range_c"]:
                low, high = pmv["neutral_range_c"]
                st.write(f"Khoảng có PMV từ −0,5 đến +0,5 trên lưới thử: **{low:.1f}–{high:.1f} °C**")
            if pmv["at_search_boundary"] or not pmv["neutral_target_found"]:
                st.warning("Mục tiêu nằm sát giới hạn nhiệt độ của nhóm dữ liệu, hoặc chưa tìm thấy mức PMV trung tính.")
            missing = sum(bool(p["assumed"]) for p in profiles)
            if missing and not override:
                st.info(f"{missing}/{len(profiles)} người dùng giá trị thay thế cho tư thế hoặc trang phục chưa rõ.")
    elif run:
        st.info("Chưa có người được xác nhận trong khoảng đếm. Đề xuất chuyển điều hòa sang chế độ chờ/tiết kiệm.")

    peak_count = int(run["document"]["occupancy"]["peak_count"]) if run else None
    mpc, mpc_inputs, policy, prev_sp = show_mpc(pmv, config, mpc_metric, peak_count=peak_count)
    if run is None:
        return None, mpc_inputs

    document = run["document"]
    control = decide_ac_control(
        document,
        pmv,
        mpc,
        room_temp=mpc_inputs["room_temp"] if mpc_inputs else None,
        previous_setpoint_c=prev_sp,
        policy=policy,
    )
    rec = control["recommended_ac_setpoint_c"]
    safe_metric.metric("Đề xuất 30 phút (An toàn)", f"{rec} °C" if rec is not None else "—")
    mode_text = CONTROL_MODE_NAMES.get(control["decision_mode"], control["decision_mode"])
    st.success(f"**Khuyến nghị 30 phút tới ({mode_text}):** " + " ".join(control["reasons"]))

    if document["quality"]["warnings"]:
        st.caption("Cảnh báo RoomSense · " + ", ".join(document["quality"]["warnings"]))
    with st.expander("Tư thế và trang phục theo từng người"):
        if profiles:
            st.dataframe([
                {
                    "ID JSON": p["person_id"], "Tư thế": POSE_NAMES[p["pose"]],
                    **{GROUP_NAMES[g]: GARMENT_NAMES[label] for g, label in p["clothing"].items()},
                    "Met": p["met"], "Clo": p["clo"],
                    "Giả định": ", ".join(
                        f"{GROUP_NAMES[g]} = {GARMENT_NAMES.get(value, value)}" for g, value in p["assumed"].items()
                    ),
                } for p in profiles
            ], hide_index=True)
        else:
            st.caption("Chưa có người trong JSON.")
    report = {
        "video": run["name"], "scan_summary": run.get("scan_meta"), "occupancy": document["occupancy"],
        "room_conditions": config,
        "met_clo_source": "manual" if override else "video_estimate" if estimates is not None else None,
        "video_estimates": estimates, "pmv": pmv, "profiles": profiles,
        "video_quality": document["quality"], "mpc": mpc, "control_30m": control,
    }
    return report, mpc_inputs


def json_download(label, document, filename):
    st.download_button(label, json.dumps(document, ensure_ascii=False, indent=2), filename,
                       mime="application/json", on_click="ignore")


def save_database_result(run, report, mpc_inputs):
    database_url = configured_url()
    if database_url is None or run is None or report is None:
        return

    snapshot = {**report, "source_mode": run.get("source_mode"), "mpc_inputs": mpc_inputs}
    if run.get("saved_dashboard") != snapshot:
        try:
            save_analysis(
                database_url, run["document"], source_name=Path(run["name"]).name, thermal=snapshot,
            )
        except DatabaseError:
            st.warning("Chưa lưu được vào PostgreSQL. Kiểm tra kết nối, quyền ghi và lược đồ roomsense.")
            return
        run["saved_dashboard"] = snapshot
    st.caption("Đã lưu kết quả vào PostgreSQL.")


def main():
    st.set_page_config(page_title="RoomSense · PMV và MPC 30 phút", layout="wide")
    st.title("Điều chỉnh nhiệt độ điều hòa chu kỳ 30 phút")
    st.markdown("**RoomSense**  ·  Quét nhanh thích ứng theo độ dài video → PMV mục tiêu → Đề xuất điều khiển 30 phút an toàn.")

    left, right = st.columns([5, 7], gap="large")
    with left:
        run = video_input()
        if run:
            if run.get("annotated_path"):
                st.video(str(run["annotated_path"]))
            elif run.get("snapshot_path"):
                st.image(str(run["snapshot_path"]), caption="Khung đại diện tại thời điểm peak đã gán nhãn")
            json_download("Tải JSON nhận diện", run["document"], "roomsense.json")
    with right:
        st.header("Nhiệt độ và đề xuất điều khiển 30 phút")
        report, mpc_inputs = show_result(run)
        if report is not None and (report["pmv"] is not None or report.get("control_30m") is not None):
            json_download("Tải kết quả nhiệt độ & điều khiển", report, "roomsense-pmv.json")
        save_database_result(run, report, mpc_inputs)


if __name__ == "__main__":
    main()
