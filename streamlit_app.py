"""Local video-to-PMV test bench."""

import json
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
from roomsense.thermal import aggregate_profiles, estimate_people

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts_pmv"
PMV_DIR = ARTIFACTS / "pmv"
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


@st.cache_resource
def video_lock():
    return Lock()


@st.cache_resource
def pmv_model():
    return thermal_model.load_pmv(PMV_DIR)


@st.cache_resource
def mpc_model():
    return thermal_model.load_mpc(ARTIFACTS / "ac_mpc30m_full.pt", ARTIFACTS / "scaler_mpc30m_full.pkl")


def analyze_video(sample, uploaded):
    run_dir = ROOT / "out" / "thermal" / uuid4().hex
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
        ]
        with video_lock():
            process = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
        output = run_dir / source.stem
    if process.returncode:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise RuntimeError((process.stderr or process.stdout)[-4000:])

    [report_path] = output.glob("*.json")
    document = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "document": document,
        "profiles": estimate_people(document),
        "annotated_path": output / f"{output.name}_annotated.mp4",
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

    name = sample.name if sample else uploaded.name if uploaded else None
    source_key = str(sample) if sample else uploaded.file_id if uploaded else None
    if st.button("Phân tích video", type="primary", disabled=source_key is None, width="stretch"):
        st.session_state.pop("video_result", None)
        with st.spinner("Đang nhận diện người, tư thế và trang phục. Video dài có thể mất vài phút.", show_time=True):
            try:
                run = analyze_video(sample, uploaded)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error("Không phân tích được tệp video. Hãy thử một tệp khác hoặc kiểm tra môi trường RoomSense.")
                with st.expander("Chi tiết lỗi"):
                    st.code(str(exc))
            else:
                st.session_state.video_result = {"source_key": source_key, "name": name, **run}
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


def show_mpc(target, pmv_config):
    with st.expander("Thử thêm mức cài điều hòa bằng MPC"):
        if not st.checkbox("Bật MPC 30 phút"):
            return None
        st.caption("MPC cần số đo hiện tại và mã hiện diện 0–3 theo quy ước log huấn luyện.")
        left, right = st.columns(2)
        room_temp = left.number_input("Nhiệt độ phòng hiện tại (°C)", 10.0, 45.0, 30.0, 0.5)
        outdoor_temp = right.number_input("Nhiệt độ ngoài trời (°C)", -15.0, 55.0, 35.0, 0.5)
        mode = left.selectbox("Mức hiện diện trong log", (0, 1, 2, 3), index=None, placeholder="Chọn mã đã biết")
        outdoor_humid = right.number_input("Độ ẩm ngoài trời (%)", 0.0, 100.0, 70.0, 0.5)
        hour = left.time_input("Giờ của lần đo tại Việt Nam", time(15, 0), step=60)
        if mode is None or hour is None:
            st.info("Chọn mã hiện diện và giờ đo của lần thử để tính mức cài.")
            return None
        inputs = {
            "room_temp": room_temp, "outdoor_temp": outdoor_temp, "outdoor_humid": outdoor_humid,
            "occupancy_level": mode, "hour": hour.hour + hour.minute / 60,
        }
        try:
            diagnostic = thermal_model.get_mpc_setpoint(mpc_model(), {**pmv_config, **inputs}, target)
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Không tính được mức cài thử nghiệm. {exc}")
            return None
        st.metric("Mức cài điều hòa thử nghiệm", f"{diagnostic['experimental_ac_setpoint_c']} °C")
        if diagnostic["outside_training_distribution"]:
            fields = ", ".join(x["feature"] for x in diagnostic["out_of_distribution_features"])
            st.warning(f"Đầu vào xa dữ liệu huấn luyện ở các biến {fields}.")
        st.caption("Chưa kiểm chứng phòng sẽ đạt nhiệt độ mục tiêu sau 30 phút.")
        return {**diagnostic, "inputs": inputs, "forecast_horizon_minutes": 30, "automatic_ir_control_allowed": False}


def show_result(run, profiles, estimates, config, override):
    document = run["document"]
    occupancy = document["occupancy"]
    first, second, third = st.columns([2, 1, 1])
    target_metric = first.empty()
    second.metric("Số người", occupancy["peak_count"], help="Số người tại mức đông nhất được duy trì ổn định.")
    snap = occupancy["snapshot_time"]
    if snap:
        offset = (datetime.fromisoformat(snap) - datetime.fromisoformat(document["window"]["start"])).total_seconds()
        third.metric("Mốc lấy tư thế", f"{offset:.1f} s")

    report = None
    if not profiles:
        target_metric.metric("Nhiệt độ phòng mục tiêu", "—")
        st.info("Chưa có người được xác nhận trong khoảng đếm. Cần video có người để tính nhiệt độ theo Met và Clo.")
    else:
        try:
            pmv = thermal_model.get_pmv_target(pmv_model(), config)
        except (OSError, ValueError, RuntimeError) as exc:
            target_metric.metric("Nhiệt độ phòng mục tiêu", "—")
            st.error(f"Không tính được nhiệt độ mục tiêu. {exc}")
        else:
            target = pmv["target_room_temperature_c"]
            target_metric.metric("Nhiệt độ phòng mục tiêu", f"{target:.1f} °C")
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
            report = {
                "video": run["name"], "occupancy": occupancy, "room_conditions": config,
                "met_clo_source": "manual" if override else "video_estimate",
                "video_estimates": estimates, "pmv": pmv, "profiles": profiles,
                "video_quality": document["quality"],
                "mpc": show_mpc(target, config),
            }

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
    return report


def json_download(label, document, filename):
    st.download_button(label, json.dumps(document, ensure_ascii=False, indent=2), filename,
                       mime="application/json", on_click="ignore")


def main():
    st.set_page_config(page_title="RoomSense · PMV", layout="wide")
    st.title("Nhiệt độ phòng từ video")
    st.markdown("**RoomSense**  ·  Nhận diện trong phòng và tính nhiệt độ mục tiêu theo PMV.")

    left, right = st.columns([5, 7], gap="large")
    with left:
        run = video_input()
        if run:
            st.video(str(run["annotated_path"]))
            json_download("Tải JSON nhận diện", run["document"], "roomsense.json")
    with right:
        st.header("Nhiệt độ đề xuất")
        profiles = run["profiles"] if run else []
        estimates = aggregate_profiles(profiles) if profiles else None
        meta = json.loads((PMV_DIR / "metadata.json").read_text(encoding="utf-8"))
        config, override = pmv_inputs(meta, estimates)
        if run:
            report = show_result(run, profiles, estimates, config, override)
            if report:
                json_download("Tải kết quả nhiệt độ", report, "roomsense-pmv.json")
        else:
            st.info("Chọn video và bấm Phân tích video để nhận nhiệt độ mục tiêu.")


if __name__ == "__main__":
    main()
