# RoomSense — Bản cải tiến tối ưu điều khiển điều hòa chu kỳ 30 phút

Tài liệu này mô tả phiên bản cải tiến của **RoomSense** dành cho bài toán **điều chỉnh nhiệt độ điều hòa mỗi 30 phút một lần**, đồng thời chạy cực nhanh với các **video test/demo có độ dài linh hoạt** (từ vài chục giây, 2 phút, đến dưới 30 phút).

---

## Phần 1 — Tóm tắt cách thức hoạt động

Thay vì giải mã và chạy đủ 4 mô hình thị giác nặng (`YOLO26m-pose @ 1600`, `SigLIP 2`, `SegFormer`, `FashionCLIP`) cộng thêm mã hóa lại toàn bộ MP4 cho hàng nghìn khung hình, bản cải tiến hoạt động theo **3 bước gọn nhẹ**:

1. **Quét nhanh thích ứng theo độ dài video (Adaptive Fast-Peak):**
   * **Video ngắn (≤ 18 giây):** chạy trực tiếp 1 pha tối ưu (đã bật batch GPU FP16, khóa sớm nhãn trang phục và chỉ xuất ảnh snapshot thay vì encode MP4).
   * **Video dài hơn (> 18 giây — ví dụ 30 giây, 2 phút, 5 phút hoặc < 30 phút):**
     * **Pha 1 (Quét thô < 0,5 giây):** chỉ giải mã khung khóa (**I-frames**), chạy batch `YOLO @ 640px` (không chạy tracker, không chạy tư thế/trang phục) để tìm đoạn có mức đông ổn định cao nhất.
     * **Pha 2 (Phân tích sâu ~10–15 giây):** nhảy thẳng (`seek`) tới **đoạn 12 giây bao quanh đỉnh đông** rồi mới chạy đầy đủ `YOLO26m-pose @ 1600` + `ByteTrack` + `SigLIP 2` + `SegFormer` + `FashionCLIP` và lưu **1 ảnh khung đại diện đã vẽ nhãn (`_snapshot.jpg`)**.
2. **Quy đổi nhiệt học & Dự đoán PMV/MPC:**
   * Quy đổi tư thế và trang phục tại khung đại diện thành **Met**, **Clo** trung bình phòng → `PMVNet` chọn **nhiệt độ phòng mục tiêu** (`target_room_temperature_c`).
   * Tự động quy đổi `peak_count` và sức chứa phòng thành **mã hiện diện 0–3** → đưa cùng cảm biến phòng, thời tiết ngoài trời và giờ Việt Nam vào **MPC 30 phút** (`ac_mpc30m_full.pt`).
3. **Lớp bảo vệ ra quyết định điều hòa 30 phút (Guardrails):**
   * Xử lý phòng trống (**chế độ tiết kiệm/chờ**), giữ nguyên mức cài khi phòng đã nằm trong **vùng trung tính PMV** (chống đóng/ngắt máy nén), tự động **chuyển sang công thức bù nhiệt an toàn** khi MPC cảnh báo ngoại suy (`> 3σ`), kẹp trong **dải tiện nghi `22–27°C`** và giới hạn **bước nhảy tối đa `±2°C / 30 phút`**.
   * Hệ thống **không tự phát lệnh IR** (`automatic_ir_control_allowed: false`); mọi quyết định đều đi kèm lý do rõ ràng và có thể lưu vào PostgreSQL để đánh giá vòng kín sau 30 phút.

```mermaid
flowchart TD
    V["Video đầu vào (vài chục giây → 2 phút → < 30 phút)"] --> D{"Thời lượng > 18s?"}
    D -- "Không (video ngắn)" --> F["Phân tích nhanh 1 pha (FP16 + Early-stop + Snapshot)"]
    D -- "Có (video dài)" --> C["Pha 1: Quét I-frames + YOLO 640px batch (< 0,5s)"]
    C --> W["Chọn đoạn 12s quanh đỉnh đông ổn định"]
    W --> F2["Pha 2: Seek & phân tích đầy đủ 12s (YOLO 1600 + SigLIP 2 + SegFormer/FashionCLIP FP16)"]
    F --> J["JSON nhận diện + Ảnh Snapshot (.jpg)"]
    F2 --> J
    J --> M{"peak_count == 0?"}
    M -- "Có (phòng trống)" --> ECO["Chế độ tiết kiệm / chờ tắt (vacant_eco)"]
    M -- "Không (có người)" --> PMV["Met/Clo → PMVNet → Nhiệt độ mục tiêu"]
    PMV --> MPC["Tự động mã hiện diện 0–3 + Cảm biến → MPC 30 phút"]
    MPC --> G["Lớp bảo vệ 30 phút (Deadband · Fallback OOD >3σ · Kẹp 22–27°C · Bước nhảy ±2°C)"]
    G --> OUT["Mức cài điều hòa đề xuất 30 phút + Giải thích + Lưu PostgreSQL"]
```

### Tóm tắt hiệu quả đo thực tế (RTX 3050 Laptop 4 GB)

| Video thử nghiệm | Độ dài | Bản cũ (Toàn clip + MP4) | Bản cải tiến (Tối ưu 30 phút) | Tốc độ tăng | Độ khớp kết quả PMV |
|---|---:|---:|---:|---:|---|
| `videotest2.mp4` (640×352, 14 người) | 11 giây | 17,24 giây | **9,38 giây** (`1 pha`) | **1,84×** | `peak=14`, `25,5°C` (khớp 100%) |
| `videotest3.mp4` (4K AV1, 13 người) | 31 giây | 99,87 giây | **15,53 giây** (`2 pha`: 0,28s + 15,23s) | **6,43×** | `peak=13`, `25,5°C` (khớp 100%) |
| `demo_2min.mp4` (ghép lớp học, 14 người) | 120 giây | ~185 giây *(ước tính)* | **10,51 giây** (`2 pha`: 0,41s + 10,09s) | **~18×** | `peak=14`, `25,0°C` |

---

## Phần 2 — Chi tiết kỹ thuật các cải tiến

### 2.1. Cơ chế quét nhanh 2 pha thích ứng theo độ dài video

Được cài đặt tại [roomsense/video.py](roomsense/video.py), [roomsense/peak.py](roomsense/peak.py), [roomsense/tracking.py](roomsense/tracking.py) và [roomsense/pipeline.py](roomsense/pipeline.py).

* **Tự động nhận diện độ dài video:** trước khi giải mã, `video_duration()` đọc metadata thời lượng của tệp.
  * Nếu `duration_s ≤ peak_window_s + 6s` (mặc định `≤ 18s`), hệ thống bỏ qua Pha 1 để tránh tốn công mở tệp 2 lần.
  * Nếu `duration_s > 18s` (từ vài chục giây đến dưới 30 phút), hệ thống kích hoạt chế độ **2 pha (`fast_peak_two_pass`)**.
* **Pha 1 — Quét thô (`_coarse_scan`):**
  * Bước lấy mẫu tự động co giãn theo độ dài video (có thể ghi đè bằng `--coarse-step-s`):
    * `≤ 45 giây`: cách nhau `2,0 giây`
    * `45 – 300 giây` (ví dụ video 2–5 phút): cách nhau `3,0 giây`
    * `> 300 giây` (đến 30 phút): cách nhau `5,0 giây`
  * Chỉ giải mã khung khóa bằng `stream.codec_context.skip_frame = "NONKEY"` trong PyAV, bỏ qua toàn bộ P/B-frames nên đọc rất nhanh. Nếu video nén đặc biệt có quá ít keyframe, hệ thống tự động fallback sang giải mã lấy mẫu đều theo `1 / step_s`.
  * Gom nhóm 8 khung hình/lần chạy `Detector.detect_coarse_batch(..., imgsz=640, conf=0.20)` (tái dùng trọng số YOLO đang nạp, không tốn thêm VRAM) và vẫn áp dụng `roi_polygon`, `exclusion_zones`, `min_keypoints`.
* **Chọn cửa sổ đỉnh đông (`select_coarse_window`):**
  * Làm mượt chuỗi đếm thô bằng **trung vị trượt 3 điểm** để loại nhiễu đơn khung.
  * Tìm mức đông lớn nhất và chọn đoạn duy trì dài nhất; nếu bằng nhau, **ưu tiên đoạn gần cuối video hơn** (`prefer_latest=True`) vì cho chu kỳ điều hòa 30 phút kế tiếp, trạng thái gần thời điểm hiện tại phản ánh chính xác hơn.
  * Cắt cửa sổ dài `peak_window_s` (mặc định **12 giây**), lệch nhẹ về phía trước đỉnh (`45%` trước, `55%` sau) để ByteTrack kịp vượt qua ngưỡng tuổi track (`min_track_age_s = 1s`) trước khi chạm đỉnh.
  * Nếu Pha 1 đếm được `0` người toàn video, Pha 2 vẫn kiểm tra 12 giây cuối ở độ phân giải đầy đủ `1600px` để loại trừ nguy cơ bỏ sót người ở xa.
* **Pha 2 — Phân tích sâu có `seek` (`window_samples`):**
  * Dùng `container.seek()` nhảy thẳng về keyframe sát trước `clip_start`, giữ đúng mốc thời gian gốc `origin_pts` từ Pha 1, rồi chỉ phân tích trong khoảng `[clip_start, clip_end]` (~60 frame ở 5 FPS).
  * JSON xuất ra tuân thủ **100% lược đồ `output.schema.json`** hiện hành (`window.start` và `window.end` phản ánh chính xác đoạn đã phân tích trong video gốc).

### 2.2. Tối ưu suy luận GPU, VRAM và đầu ra trực quan

* **FP16 + Batch size thích ứng theo VRAM ([roomsense/garments.py](roomsense/garments.py), [roomsense/attributes.py](roomsense/attributes.py)):**
  * Trước đây `SegFormer-B2-Clothes` và `FashionCLIP` chạy từng người một ở `FP32`. Nếu chỉ gom batch lớn ở `FP32` trên GPU laptop 4 GB VRAM (như RTX 3050), bộ nhớ tràn sang RAM hệ thống qua PCIe khiến tốc độ giảm mạnh.
  * Bản cải tiến chuyển cả `SegFormer` và `FashionCLIP` sang **`FP16` trên CUDA** (giống cách `SigLIP 2` đang dùng), đồng thời tự chọn `batch_size = 4` cho GPU `≤ 6 GB VRAM` và `batch_size = 8` cho GPU lớn hơn. Nhờ đó giảm mạnh thời gian xử lý mà vẫn giữ VRAM trong giới hạn an toàn.
* **Khóa sớm phiếu trang phục (`Early-stop Votes` trong [roomsense/output.py](roomsense/output.py) và [roomsense/attributes.py](roomsense/attributes.py)):**
  * Trang phục của một người không thay đổi trong vài chục giây. Ở chế độ `--fast-peak`, mỗi `track_id` sau khi tích lũy đủ **`max_votes = 4` phiếu đồng thuận** (hoặc tối đa `6` lần quan sát khi bị che khuất) sẽ tự động dừng gọi `SegFormer + FashionCLIP`, tránh suy luận lặp lại dư thừa.
* **Ảnh khung đại diện (`--snapshot-only` trong [roomsense/annotated.py](roomsense/annotated.py)):**
  * Thay vì giải mã, vẽ khung và mã hóa lại toàn bộ MP4 H.264 (tốn hàng chục đến hàng trăm giây trên video 2–30 phút), chế độ `--snapshot-only` nén nhẹ các khung lấy mẫu trong cửa sổ tập trung dưới dạng JPEG trong RAM (~4–6 MB cho 12 giây), rồi chỉ vẽ HUD + khung bao + nhãn tư thế/trang phục lên **đúng 1 khung đại diện `snapshot_time`** và xuất `<tên clip>_snapshot.jpg`.

### 2.3. Mô-đun điều khiển điều hòa chu kỳ 30 phút (`roomsense/control30m.py`)

Được xây dựng trong [roomsense/control30m.py](roomsense/control30m.py) nhằm biến đầu ra PMV và MPC thành đề xuất điều chỉnh nhiệt độ an toàn, ổn định và giải thích được cho chu kỳ **30 phút/lần**:

1. **Làm mượt số đo cảm biến (`smooth_sensor`):**
   * Hỗ trợ truyền một giá trị đơn hoặc chuỗi số đo trong 3–5 phút gần nhất (cách nhau bằng dấu phẩy trên CLI, ví dụ `--room-temp 29.8,30.1,30.0,32.5,29.9`), tự lấy **trung vị** để loại bỏ nhiễu đột biến khi mở cửa.
2. **Tự động quy đổi mã hiện diện `0–3` (`map_occupancy_level`):**
   * Dựa trên `peak_count` từ video và sức chứa phòng `room_capacity` (mặc định `20` người):
     * `0 người` → mã `0` (Trống)
     * `> 0% đến ≤ 30%` sức chứa → mã `1` (Ít người)
     * `> 30% đến ≤ 70%` sức chứa → mã `2` (Trung bình)
     * `> 70%` sức chứa → mã `3` (Đông người)
   * Người vận hành vẫn có thể ghi đè thủ công nếu muốn khớp tuyệt đối quy ước log riêng.
3. **4 tầng bảo vệ ra quyết định (`decide_ac_control`):**
   * **Tầng 1 — Phòng trống (`vacant_eco`):** Khi `peak_count == 0`, bỏ qua nhánh PMV/MPC theo người, đề xuất chế độ chờ/tiết kiệm điện (`28°C`, hoặc tắt nếu trống thêm 1 chu kỳ xác nhận).
   * **Tầng 2 — Vùng chết trung tính (`hold_neutral`):** Nếu đã có `previous_setpoint_c` và nhiệt độ phòng hiện tại đã sát mục tiêu PMV (`|T_room - T_target| ≤ 0,5°C` hoặc nằm trong `neutral_range_c` với sai lệch `≤ 0,75°C`), giữ nguyên mức cài cũ để tránh đóng/ngắt máy nén liên tục gây tốn điện.
   * **Tầng 3 — Xử lý ngoại suy MPC (`safe_fallback_ood`) & ảnh kém chất lượng:**
     * Khi `MPC` nằm trong phân bố huấn luyện (`≤ 3σ`) và chất lượng ảnh ổn định → dùng mức đề xuất từ `MPC` (`mpc_in_distribution`).
     * Khi `MPC` báo ngoại suy (`experimental_outside_training_distribution`, ví dụ `delta_temp_30m` vượt `3σ` so với tập log huấn luyện) hoặc camera bị lỗi nặng (`low_light`, `no_samples`, `stream_disconnected`) → chuyển sang công thức bù tỉ lệ an toàn theo mục tiêu PMV:
       `T_safe = round(T_target - Kp * (T_room - T_target))` (mặc định `Kp = 0.5`, không đặt cao hơn `T_target` khi đang cần làm lạnh `> 0,5°C`).
   * **Tầng 4 — Kẹp dải tiện nghi & giới hạn bước nhảy:**
     * Giới hạn mức cài trong dải vận hành an toàn **`[22, 27]°C`** (tùy chỉnh được).
     * Nếu có mức cài của chu kỳ 30 phút trước (`previous_setpoint_c`), giới hạn biên độ thay đổi tối đa **`±2°C / 30 phút`** để tránh sốc nhiệt và giảm tải đỉnh cho điều hòa.

---

## Phần 3 — Hướng dẫn sử dụng

### 3.1. Chạy qua giao diện web Streamlit (khuyên dùng cho demo)

Khởi chạy như trước bằng cách nhấp đúp `RoomSense-PMV.bat` hoặc chạy:

```powershell
.\.venv\Scripts\python.exe -s -m streamlit run streamlit_app.py
```

Trên giao diện (`http://127.0.0.1:8501`):
* Tùy chọn **Chế độ nhanh tối ưu 30 phút (quét 2 pha + ảnh snapshot)** được **bật mặc định** — chỉ cần chọn video trong `video_test/` hoặc tải lên clip dài vài chục giây / 2 phút rồi bấm **Phân tích video**. (Có thể tắt nút này nếu muốn xuất đầy đủ MP4 toàn clip như cũ).
* Cột trái hiển thị ngay **ảnh khung đại diện đã vẽ khung** kèm thời gian quét và đoạn giây đã phân tích.
* Cột phải hiển thị 3 chỉ số song song: **Mục tiêu phòng (PMV)** · **MPC thô (30 phút)** · **Đề xuất 30 phút (An toàn)**, kèm chế độ quyết định, lý do bảo vệ và tùy chọn mở rộng **Chính sách bảo vệ 30 phút (Guardrails)** (sức chứa phòng, mức cài kỳ trước, dải 22–27°C, bước nhảy tối đa).
* Tệp `roomsense-pmv.json` tải về (và dữ liệu lưu vào PostgreSQL nếu đặt `ROOMSENSE_DATABASE_URL`) giữ nguyên toàn bộ các trường cũ để tương thích với view `roomsense.dashboard_results`, đồng thời bổ sung thêm khối `scan_summary` và `control_30m`.

### 3.2. Chạy trọn gói 1 lệnh cho chu kỳ 30 phút (CLI)

Chạy đầy đủ **Video (10s – 30 phút) → Fast-Peak → Met/Clo → PMV → MPC → Guardrails → JSON + Snapshot (+ PostgreSQL)**:

```powershell
.\.venv\Scripts\python.exe -s -m roomsense.control30m video_test/videotest3.mp4 `
  --room-temp 29.8,30.1,30.0 `
  --room-humid 60 `
  --outdoor-temp 35 `
  --outdoor-humid 70 `
  --room-capacity 20 `
  --previous-setpoint 26 `
  --hour 15
```

Các tùy chọn hữu ích:
* `--room-temp`, `--room-humid`, `--outdoor-temp`, `--outdoor-humid`: chấp nhận 1 số hoặc danh sách nhiều mẫu đo gần nhất cách nhau bởi dấu phẩy (tự lấy trung vị).
* `--occupancy-code 0|1|2|3`: ghi đè mã hiện diện thủ công (nếu bỏ trống sẽ tự tính từ `peak_count` và `--room-capacity`).
* `--peak-window-s 12`: độ dài đoạn phân tích sâu quanh đỉnh (mặc định 12 giây).
* `--full-video` / `--export-mp4`: tắt quét 2 pha hoặc xuất thêm MP4 khi cần đối chiếu đầy đủ.

### 3.3. Chạy riêng nhánh thị giác nhanh bằng CLI chuẩn

```powershell
# Quét nhanh 2 pha + chỉ xuất ảnh snapshot + JSON nhận diện
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest3.mp4 --fast-peak --snapshot-only --out out/fast_demo

# Vẫn giữ nguyên chế độ đầy đủ cũ khi không truyền --fast-peak
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest3.mp4 --out out/full_demo
```

---

## Phần 4 — Chi tiết kết quả thử nghiệm & Kiểm thử mã nguồn

### 4.1. Đối chiếu chi tiết trên 3 video (NVIDIA GeForce RTX 3050 Laptop 4 GB)

Điều kiện thử PMV/MPC: `Aw`, `Summer`, `Air Conditioned`, độ ẩm phòng `60%`, gió `0,15 m/s`, phòng hiện tại `30°C`, ngoài trời `35°C / 70%`, `15:00`, mức cài kỳ trước `26°C`, bước nhảy tối đa `±2°C`.

| Chỉ số | `videotest2.mp4` (11s) | `videotest3.mp4` (31s, 4K AV1) | `demo_2min.mp4` (120s, 2.409 frame) |
|---|---:|---:|---:|
| Chế độ tự chọn | `fast_single_pass` | `fast_peak_two_pass` | `fast_peak_two_pass` |
| Thời gian Pha 1 (quét thô) | 0,00 s (bỏ qua) | 0,28 s (6 keyframe) | 0,41 s (10 keyframe) |
| Đoạn phân tích Pha 2 | `[0,0 – 10,95]` s (55 frame) | `[9,96 – 21,96]` s (61 frame) | `[63,35 – 75,35]` s (61 frame) |
| Thời gian Pha 2 | 9,37 s | 15,23 s | 10,09 s |
| **Tổng thời gian bản cải tiến** | **9,38 s** | **15,53 s** | **10,51 s** |
| Thời gian bản cũ (Full + MP4) | 17,24 s | 99,87 s | ~185 s *(ước tính)* |
| `peak_count` (bản cũ → mới) | 14 → **14** | 13 → **13** | 14 → **14** |
| `Met / Clo` (bản cũ → mới) | `1,000 / 0,630` → **`1,000 / 0,630`** | `1,046 / 0,562` → **`1,046 / 0,557`** | **`1,014 / 0,630`** |
| Nhiệt độ mục tiêu PMV | **25,5°C** | **25,5°C** | **25,0°C** |
| Mức cài đề xuất 30 phút (An toàn) | **24°C** *(fallback OOD + giới hạn −2°C từ 26°C)* | **24°C** *(fallback OOD + giới hạn −2°C từ 26°C)* | **24°C** *(fallback OOD + giới hạn −2°C từ 26°C)* |

*(Ghi chú: thời gian trên là thời gian xử lý video sau khi mô hình đã nạp vào GPU; trên Streamlit mô hình PMV/MPC được cache sẵn, còn thời gian chạy thực tế ổn định ở mức 10–16 giây bất kể video dài 30 giây hay 2–5 phút.)*

### 4.2. Kiểm thử tự động & Danh sách tệp cải tiến

* **Unit test:** `.\.venv\Scripts\python.exe -s -m pytest -q` → **73 passed** (4 test tích hợp PostgreSQL được bỏ qua khi chưa cấu hình `ROOMSENSE_TEST_DATABASE_URL`), bổ sung mới [tests/test_fast_peak.py](tests/test_fast_peak.py) và [tests/test_control30m.py](tests/test_control30m.py).
* **Kiểm tĩnh:** `ruff check` và `mypy` đạt không lỗi trên toàn bộ 12 tệp nguồn và 2 tệp kiểm thử mới/cập nhật.

| Tệp | Vai trò trong bản cải tiến |
|---|---|
| [roomsense/video.py](roomsense/video.py) | Thêm `video_duration`, `coarse_keyframe_samples` (`NONKEY`) và `window_samples` (`seek` chính xác). |
| [roomsense/peak.py](roomsense/peak.py) | Thêm `select_coarse_window` chọn đoạn 12s quanh đỉnh ổn định gần nhất. |
| [roomsense/tracking.py](roomsense/tracking.py) | Thêm `Detector.detect_coarse_batch` đếm nhanh theo batch ở `640px`. |
| [roomsense/garments.py](roomsense/garments.py) | Chuyển `SegFormer` sang FP16 trên CUDA + batching thích ứng theo VRAM (`predict_batch`). |
| [roomsense/attributes.py](roomsense/attributes.py) | Chuyển `FashionCLIP` sang FP16 + `predict_batch` + `Votes.settled` cho early-stop. |
| [roomsense/output.py](roomsense/output.py) | Thêm `needs_clothing`, `record_clothing`, early-stop theo track và ghi nhận `last_snapshot_t`. |
| [roomsense/annotated.py](roomsense/annotated.py) | Thêm `snapshot_path`, `save_snapshot_image` xuất ảnh JPG an toàn đường dẫn Unicode. |
| [roomsense/pipeline.py](roomsense/pipeline.py) | Điều phối quét nhanh 2 pha thích ứng, batch trang phục, xuất snapshot và lưu `last_run_meta`. |
| [roomsense/control30m.py](roomsense/control30m.py) | **Mô-đun mới:** quy đổi `occupancy_level`, làm mượt cảm biến, 4 tầng Guardrails và CLI 30 phút. |
| [roomsense/__main__.py](roomsense/__main__.py) | Bổ sung các cờ `--fast-peak`, `--snapshot-only`, `--peak-window-s`, `--coarse-step-s`, `--meta-out`. |
| [streamlit_app.py](streamlit_app.py) | Tích hợp chế độ nhanh 30 phút mặc định, hiển thị ảnh snapshot và khối khuyến nghị điều khiển an toàn. |
| [roomsense/config.py](roomsense/config.py) | Bổ sung trường tùy chọn `attributes.max_votes`. |
