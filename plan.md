# Kế hoạch xây dựng hệ thống nhận diện số người, tư thế và trang phục trong phòng → xuất JSON

Ngày lập: 26/11/2026 · Phiên bản plan: 1.1

### Rà soát trên dữ liệu hiện có

- Ba clip trong `video_test` dài 10,95–30,96 giây, ở 20, 25 và 30 FPS. G1 dùng timestamp trình chiếu (PTS) để lấy mẫu ở 5 Hz. Một clip chỉ có 640×352. Giả định A1 cần được kiểm tra trên camera triển khai.
- Mỗi file là một cửa sổ khi chạy offline, trừ khi truyền `--window-s`. Nếu thiếu giờ quay trong metadata, dùng mốc quy ước 1970-01-01 UTC để biểu diễn giây tương đối; có thể truyền `--start` để gắn giờ quay thực.
- Triển khai G5 cùng G1 để mọi JSON đầu tiên đã có peak và snapshot nhất quán. G2–G4 cần dữ liệu gán nhãn tách biệt. Ba clip này được giữ riêng cho kiểm thử.
- E2E-02 là mục tiêu của hệ thống hoàn chỉnh. Với v1, khi bàn che hết chân, luật 7.2 trả `unknown`. Đo riêng nhóm này trước khi quyết định train mô hình tư thế v2.
- Thông số CPU trong bảng 3.1 chỉ áp dụng cho suy luận ONNX. Đo cả giải mã video, tracking, crop và classifier trên thiết bị mục tiêu trước khi chốt 5 FPS.
- Khi so bbox bằng IoU ở L4, nhãn thật phải ứng với **cùng frame snapshot**. Dùng nhãn theo thời gian để đánh giá thời điểm peak riêng.
- [Hướng dẫn chạy](README.md) · [Báo cáo kiểm thử ba clip](docs/ket-qua.md) · [Sổ tay gán nhãn](docs/gan-nhan.md).

---

## 0. Tóm tắt

**Mục tiêu:** từ video camera trong phòng, mỗi cửa sổ thời gian xuất ra một file JSON gồm: số người tại thời điểm peak, và với từng người tại thời điểm đó: tư thế (nằm / ngồi / đứng / đi lại), áo (dài tay / cộc tay / sát nách), quần hoặc váy, giày hoặc dép.

**Hướng tiếp cận đề xuất:**

| Việc | Giải pháp | Ghi chú |
|---|---|---|
| Phát hiện người + khung xương | `yolo26s-pose` (mặc định), `yolo26n-pose` (thiết bị yếu) | Một model cho cả bbox người và 17 keypoint |
| Giữ ID người qua các frame | ByteTrack (camera cố định) | Có sẵn trong Ultralytics `model.track()` |
| Tư thế | v1: luật hình học trên keypoint + vận tốc. v2: classifier nhỏ học trên keypoint | Không cần train ở v1 |
| Áo, quần/váy, giày/dép | Cắt vùng theo keypoint (thân trên / thân dưới / bàn chân) → 3 classifier nhỏ (`yolo26n-cls` fine-tune) | Cần dữ liệu riêng của phòng |
| Peak | Số người đồng thời lớn nhất **giữ ổn định ≥ 2 giây** trong cửa sổ | Loại nhiễu 1–2 frame |
| Đầu ra | 1 file JSON / cửa sổ, có JSON Schema kiểm tra tự động | Mục 8 và Phụ lục B |

**Phần khó nhất** (cần dồn công sức và kiểm thử kỹ): (1) giày/dép vì bàn chân nhỏ và hay bị che; (2) người ngồi sau bàn bị che chân; (3) định nghĩa peak sao cho không bị nhiễu.

---

## 1. Phạm vi, giả định và các điểm cần chốt

### 1.1 Trong phạm vi

- Đọc video (file hoặc RTSP) từ 1 camera RGB cố định trong 1 phòng.
- Đếm người, phân loại tư thế, trang phục, giày dép.
- Tổng hợp theo cửa sổ thời gian, chọn thời điểm peak, ghi file JSON.

### 1.2 Ngoài phạm vi

- Tính toán nhiệt độ theo ASHRAE (JSON chỉ cần đủ thông tin để module khác dùng).
- Nhận dạng danh tính, nhận dạng khuôn mặt. `person_id` chỉ là ID tạm trong một cửa sổ.
- Ghép nhiều camera cho cùng một phòng (để giai đoạn sau).

### 1.3 Giả định (plan này viết theo các giả định dưới đây)

| # | Giả định | Nếu khác đi thì ảnh hưởng |
|---|---|---|
| A1 | Camera gắn góc cao của phòng, nhìn chéo xuống, độ phân giải ≥ 1280×720 | Camera gắn trần nhìn thẳng xuống: luật tư thế ở mục 7.2 không dùng được, phải train classifier |
| A2 | Mỗi cửa sổ 5 phút xuất 1 JSON (cấu hình được; chế độ offline: 1 JSON cho cả file video) | Chỉ đổi tham số `window_s` |
| A3 | Xử lý 5 frame/giây là đủ | Điều hoà nhiệt độ không cần 30 FPS |
| A4 | Phòng ≤ 20 người | Nhiều hơn: tăng `imgsz`, cân nhắc model m |
| A5 | Python ≥ 3.10, `ultralytics` ≥ 8.4, OpenCV, pytest | YOLO26 cần bản Ultralytics mới |

### 1.4 Câu hỏi nên chốt trước khi bắt đầu

1. Vị trí và loại camera? (góc cao / trần / mắt cá)
2. Phần cứng chạy: PC có GPU, Jetson, hay chỉ CPU?
3. Độ dài cửa sổ và "peak" tính theo cửa sổ nào (5 phút / 1 giờ / cả ngày)?
4. Người chỉ đi ngang qua < 2 giây có tính vào peak không? (plan này: không)
5. Có cần thêm áo khoác, mũ, khăn không? (plan này: để mở rộng, chưa làm)
6. Sản phẩm có thương mại không? (ảnh hưởng license, xem mục 11)

---

## 2. Kiến trúc tổng thể

```
Camera (RTSP / file)
      │  lấy mẫu 5 FPS
      ▼
[1] YOLO26-pose + tracker ──► mỗi frame: danh sách {track_id, bbox, 17 keypoint, conf}
      │
      ├──► [2] Phân loại tư thế  (luật hình học + vận tốc + làm mượt theo thời gian)
      │
      ├──► [3] Cắt vùng theo keypoint ──► 3 classifier: áo / quần-váy / giày-dép
      │         (chạy 1 lần/giây cho mỗi người, cộng dồn phiếu theo track)
      │
      └──► [4] Bộ đếm: số track hợp lệ tại mỗi frame  c(t)
                 │
                 ▼
[5] Bộ tổng hợp cửa sổ: chọn peak ──► lấy snapshot người tại peak ──► gộp thuộc tính
                 │
                 ▼
[6] Ghi JSON (kiểm tra theo JSON Schema, ghi file kiểu atomic)
```

Nguyên tắc thiết kế:

- Mỗi khối là một module thuần (input → output), không phụ thuộc camera, để test độc lập.
- Mọi ngưỡng nằm trong file cấu hình, không viết cứng trong code.
- Phân biệt rõ hai trạng thái: `unknown` (nhìn thấy nhưng model không chắc) và `not_visible` (vùng đó bị che / ngoài khung hình). Module điều hoà sẽ xử lý hai trường hợp này khác nhau.

---

## 3. Lựa chọn model

### 3.1 Người + keypoint: YOLO26-pose

Số liệu từ tài liệu Ultralytics (COCO keypoints, ảnh 640):

| Model | mAP pose 50-95 | CPU ONNX (ms) | T4 TensorRT (ms) | Tham số (M) | Dùng khi |
|---|---|---|---|---|---|
| YOLO26n-pose | 57.2 | 40.3 | 1.8 | 2.9 | Thiết bị yếu, người gần camera |
| **YOLO26s-pose** | 63.0 | 85.3 | 2.7 | 10.4 | **Mặc định** |
| YOLO26m-pose | 68.8 | 218.0 | 5.0 | 21.5 | Có GPU, phòng rộng, người xa/nhỏ |

- Ở 5 FPS, ngân sách là 200 ms/mẫu. Số đo tham khảo của bản s là 85 ms/mẫu cho riêng pose trên CPU trong benchmark ONNX. Cần đo toàn pipeline trên CPU triển khai.
- Quyết định n hay s không dựa vào bảng trên mà dựa vào kết quả test MT-01…MT-04 trên dữ liệu của chính phòng (mục 9.5).
- 17 keypoint COCO (chỉ số 0–16): mũi, 2 mắt, 2 tai, 2 vai (5, 6), 2 khuỷu (7, 8), 2 cổ tay (9, 10), 2 hông (11, 12), 2 gối (13, 14), 2 mắt cá (15, 16).

### 3.2 Tracker

- Camera cố định → **ByteTrack** (`tracker="bytetrack.yaml"`): nhanh, đơn giản.
- Nếu người che nhau nhiều và ID bị đổi thường xuyên → thử BoT-SORT có bật ReID.
- Luôn truyền tham số `tracker=` tường minh, không dựa vào tracker mặc định (mặc định thay đổi giữa các phiên bản Ultralytics).

### 3.3 Tư thế

| Phiên bản | Cách làm | Ưu | Nhược |
|---|---|---|---|
| v1 | Luật hình học trên keypoint + vận tốc (mục 7.2) | Không cần dữ liệu train, giải thích được | Yếu khi chân bị che, camera nhìn thẳng xuống |
| v2 | MLP/GRU nhỏ, đầu vào là keypoint chuẩn hoá + độ tin cậy của 1–2 giây gần nhất | Xử lý được ca che khuất | Cần ~2–5 nghìn mẫu có nhãn |
| Dự phòng | `yolo26n-cls` 4 lớp trên ảnh crop người | Tận dụng ngữ cảnh (ghế, giường) | Phụ thuộc phông nền của phòng |

Làm v1 trước. Chỉ chuyển sang v2 khi kết quả test MT-10…MT-13 không đạt ngưỡng.

### 3.4 Trang phục và giày dép — ba phương án

| | Phương án | Mô tả | Đánh giá |
|---|---|---|---|
| **A (chọn)** | Crop theo keypoint + 3 classifier | Dùng keypoint cắt 3 vùng từ frame gốc độ phân giải đầy đủ, mỗi vùng một classifier `yolo26n-cls` / `yolo26s-cls` | Đơn giản, nhanh, biết ngay vùng nào `not_visible` nhờ độ tin cậy keypoint |
| B | Detector trang phục | Fine-tune YOLO26 detect trên DeepFashion2 (13 lớp: short/long sleeve top, shorts, trousers, skirt, các loại dress…), gán món đồ cho người theo IoU | Không có lớp giày dép; ảnh thời trang khác xa ảnh camera phòng |
| C | Zero-shot | YOLOE-26 với text prompt, hoặc CLIP/SigLIP trên crop | Không cần train. Dùng để dựng nhanh pipeline tuần đầu và gán nhãn sơ bộ, không kỳ vọng đủ chính xác cho giày dép |

Trình tự: tuần đầu dùng C để có JSON chạy từ đầu đến cuối → thu dữ liệu → thay bằng A.

### 3.5 Về model "yolofaceperson"

Model khớp tên này là `iitolstykh/YOLO-Face-Person-Detector` trên Hugging Face: YOLOv8x fine-tune 2 lớp Face và Person. Nó không cho keypoint và không cho thuộc tính trang phục, nên **không dùng làm model chính**. Vai trò có thể có:

- Đếm đối chiếu khi người bị che gần hết thân (chỉ lộ đầu sau màn hình máy tính).
- Làm mờ mặt trong ảnh lưu lại để debug/test.

Lưu ý: đây là bản x (nặng), và model card hướng dẫn cài `ultralytics==8.1.0`, cũ hơn bản cần cho YOLO26. Trước khi dùng phải thử load bằng bản Ultralytics mới, hoặc chạy ở tiến trình/môi trường riêng. Không đưa vào v1.

---

## 4. Bộ nhãn (taxonomy)

Bộ nhãn cố định, dùng thống nhất cho gán nhãn, train, test và JSON.

| Trường | Giá trị hợp lệ | Ghi chú |
|---|---|---|
| `pose` | `lying`, `sitting`, `standing`, `walking`, `unknown` | Ngồi xổm, quỳ → `unknown` ở v1 (ghi rõ trong tài liệu) |
| `upper` (áo) | `short_sleeve`, `long_sleeve`, `sleeveless`, `unknown`, `not_visible` | Tay áo xắn lên trên khuỷu → `short_sleeve` |
| `lower` (quần/váy) | `long_pants`, `shorts`, `skirt_dress`, `unknown`, `not_visible` | Chân váy và váy liền gộp chung một lớp |
| `footwear` | `shoes`, `sandals_slippers`, `barefoot_socks`, `unknown`, `not_visible` | Bốt gộp vào `shoes`. Có lớp chân trần/tất vì trong phòng rất hay gặp |

Phải viết **sổ tay gán nhãn** (1–2 trang, có ảnh ví dụ cho từng lớp và các ca biên: quần lửng, áo tay lỡ, dép quai hậu, váy dài che chân…). Sổ tay này là căn cứ khi hai người gán nhãn khác nhau.

---

## 5. Dữ liệu

### 5.1 Nguồn

| Nguồn | Dùng cho | Hạn chế |
|---|---|---|
| **Video tự quay trong phòng thật** (bắt buộc) | Test toàn bộ; train classifier trang phục, giày dép; tinh chỉnh luật tư thế | Tốn công quay và gán nhãn; cần sự đồng ý của người tham gia |
| PA-100K (100.000 ảnh người đi bộ, 26 thuộc tính: ShortSleeve, LongSleeve, Trousers, Shorts, Skirt&Dress, boots…) | Pre-train classifier áo và quần/váy | Người đứng/đi ngoài trời, không có ngồi/nằm |
| MSP60K (có Short/Long Sleeves; Trousers, Shorts, Long/Short Skirt, Dress; Leather Shoes, Casual Shoes, Boots, Sandals) | Như trên, có thêm nhãn giày/sandal | Vẫn là ảnh giám sát người đi bộ |
| DeepFashion2 (491K ảnh, 13 loại trang phục) | Phương án B, hoặc lấy crop bổ sung | Ảnh thời trang/mua sắm, không có giày dép |
| UT Zappos50K (ảnh catalog: shoes, sandals, slippers, boots) | Tham khảo cho giày dép | Giày trên nền trắng, khác xa bàn chân trong ảnh camera → giá trị thấp |

Kết luận: dữ liệu công khai chỉ để khởi động. Chất lượng cuối cùng phụ thuộc vào dữ liệu tự quay. Kiểm tra điều khoản sử dụng của từng bộ dữ liệu trước khi dùng (nhiều bộ chỉ cho nghiên cứu phi thương mại).

### 5.2 Kế hoạch quay dữ liệu riêng

- ≥ 15 người tham gia (đa dạng vóc dáng, giới tính), mỗi người ≥ 4 bộ trang phục.
- ≥ 3 phòng hoặc 3 vị trí camera.
- 4 điều kiện ánh sáng: ban ngày, đèn tối, ngược sáng cửa sổ, tối chỉ có ánh màn hình.
- Kịch bản quay theo bảng E2E ở mục 9.8.

### 5.3 Chia tập — tránh rò rỉ dữ liệu

- Chia theo **người** và theo **phòng**: người trong tập test không xuất hiện trong tập train; ít nhất 1 phòng chỉ nằm trong test.
- Tập test ("golden set") đóng băng, đánh version, không bao giờ dùng để train hay chỉnh ngưỡng. Chỉnh ngưỡng trên tập validation.
- Quản lý version dữ liệu bằng DVC (hoặc tương đương); mỗi báo cáo test ghi rõ hash của dữ liệu và của model.

### 5.4 Gán nhãn

| Loại nhãn | Mức chi tiết | Công cụ |
|---|---|---|
| Số người | Theo từng giây của clip | CVAT / Label Studio |
| Peak | Số người peak + khoảng thời gian [bắt đầu, kết thúc] | Suy ra từ nhãn số người |
| Tư thế | Theo từng giây cho từng người | CVAT (thuộc tính track) |
| Trang phục, giày dép | 1 nhãn / người / clip, kèm cờ nhìn thấy theo từng giây | CVAT |
| Crop cho classifier | Tự động cắt bằng pipeline, gán sơ bộ bằng zero-shot, người duyệt lại | Script + công cụ duyệt ảnh |

20% dữ liệu test được hai người gán độc lập. Đo độ đồng thuận (Cohen's kappa), mục tiêu ≥ 0.8. Báo cáo kappa riêng với tỉ lệ đồng ý thô, phân tích các ca bất đồng và hòa giải trước khi tính độ chính xác trên nhãn cuối.

---

## 6. Các giai đoạn triển khai

| GĐ | Nội dung | Sản phẩm bàn giao | Điều kiện qua cổng |
|---|---|---|---|
| G0 | Chốt yêu cầu (mục 1.4), bộ nhãn, JSON schema | Tài liệu yêu cầu, `output.schema.json`, sổ tay gán nhãn | Bên dùng JSON đồng ý schema |
| G1 | Khung xương pipeline: pose + track + luật tư thế + trang phục zero-shot + ghi JSON | Chạy được `video → JSON` trên 1 clip | JSON hợp lệ theo schema |
| G2 | Quay và gán nhãn dữ liệu, dựng golden set | Bộ dữ liệu có version, báo cáo kappa | Đủ số lượng theo mục 9.3 |
| G3 | Đo baseline trên golden set | Báo cáo baseline (mọi chỉ số ở mục 9.4) | Biết rõ khoảng cách tới ngưỡng |
| G4 | Train classifier áo / quần-váy / giày-dép; tinh chỉnh luật tư thế (hoặc v2) | Weights + báo cáo MT | Đạt ngưỡng mức model |
| G5 | Hoàn thiện bộ đếm và peak, tổng hợp cửa sổ | Module `aggregate` + test PK | 100% test PK qua |
| G6 | Tích hợp, E2E, hiệu năng, export (ONNX / TensorRT / OpenVINO) | Bản release candidate + báo cáo test đầy đủ | Đạt ngưỡng E2E và hiệu năng |
| G7 | Chạy thử tại hiện trường ở chế độ "chỉ ghi log" | Báo cáo pilot | Đạt tiêu chí FA (mục 9.13) |

---

## 7. Thiết kế chi tiết các module

### 7.1 Phát hiện + tracking

```python
from ultralytics import YOLO

model = YOLO("yolo26s-pose.pt")
for r in model.track(source=src, stream=True, tracker="bytetrack.yaml",
                     conf=0.35, imgsz=640, vid_stride=6):   # 30 FPS / 6 = 5 FPS
    if r.boxes.id is None:          # chưa có track nào
        continue
    ids   = r.boxes.id.int().tolist()
    boxes = r.boxes.xyxy            # (N, 4)
    kpts  = r.keypoints.data        # (N, 17, 3): x, y, conf
```

Một phát hiện được tính là **người hợp lệ** tại frame t khi thoả cả 4 điều kiện:

1. Track đã tồn tại ≥ `min_track_age_s` (1.0 s).
2. Đang khớp ở frame hiện tại, hoặc vừa mất dấu ≤ `max_lost_s` (1.0 s).
3. Có ≥ 4 keypoint với conf ≥ 0.5 (loại áo khoác vắt trên ghế, bóng phản chiếu mờ).
4. Tâm đáy bbox nằm trong `roi_polygon` và ngoài mọi `exclusion_zones` (TV, gương, poster có hình người).

### 7.2 Tư thế v1 — luật hình học

Ký hiệu: S = trung điểm 2 vai, H = trung điểm 2 hông, K = gối, A = mắt cá. `torso_len = |S − H|`.

| Đặc trưng | Cách tính | Ý nghĩa |
|---|---|---|
| `torso_angle` | Góc giữa vector H→S và trục thẳng đứng của ảnh | 0° = thân thẳng đứng, 90° = nằm ngang |
| `knee_angle` | Góc tại gối (hông–gối–mắt cá), lấy bên có conf cao hơn | ~180° = chân duỗi, ~90° = gập |
| `thigh_ratio` | \|K.y − H.y\| / `torso_len` | Nhỏ = đùi nằm ngang (đang ngồi) |
| `bbox_ar` | rộng / cao của bbox | > 1 = dáng nằm |
| `speed` | Quãng dịch chuyển của H trong 1 giây / `torso_len` | Phân biệt đứng và đi |

Thứ tự áp luật (các ngưỡng là **giá trị khởi điểm**, phải tinh chỉnh trên tập validation):

1. Vai hoặc hông có conf < 0.5 → nếu `bbox_ar` > 1.4 thì `lying` (độ tin cậy thấp), ngược lại `unknown`.
2. `torso_angle` > 55°, hoặc (`bbox_ar` > 1.3 và `torso_angle` > 40°) → `lying`.
3. Thân thẳng, nhìn thấy gối: `knee_angle` < 130° hoặc `thigh_ratio` < 0.45 → `sitting`.
4. Thân thẳng, chân duỗi, `speed` > 0.5 liên tục ≥ 0.5 s → `walking`.
5. Thân thẳng, chân duỗi, còn lại → `standing`.
6. Thân thẳng nhưng không thấy gối và mắt cá (bị bàn che) → `unknown` ở v1. Đây là lát cắt phải đo riêng (MT-12); nếu chiếm tỉ lệ lớn thì đó là lý do chuyển sang v2.

Làm mượt: bỏ phiếu đa số trong cửa sổ trượt 1.5 s; chỉ đổi nhãn khi nhãn mới giữ được ≥ 0.6 s (tránh nhấp nháy).

### 7.3 Trang phục và giày dép

Cắt từ **frame gốc độ phân giải đầy đủ** (không cắt từ ảnh đã thu nhỏ về 640):

| Vùng | Cách cắt | Điều kiện `not_visible` |
|---|---|---|
| Thân trên | Hộp bao vai, khuỷu, cổ tay, hông + lề 15% | Cả 2 vai conf < 0.5, hoặc crop < 48 px |
| Thân dưới | Hộp bao hông, gối, mắt cá + lề 15% | Cả 2 gối conf < 0.5, hoặc crop < 48 px |
| Bàn chân | Ô vuông cạnh ≈ 0.6 × độ dài ống chân (gối–mắt cá), tâm lệch xuống dưới mắt cá | Cả 2 mắt cá conf < 0.5, hoặc crop < 28 px |

- Mỗi track chạy classifier 1 lần/giây (trang phục không đổi nhanh), không chạy mọi frame.
- Kết quả cộng dồn theo track: mỗi lần quan sát góp một phiếu có trọng số bằng độ tin cậy. Nhãn cuối = lớp có tổng trọng số cao nhất trong cửa sổ. Quan sát `not_visible` không góp phiếu; nếu mọi quan sát đều `not_visible` thì nhãn cuối là `not_visible`.
- Độ tin cậy cuối < ngưỡng (khởi điểm 0.5) → `unknown`.
- Train: `yolo26n-cls` fine-tune, ảnh 224, dữ liệu dạng thư mục theo lớp. Augmentation phải có: đổi độ sáng/tương phản, mờ, giảm độ phân giải (mô phỏng người đứng xa).

### 7.4 Đếm và chọn peak

Định nghĩa chính xác, để test được:

- `c(t)` = số người hợp lệ (mục 7.1) tại mẫu thời gian t.
- Bước 1 — lọc trung vị theo thời gian với cửa sổ `median_window_s` = 1.0 s → `c̃(t)`. Loại gai 1–2 frame (phát hiện giả) và hụt 1–2 frame (bỏ sót).
- Bước 2 — **peak = số k lớn nhất sao cho `c̃(t) ≥ k` liên tục trong ít nhất `min_hold_s` = 2.0 s**.
- Khoảng trống giữa hai mẫu liên tiếp > `max_gap_s` = 1.0 s (mất frame, mất kết nối) thì cắt đoạn tại đó.
- `peak_time` = thời điểm bắt đầu của đoạn dài nhất đạt mức k (bằng nhau thì lấy đoạn sớm nhất). `peak_hold_s` = độ dài đoạn đó.
- `snapshot_time` = frame trong đoạn peak có số người thô đúng bằng k và gần tâm đoạn nhất. Danh sách `people` trong JSON lấy tại frame này. Không tìm được frame như vậy (hiếm) → lấy frame gần nhất, chọn k track tồn tại lâu nhất, ghi cảnh báo `snapshot_count_mismatch`.
- Giữ lại 2 giây cuối của cửa sổ trước làm ngữ cảnh, để đoạn peak vắt qua ranh giới cửa sổ không bị bỏ sót.
- Peak là số người **đồng thời**, không phải số ID khác nhau trong cửa sổ. Một người ra và một người khác vào thì peak không tăng.

Phụ lục A lưu thuật toán tham chiếu ban đầu. Bản triển khai trong `roomsense/peak.py` cắt đoạn trước khi lọc trung vị nếu có mất kết nối. Với cửa sổ ngắn, chọn đúng đoạn có mẫu đạt mức peak; thời điểm đầu clip có thể chưa có người. Snapshot dự phòng cần có ít nhất k track thật trong cửa sổ. Nếu ngữ cảnh chỉ ra mức k nhưng cửa sổ không có frame đủ người, xét mức khả thi tiếp theo. Bộ test PK-16 đối chiếu thêm với cách tính độc lập bằng cửa sổ 11 mẫu.

Để chọn được snapshot sau khi cửa sổ kết thúc, trong cửa sổ cần lưu cho mỗi mẫu: thời gian, danh sách (track_id, bbox, conf, nhãn tư thế). Với 5 FPS × 300 s × 20 người thì dung lượng không đáng kể.

---

## 8. Đặc tả JSON đầu ra

Một file cho mỗi cửa sổ, tên: `{room_id}_{window_start:%Y%m%dT%H%M%S}.json`. Ghi ra file tạm rồi đổi tên (atomic), để bên đọc không bao giờ gặp file dở dang.

### 8.1 Ví dụ

```json
{
  "schema_version": "1.0.0",
  "generated_at": "2026-11-26T09:05:02+07:00",
  "room_id": "room_01",
  "camera_id": "cam_01",
  "window": {
    "start": "2026-11-26T09:00:00+07:00",
    "end": "2026-11-26T09:05:00+07:00",
    "duration_s": 300,
    "frames_processed": 1498,
    "fps_processed": 5.0
  },
  "occupancy": {
    "peak_count": 3,
    "peak_time": "2026-11-26T09:02:41+07:00",
    "peak_hold_s": 96.4,
    "snapshot_time": "2026-11-26T09:03:29+07:00",
    "mean_count": 2.4,
    "min_count": 2,
    "method": "max_stable_count",
    "params": {
      "median_window_s": 1.0,
      "min_hold_s": 2.0,
      "min_track_age_s": 1.0,
      "max_gap_s": 1.0
    }
  },
  "people": [
    {
      "person_id": 1,
      "bbox_xyxy": [412, 188, 655, 702],
      "detection_confidence": 0.93,
      "pose": {
        "label": "sitting",
        "confidence": 0.91,
        "distribution": {"lying": 0.0, "sitting": 0.94, "standing": 0.04, "walking": 0.02, "unknown": 0.0}
      },
      "clothing": {
        "upper": {"label": "short_sleeve", "confidence": 0.88},
        "lower": {"label": "long_pants", "confidence": 0.81},
        "footwear": {"label": "not_visible", "confidence": null}
      }
    },
    {
      "person_id": 2,
      "bbox_xyxy": [901, 240, 1102, 698],
      "detection_confidence": 0.9,
      "pose": {
        "label": "sitting",
        "confidence": 0.86,
        "distribution": {"lying": 0.0, "sitting": 0.81, "standing": 0.11, "walking": 0.08, "unknown": 0.0}
      },
      "clothing": {
        "upper": {"label": "long_sleeve", "confidence": 0.79},
        "lower": {"label": "skirt_dress", "confidence": 0.74},
        "footwear": {"label": "sandals_slippers", "confidence": 0.66}
      }
    },
    {
      "person_id": 5,
      "bbox_xyxy": [1310, 96, 1498, 705],
      "detection_confidence": 0.95,
      "pose": {
        "label": "standing",
        "confidence": 0.83,
        "distribution": {"lying": 0.0, "sitting": 0.0, "standing": 0.62, "walking": 0.38, "unknown": 0.0}
      },
      "clothing": {
        "upper": {"label": "short_sleeve", "confidence": 0.92},
        "lower": {"label": "long_pants", "confidence": 0.9},
        "footwear": {"label": "shoes", "confidence": 0.71}
      }
    }
  ],
  "summary": {
    "pose": {"lying": 0, "sitting": 2, "standing": 1, "walking": 0, "unknown": 0},
    "upper": {"short_sleeve": 2, "long_sleeve": 1, "sleeveless": 0, "unknown": 0, "not_visible": 0},
    "lower": {"long_pants": 2, "shorts": 0, "skirt_dress": 1, "unknown": 0, "not_visible": 0},
    "footwear": {"shoes": 1, "sandals_slippers": 1, "barefoot_socks": 0, "unknown": 0, "not_visible": 1}
  },
  "quality": {
    "status": "ok",
    "warnings": [],
    "frames_dropped_ratio": 0.001
  },
  "models": {
    "pose": "yolo26s-pose",
    "tracker": "bytetrack",
    "upper": "upper-cls-v1",
    "lower": "lower-cls-v1",
    "footwear": "footwear-cls-v1"
  }
}
```

### 8.2 Ý nghĩa các trường chính

| Trường | Ý nghĩa |
|---|---|
| `occupancy.peak_count` | Số người tại peak. Luôn bằng số phần tử của `people` |
| `occupancy.peak_time` | Lúc bắt đầu đoạn peak. `null` khi phòng trống suốt cửa sổ |
| `occupancy.snapshot_time` | Thời điểm lấy danh sách `people` |
| `people[].pose.label` | Tư thế tại `snapshot_time` (đã làm mượt) |
| `people[].pose.distribution` | Tỉ lệ thời gian ở từng tư thế trong cả cửa sổ, tổng = 1 |
| `people[].clothing.*.confidence` | `null` khi và chỉ khi nhãn là `not_visible` |
| `quality.status` | `ok` / `degraded` (mất frame nhiều, camera tối…) / `error` |

### 8.3 Ràng buộc chéo (schema không diễn đạt được, phải test bằng code)

1. `peak_count == len(people)`.
2. Tổng mỗi nhóm trong `summary` == `peak_count`, và khớp với đếm lại từ `people`.
3. `window.start ≤ peak_time ≤ snapshot_time ≤ window.end`.
4. `min_count ≤ mean_count`; `peak_count ≤` giá trị lớn nhất của `c(t)` thô.
5. `person_id` không trùng nhau.
6. `pose.distribution` cộng lại bằng 1 (sai số ± 0.01).
7. `peak_count == 0` ⇔ `people == []` ⇔ `peak_time == null`.

JSON Schema đầy đủ ở Phụ lục B.

---

## 9. Kế hoạch kiểm thử (chi tiết)

### 9.1 Các tầng kiểm thử

| Tầng | Kiểm cái gì | Dữ liệu | Khi nào chạy | Thời gian |
|---|---|---|---|---|
| L0 Tĩnh | Lint, type-check, kiểm tra file cấu hình | — | Mỗi commit | < 30 s |
| L1 Unit | Logic thuần: hình học, luật tư thế, bỏ phiếu, peak, dựng JSON | Dữ liệu tổng hợp viết tay | Mỗi commit | < 1 phút |
| L2 Model | Chất lượng từng model riêng lẻ | Golden set (ảnh/crop có nhãn) | Khi đổi model, hằng đêm | 10–30 phút |
| L3 Tích hợp | Các module ghép với nhau | Clip ngắn 10–30 s | Mỗi pull request | < 10 phút |
| L4 E2E | Video → JSON, so với JSON kỳ vọng | Golden set (clip 1–3 phút) | Hằng đêm, trước release | 30–90 phút |
| L5 Phi chức năng | Hiệu năng, độ bền, chạy dài, chịu lỗi | Clip + stream giả lập | Trước release | Vài giờ đến 72 giờ |
| L6 Hiện trường | Chạy thật, người kiểm tra lấy mẫu | Camera thật | Giai đoạn G7 | 1–2 tuần |

Tầng dưới phải xanh thì mới chạy tầng trên. Lỗi tìm thấy ở tầng trên phải được tái hiện bằng một test ở tầng thấp nhất có thể rồi mới sửa.

### 9.2 Ma trận truy vết yêu cầu → test

| Yêu cầu | Test bao phủ |
|---|---|
| R1 Đếm số người | UT-CNT-*, MT-01…04, IT-01, E2E-01, 06…09, 12, 13, RB-*, FA-01 |
| R2 Tư thế nằm / ngồi / đứng / đi | UT-GEO-*, UT-POSE-*, MT-10…13, IT-02, E2E-02…05, 15 |
| R3 Áo dài tay / cộc tay | UT-CROP-*, UT-VOTE-*, MT-20, IT-03, 04, E2E-10, 11 |
| R4 Quần / váy | MT-21, E2E-10, 16 |
| R5 Giày / dép | MT-22, MT-23, E2E-02, 10 |
| R6 Chọn peak | PK-01…16, IT-05, E2E-06…08, 17 |
| R7 Xuất JSON | UT-JSON-*, JS-01…08, IT-05, 07 |
| R8 Chạy ổn định thời gian thực | PF-01…07, IT-06, RB-08…11 |

### 9.3 Dữ liệu kiểm thử

**a) Golden set video** (cho L3, L4):

- ≥ 60 clip, mỗi clip 1–3 phút, phủ hết bảng kịch bản mục 9.8, mỗi kịch bản ≥ 3 biến thể (khác phòng, khác ánh sáng, khác người).
- Người trong golden set không xuất hiện trong dữ liệu train.
- Mỗi clip có một file nhãn `clip_xxx.gt.json` cùng cấu trúc với JSON đầu ra, cộng thêm nhãn theo từng giây.

**b) Golden set ảnh/crop** (cho L2):

| Bài toán | Đơn vị mẫu độc lập | Số lượng tối thiểu trong test | Lý do |
|---|---|---|---|
| Phát hiện người | Frame (cách nhau ≥ 2 s) | ≥ 1.000 frame, ≥ 3.000 người | |
| Tư thế | (người, thời điểm), cách nhau ≥ 2 s | ≥ 385 mẫu / lớp | Với độ chính xác thật ~90%, 385 mẫu cho khoảng tin cậy 95% rộng ± 3 điểm |
| Áo, quần/váy | (người, bộ đồ) | ≥ 40 tổ hợp / lớp, mỗi tổ hợp quay ở ≥ 3 tư thế/vị trí | Các frame của cùng một người cùng bộ đồ không độc lập với nhau |
| Giày dép | (người, đôi giày/dép) | ≥ 40 tổ hợp / lớp | Như trên |

Lưu ý trung thực về thống kê: với 40 đơn vị độc lập mỗi lớp, khoảng tin cậy 95% quanh mức 90% rộng khoảng ± 9 điểm. Con số trang phục ở giai đoạn đầu vì vậy chỉ mang tính định hướng; bổ sung dần bằng dữ liệu pilot để thu hẹp (100 đơn vị → ± 6 điểm).

**c) Bộ ca khó / ca âm tính:** phòng trống; TV đang chiếu người; poster, ảnh người trên tường; gương; áo khoác vắt ghế; ma-nơ-canh (nếu có); thú cưng; người sau vách kính.

**d) Chuỗi tổng hợp cho peak:** không cần video, chỉ là dãy số người theo thời gian (mục 9.7).

**e) Fixture JSON:** 10–20 file JSON mẫu (hợp lệ và cố ý sai) cho test hợp đồng dữ liệu.

### 9.4 Chỉ số và ngưỡng chấp nhận

Các ngưỡng dưới đây là **đề xuất ban đầu**. Chốt lại sau khi có baseline (G3) và có số đo độ đồng thuận giữa người gán nhãn.

| Hạng mục | Chỉ số | Ngưỡng đề xuất |
|---|---|---|
| Phát hiện người | Precision / Recall tại ngưỡng vận hành | ≥ 0.95 / ≥ 0.95 |
| Đếm theo frame | MAE; tỉ lệ đúng tuyệt đối; tỉ lệ sai ≤ 1 | ≤ 0.2; ≥ 90%; ≥ 99% |
| **Peak theo cửa sổ** | Tỉ lệ cửa sổ đúng tuyệt đối; sai ≤ 1 | ≥ 95%; 100% (phòng ≤ 6 người). Phòng > 10 người: sai số tương đối ≤ 10% |
| Thời điểm peak | `peak_time` rơi vào khoảng peak thật (± 2 s) | ≥ 90% cửa sổ |
| Tracking | Số lần đổi ID / người / 5 phút; IDF1 | ≤ 1; ≥ 0.85 |
| Tư thế | Macro-F1 4 lớp; recall từng lớp | ≥ 0.90; ≥ 0.85 |
| Áo | Macro-F1 (trên ca nhìn thấy) | ≥ 0.88 |
| Quần / váy | Macro-F1 (trên ca nhìn thấy) | ≥ 0.88 |
| Giày / dép | Macro-F1 (trên ca nhìn thấy) | ≥ 0.80 |
| Nhận biết `not_visible` | Accuracy cho từng vùng | ≥ 0.90 |
| Độ tin cậy | ECE (sai số hiệu chuẩn) của từng classifier | ≤ 0.10 |
| JSON | Hợp lệ schema + 7 ràng buộc chéo | 100% |
| Hiệu năng | Xem mục 9.11 | |

### 9.5 Test mức model (L2)

Mỗi test xuất ra: bảng chỉ số, ma trận nhầm lẫn, và 50 ca sai tệ nhất kèm ảnh để phân tích.

| ID | Nội dung | Cách làm | Đạt khi |
|---|---|---|---|
| MT-01 | Phát hiện người, tập test phòng | So bbox dự đoán với nhãn, IoU ≥ 0.5 | P, R ≥ 0.95 |
| MT-02 | So sánh n-pose / s-pose / m-pose | Cùng tập test, cùng ngưỡng; ghi cả tốc độ | Chọn model nhỏ nhất đạt MT-01 và MT-10 |
| MT-03 | Quét ngưỡng `conf` 0.15–0.6 | Vẽ đường P-R, chọn điểm vận hành | Ghi ngưỡng vào cấu hình |
| MT-04 | Lát cắt theo kích thước người | Chia theo chiều cao bbox: < 120 px, 120–250, > 250 | Recall nhóm nhỏ nhất ≥ 0.85; nếu không, tăng `imgsz` lên 960 |
| MT-05 | Chất lượng keypoint | OKS / PCK trên 200 frame có gán keypoint tay | Hông, gối, mắt cá: PCK@0.2 ≥ 0.85 |
| MT-10 | Tư thế 4 lớp tổng thể | So nhãn theo giây | Macro-F1 ≥ 0.90 |
| MT-11 | Tư thế theo góc camera / phòng | Tách chỉ số theo từng camera | Không camera nào < 0.85 |
| MT-12 | Tư thế khi **chân bị che** (ngồi sau bàn) | Lát cắt riêng | Báo cáo tỉ lệ `unknown`; > 15% thì kích hoạt làm v2 |
| MT-13 | Biên đứng ↔ đi | Clip người đứng đung đưa, đi rất chậm, đi về phía camera | Nhầm lẫn đứng↔đi ≤ 10% |
| MT-20 | Classifier áo | Theo crop và theo (người, clip) sau bỏ phiếu | Macro-F1 ≥ 0.88 |
| MT-21 | Classifier quần / váy | Như trên | Macro-F1 ≥ 0.88 |
| MT-22 | Classifier giày / dép | Như trên, chỉ ca nhìn thấy | Macro-F1 ≥ 0.80 |
| MT-23 | Giày dép theo kích thước crop | Chia: < 28 px, 28–48, > 48 | Xác định kích thước tối thiểu dùng được → cập nhật `min_crop_px` |
| MT-24 | Trang phục theo tư thế | Tách chỉ số: đứng / ngồi / nằm | Ghi nhận mức giảm; nằm có thể thấp hơn, phải nêu trong tài liệu |
| MT-25 | Hiệu chuẩn độ tin cậy | Biểu đồ reliability, ECE | ECE ≤ 0.10; nếu không, hiệu chuẩn bằng temperature scaling |
| MT-26 | Baseline zero-shot | Chạy phương án C trên cùng tập test | Chỉ để so sánh, chứng minh phương án A tốt hơn |
| MT-30 | Tương đương sau export | PyTorch so với ONNX / TensorRT / OpenVINO, FP32 và FP16 | Số người giống hệt trên ≥ 99% frame; keypoint lệch trung bình ≤ 2 px; chỉ số giảm ≤ 1 điểm |

### 9.6 Unit test (L1)

Dùng khung xương tổng hợp (toạ độ viết tay) nên chạy tức thì, không cần model.

| ID | Kiểm tra | Kỳ vọng |
|---|---|---|
| UT-GEO-01 | Góc 3 điểm với các ca đã biết | 0°, 90°, 180° đúng tới 1e-6 |
| UT-GEO-02 | `torso_angle` khi người đứng thẳng / nằm ngang | 0° / 90° |
| UT-GEO-03 | Keypoint thiếu (conf thấp) | Trả `None`, không ném lỗi, không chia cho 0 |
| UT-GEO-04 | `torso_len` = 0 (vai trùng hông) | Trả `None` |
| UT-POSE-01 | Khung xương đứng thẳng, đứng yên | `standing` |
| UT-POSE-02 | Khung xương ngồi, gối gập 90° | `sitting` |
| UT-POSE-03 | Khung xương xoay 90° | `lying` |
| UT-POSE-04 | Đứng thẳng, `speed` ngay trên / ngay dưới ngưỡng | `walking` / `standing` |
| UT-POSE-05 | Thiếu vai và hông | `unknown` |
| UT-POSE-06 | Nhãn lật 1 frame rồi quay lại | Nhãn làm mượt không đổi |
| UT-POSE-07 | Nhãn đổi và giữ 1 s | Nhãn làm mượt đổi sau ≤ 0.8 s |
| UT-POSE-08 | Cùng khung xương, thu phóng ×0.5 và ×2 | Nhãn như nhau |
| UT-POSE-09 | Lật gương trái–phải | Nhãn như nhau |
| UT-POSE-10 | Mỗi ngưỡng: giá trị ngay dưới / đúng bằng / ngay trên | Hành vi tại biên đúng như tài liệu |
| UT-CROP-01 | Người sát mép ảnh | Crop bị cắt gọn trong khung, không toạ độ âm |
| UT-CROP-02 | Mắt cá conf thấp | Crop chân = `None`, cờ nhìn thấy = false |
| UT-CROP-03 | Crop nhỏ hơn `min_crop_px` | `not_visible` |
| UT-CROP-04 | Toạ độ keypoint quy đổi từ ảnh 640 về frame gốc | Sai lệch ≤ 1 px |
| UT-VOTE-01 | 3 phiếu A (0.6) và 2 phiếu B (0.95) | Thắng theo tổng trọng số; kết quả đúng như tính tay |
| UT-VOTE-02 | Hoà tổng trọng số | Quy tắc phân xử cố định, kết quả lặp lại được |
| UT-VOTE-03 | Toàn `not_visible` | `not_visible`, confidence `null` |
| UT-VOTE-04 | 1 quan sát nhìn thấy + 9 `not_visible` | Lấy theo quan sát nhìn thấy |
| UT-VOTE-05 | Độ tin cậy cuối dưới ngưỡng | `unknown` |
| UT-CNT-01 | Track tuổi 0.8 s | Chưa được đếm |
| UT-CNT-02 | Track mất dấu 0.6 s / 1.2 s | Vẫn đếm / không đếm |
| UT-CNT-03 | Phát hiện trong `exclusion_zones` | Không đếm |
| UT-CNT-04 | Phát hiện có 3 keypoint tin cậy | Không đếm |
| UT-CNT-05 | Đổi ID: track 3 mất, track 7 xuất hiện cùng chỗ ở frame kế | Số đếm không đổi qua các frame |
| UT-JSON-01 | Dựng JSON từ dữ liệu mẫu | Hợp lệ schema |
| UT-JSON-02 | Thời gian | ISO 8601 có múi giờ |
| UT-JSON-03 | Làm tròn | Confidence 2–3 chữ số thập phân, không có `NaN` hay `Infinity` |
| UT-JSON-04 | Phòng trống | `peak_count` 0, `people` rỗng, `peak_time` null |
| UT-JSON-05 | `summary` | Khớp với đếm lại từ `people` |
| UT-CFG-01 | Cấu hình sai (ngưỡng âm, thiếu trường) | Báo lỗi rõ ràng lúc khởi động, không chạy tiếp |

### 9.7 Test logic peak (PK)

Chuỗi mô tả theo dạng `giá trị×số mẫu`, lấy mẫu 5 Hz (mỗi mẫu 0.2 s), tham số mặc định: trung vị 1.0 s, giữ ≥ 2.0 s, khoảng trống tối đa 1.0 s. Cột kỳ vọng đã được chạy xác nhận bằng code ở Phụ lục A.

| ID | Tình huống | Chuỗi `c(t)` | Kỳ vọng (peak, peak_time, giữ) |
|---|---|---|---|
| PK-01 | Ổn định | 3×300 | 3, 0.0 s, 59.8 s |
| PK-02 | Phòng trống | 0×300 | 0, null, 0 |
| PK-03 | Gai 1 frame (phát hiện giả) | 2×100, 5×1, 2×100 | 2 — gai bị loại |
| PK-04 | Mức cao giữ 1.4 s (chưa đủ) | 3×100, 4×8, 3×100 | 3 |
| PK-05 | Mức cao giữ đúng 2.0 s (biên, có tính) | 3×100, 4×11, 3×100 | 4, 20.0 s, 2.0 s |
| PK-06 | Mức cao giữ 1.8 s (ngay dưới biên) | 3×100, 4×10, 3×100 | 3 |
| PK-07 | Hụt 1 frame (bỏ sót) | 3×50, 2×1, 3×50 | 3, đoạn không bị cắt (giữ 20.0 s) |
| PK-08 | Hụt 2 frame | 3×50, 2×2, 3×50 | 3, đoạn không bị cắt (giữ 20.2 s) |
| PK-09 | Hai đoạn cùng mức đỉnh | 2×50, 4×20, 2×50, 4×40, 2×50 | 4, 24.0 s (đoạn dài hơn), 7.8 s |
| PK-10 | Vào dần rồi ra bớt | 1×50, 2×50, 3×50, 2×50 | 3, 20.0 s, 9.8 s |
| PK-11 | Đỉnh ngắn sát đầu cửa sổ, không có ngữ cảnh | 4×5, 2×295 | 2 |
| PK-12 | Như PK-11 nhưng cửa sổ trước kết thúc bằng 4×10 | ngữ cảnh 4×10, rồi 4×5, 2×295 | 4, 0.0 s (cắt về đầu cửa sổ), 0.8 s |
| PK-13 | Cửa sổ ngắn hơn `min_hold_s` | 3×5 | 3 + cảnh báo `window_shorter_than_min_hold` |
| PK-14 | Bậc thang tăng dần, mỗi mức 1 s | 0×5, 1×5, …, 10×5 | 8, 8.0 s, 2.8 s (mức 9 và 10 chưa giữ đủ 2 s) |
| PK-15 | Mất frame: mức 4 ở 10.0–10.4 s và 12.0–12.4 s, giữa là khoảng trống 1.6 s | xem mô tả | 3 — không nối hai đoạn qua khoảng trống |
| PK-16 | Kiểm tra tính chất, 3.000 chuỗi ngẫu nhiên | Chuỗi liên tục đủ dài cho cả hai ngưỡng | min(c) ≤ peak ≤ max(c); tăng `min_hold_s` thì peak không tăng. Cửa sổ ngắn và đoạn đứt do mất kết nối có quy tắc riêng. |

Bổ sung ở mức bộ đếm (dùng danh sách ID theo frame thay cho dãy số):

| ID | Tình huống | Kỳ vọng |
|---|---|---|
| PK-20 | Tráo người: ID {1, 2} → {1, 3} trong cùng frame | Peak 2, không phải 3 |
| PK-21 | Tracker đổi ID của cùng một người | Peak không đổi |
| PK-22 | Người thứ 3 xuất hiện 1.5 s rồi biến mất | Không tính (chưa đủ tuổi track + thời gian giữ) |
| PK-23 | Snapshot: trong đoạn peak có frame đếm thô lệch ±1 | `people` có đúng `peak_count` phần tử |
| PK-24 | Không có frame nào đếm thô đúng bằng peak | Vẫn xuất đúng số phần tử, có cảnh báo `snapshot_count_mismatch` |

### 9.8 Test tích hợp (L3) và E2E (L4)

**Tích hợp:**

| ID | Ghép những gì | Kịch bản | Đạt khi |
|---|---|---|---|
| IT-01 | Pose + tracker | 3 người đi cắt ngang nhau | Mỗi người ≤ 1 lần đổi ID |
| IT-02 | Tracker + tư thế + làm mượt | Đứng → ngồi → đứng | Chuỗi nhãn đúng thứ tự, không nhấp nháy |
| IT-03 | Keypoint → crop → classifier | Kiểm tra bằng mắt 100 crop + đếm số lần gọi classifier | Crop đúng vùng; mỗi track ≤ 1 lần gọi/giây |
| IT-04 | Classifier → bỏ phiếu theo track | 1 người, clip 60 s | Nhãn cuối ổn định, đúng nhãn |
| IT-05 | Bộ tổng hợp → ghi JSON | 3 cửa sổ liên tiếp | 3 file, không trùng, không hở thời gian, không có file dở dang |
| IT-06 | Nguồn video → pipeline khi mất kết nối | Ngắt RTSP 10 s rồi nối lại | Tự phục hồi; JSON của cửa sổ đó có `quality.status = "degraded"` |
| IT-07 | Tính tất định | Chạy cùng một video 2 lần | Hai JSON giống hệt (trừ `generated_at`) |
| IT-08 | Chế độ offline | File video 3 phút, cửa sổ = cả file | Đúng 1 JSON |

**E2E — video vào, JSON ra, so với nhãn:**

| ID | Kịch bản quay | Kỳ vọng trong JSON |
|---|---|---|
| E2E-01 | Phòng trống 2 phút (có bật/tắt đèn) | `peak_count` = 0 |
| E2E-02 | 1 người ngồi bàn làm việc, chân dưới gầm bàn | 1 người, `sitting`, `footwear` = `not_visible` |
| E2E-03 | 1 người nằm sofa/giường; lặp lại có đắp chăn | `lying`; có chăn → `lower` = `not_visible` |
| E2E-04 | 1 người đi lại liên tục | `walking` chiếm ≥ 80% `distribution` |
| E2E-05 | Đứng 20 s → ngồi 20 s → đứng 20 s | Nhãn tại snapshot đúng; `distribution` lệch nhãn ≤ 0.1 |
| E2E-06 | 3 người vào lần lượt, ở cùng 30 s, 2 người ra | Peak 3; `peak_time` trong khoảng thật ± 2 s |
| E2E-07 | Thêm 1 người ló vào cửa < 2 s rồi đi | Không cộng vào peak |
| E2E-08 | 2 người đi cắt ngang, che nhau hoàn toàn 1–2 s | Peak 2 (không phải 1 hay 3) |
| E2E-09 | Họp 6–10 người quanh bàn, che nhau một phần | Sai lệch peak ≤ 1 |
| E2E-10 | Ma trận trang phục: 3 kiểu áo × 3 kiểu quần/váy × 3 kiểu giày dép, phủ theo cặp (≥ 9 tổ hợp), mỗi tổ hợp ≥ 3 người | Đúng nhãn cả ba trường |
| E2E-11 | Cởi áo khoác dài tay giữa chừng (bên trong cộc tay) | Cửa sổ sau khi cởi: `short_sleeve` |
| E2E-12 | TV chiếu người, poster, gương — đã cấu hình vùng loại trừ | Không đếm thừa |
| E2E-13 | Ngược sáng; phòng tối; bật tắt đèn đột ngột | Peak đúng; nếu quá tối: `quality.status = "degraded"` thay vì số sai |
| E2E-14 | Cùng kịch bản, 3 vị trí camera | Chỉ số từng vị trí đạt ngưỡng; vị trí không đạt ghi vào giới hạn đã biết |
| E2E-15 | Ngồi bệt dưới sàn; ngồi xổm; quỳ; cúi nhặt đồ | Ngồi bệt → `sitting`; còn lại theo đúng tài liệu (`unknown`) và không làm sai số người |
| E2E-16 | Người đứng sát mép khung hình, chỉ thấy nửa trên | Vẫn được đếm; `lower`, `footwear` = `not_visible` |
| E2E-17 | Video dài 8 giờ | Số file JSON = số cửa sổ; thời gian liên tục; không cửa sổ nào thiếu |

**Cách so sánh tự động** (`tools/eval/compare_json.py pred.json gt.json`):

1. So `peak_count` — phải bằng tuyệt đối.
2. Ghép người dự đoán với người trong nhãn bằng thuật toán Hungarian trên IoU của bbox tại snapshot (vì `person_id` là tuỳ ý).
3. Với mỗi cặp đã ghép: so `pose.label`, `upper`, `lower`, `footwear`.
4. Xuất báo cáo từng clip và tổng hợp thành các chỉ số ở mục 9.4.

### 9.9 Test hợp đồng JSON (JS)

| ID | Kiểm tra | Đạt khi |
|---|---|---|
| JS-01 | Mọi file sinh ra trong L3, L4 | 100% hợp lệ schema |
| JS-02 | 7 ràng buộc chéo ở mục 8.3 | 100% |
| JS-03 | Fixture cố ý sai (thiếu trường, sai enum, confidence = 1.2, `people` lệch `peak_count`) | Bộ kiểm tra bắt được hết |
| JS-04 | Nhãn ngoài bộ enum | Không bao giờ xuất hiện |
| JS-05 | Mã hoá | UTF-8, parse được bằng ≥ 2 thư viện khác nhau (Python `json` và parser của bên dùng) |
| JS-06 | Bên dùng JSON đọc thử 10 file mẫu | Parse được, không cần sửa |
| JS-07 | Tương thích ngược | Thêm trường tuỳ chọn → tăng số minor của `schema_version`; fixture phiên bản cũ vẫn hợp lệ theo quy tắc đã viết |
| JS-08 | Ghi file | Không bao giờ quan sát thấy file dở dang trong lúc ghi (test bằng tiến trình đọc song song) |

### 9.10 Test độ bền với nhiễu (RB)

Áp biến đổi lên golden set rồi đo lại. Đạt khi chỉ số chính giảm không quá 5 điểm, và peak vẫn nằm trong ngưỡng mục 9.4.

| ID | Biến đổi |
|---|---|
| RB-01 | Độ sáng ± 40% |
| RB-02 | Nhiễu Gauss (mô phỏng ISO cao khi thiếu sáng) |
| RB-03 | Mờ (lệch nét, bụi ống kính) |
| RB-04 | Nén JPEG / H.264 bitrate thấp |
| RB-05 | Giảm độ phân giải 1080p → 720p → 480p (tìm độ phân giải tối thiểu chấp nhận được) |
| RB-06 | Lệch màu (đèn vàng, đèn huỳnh quang) |
| RB-07 | Che một phần ống kính |
| RB-08 | Mất ngẫu nhiên 30% frame |
| RB-09 | Frame hỏng (xanh lá, xám, nửa hình) |
| RB-10 | Đồng hồ hệ thống nhảy (đồng bộ NTP) giữa cửa sổ |
| RB-11 | Ổ đĩa đầy khi ghi JSON |

Với RB-09 đến RB-11, yêu cầu là không treo, không xuất số sai một cách im lặng: hoặc kết quả đúng, hoặc có `quality.status` khác `ok` kèm cảnh báo.

### 9.11 Test hiệu năng và chạy dài (PF)

Đo trên **đúng phần cứng mục tiêu** (điền vào khi chốt câu hỏi 2 ở mục 1.4).

| ID | Đo | Điều kiện | Ngưỡng đề xuất |
|---|---|---|---|
| PF-01 | FPS xử lý thực tế | 1, 5, 10, 20 người trong khung | ≥ 5 FPS ở mọi mức |
| PF-02 | Độ trễ từng khâu (giải mã, pose, tracker, crop + classifier, tổng hợp) p50 / p95 | 10 người | p95 cả frame ≤ 200 ms |
| PF-03 | Thời gian từ lúc đóng cửa sổ đến khi có file JSON | — | ≤ 5 s |
| PF-04 | RAM / VRAM | Chạy 1 giờ | Trong giới hạn thiết bị, còn dư ≥ 20% |
| PF-05 | Chạy dài 24–72 giờ | Stream lặp | Không crash; RAM tăng < 5%; số file JSON = số cửa sổ |
| PF-06 | Khởi động lại (mất điện giả lập) | Tắt đột ngột giữa cửa sổ | Tự chạy lại; không file hỏng; cửa sổ dở dang được đánh dấu |
| PF-07 | Nhiệt độ và giảm xung thiết bị | Chạy 2 giờ trong vỏ hộp thật | FPS không tụt dưới ngưỡng |

### 9.12 Hồi quy và CI

- Mỗi commit: L0 + L1. Mỗi pull request: thêm L3. Hằng đêm: L2 + L4 trên golden set.
- Lưu chỉ số mỗi lần chạy (CSV hoặc dashboard) kèm hash code, hash model, hash dữ liệu.
- Cổng chặn: bất kỳ chỉ số nào ở mục 9.4 giảm > 1 điểm so với baseline đã duyệt → không cho merge, trừ khi có giải trình được duyệt.
- Mỗi lỗi tìm thấy ở hiện trường → thêm một clip hoặc một chuỗi tổng hợp vào bộ hồi quy trước khi sửa.

**Quy trình phân tích lỗi** (làm sau mỗi lần chạy L2/L4):

1. Gom toàn bộ ca sai.
2. Phân loại nguyên nhân gốc: bỏ sót người / phát hiện giả / keypoint sai / tracker / luật tư thế / classifier / crop sai vùng / **nhãn sai**.
3. Đếm theo nhóm, xử lý nhóm lớn nhất trước.
4. Ca "nhãn sai" phải được sửa trong golden set và ghi lại lịch sử thay đổi.

### 9.13 Nghiệm thu tại hiện trường (FA)

Chạy 1–2 tuần ở chế độ chỉ ghi log (JSON được sinh ra nhưng chưa điều khiển gì).

| ID | Cách kiểm | Đạt khi |
|---|---|---|
| FA-01 | Lấy ngẫu nhiên 100 cửa sổ, phân tầng theo khung giờ; người kiểm tra xem ảnh snapshot và đếm | Peak đúng tuyệt đối ≥ 95%; sai ≤ 1 ở 100% |
| FA-02 | Trên cùng 100 cửa sổ: kiểm tư thế và trang phục từng người | Đạt ngưỡng mục 9.4 (chấp nhận khoảng tin cậy rộng hơn) |
| FA-03 | Tỉ lệ cửa sổ có `quality.status` khác `ok` | ≤ 2% |
| FA-04 | Tỉ lệ `unknown` + `not_visible` theo từng trường | Báo cáo để bên dùng JSON biết; giày dép dự kiến cao |
| FA-05 | Tính liên tục | 0 cửa sổ bị thiếu trong cả đợt |

Việc lưu ảnh snapshot để kiểm tra chỉ bật trong giai đoạn pilot, có thông báo và sự đồng ý của người trong phòng, xoá sau khi nghiệm thu.

### 9.14 Mẫu báo cáo test

| Mục | Nội dung |
|---|---|
| Phiên bản | Commit, hash model (pose / áo / quần-váy / giày-dép), hash dữ liệu, phần cứng |
| Tổng quan | Số test chạy / đạt / trượt theo từng tầng |
| Bảng chỉ số | Mọi dòng của mục 9.4: giá trị, ngưỡng, đạt/trượt, chênh lệch so với lần trước |
| Ma trận nhầm lẫn | Tư thế, áo, quần/váy, giày dép |
| Lát cắt | Theo phòng, ánh sáng, kích thước người, tư thế |
| Phân tích lỗi | Số ca theo nguyên nhân gốc, 10 ca tiêu biểu kèm ảnh |
| Giới hạn đã biết | Ví dụ: camera trần, ngồi xổm, người đắp chăn |
| Kết luận | Đạt / chưa đạt, việc cần làm tiếp |

### 9.15 Tiêu chí hoàn thành

- 100% test L0, L1, PK, JS qua.
- Mọi chỉ số ở mục 9.4 đạt ngưỡng đã chốt, hoặc có văn bản chấp nhận ngoại lệ.
- PF-05 (chạy dài) qua trên phần cứng mục tiêu.
- FA-01 đến FA-05 đạt.
- Tài liệu "giới hạn đã biết" được bên dùng JSON đọc và xác nhận.

---

## 10. Rủi ro và cách giảm thiểu

| Rủi ro | Mức | Giảm thiểu |
|---|---|---|
| Bàn chân quá nhỏ hoặc bị che → giày dép kém | Cao | Camera ≥ 1080p; crop từ frame gốc; trả `not_visible` thay vì đoán; MT-23 xác định kích thước tối thiểu |
| Người ngồi sau bàn, chân bị che → tư thế `unknown` | Cao | Đo riêng (MT-12); chuyển sang classifier v2 |
| Dữ liệu công khai khác xa cảnh trong phòng | Cao | Quay dữ liệu riêng; chia tập theo người và phòng |
| Phát hiện giả từ TV, gương, poster | Trung bình | Vùng loại trừ; yêu cầu ≥ 4 keypoint tin cậy; E2E-12 |
| Người nằm đắp chăn, bị che gần hết | Trung bình | Chấp nhận `not_visible`; cân nhắc model phụ phát hiện đầu/mặt để đếm |
| Camera gắn trần nhìn thẳng xuống | Trung bình | Khuyến nghị gắn góc; nếu bắt buộc thì fine-tune pose và train classifier tư thế |
| Đổi ID làm rối việc bỏ phiếu thuộc tính | Thấp | Peak không phụ thuộc ID; thuộc tính được bỏ phiếu lại sau vài giây |
| Phiên bản thư viện thay đổi hành vi mặc định | Thấp | Ghim phiên bản; truyền tham số tường minh; MT-30 |

---

## 11. Quyền riêng tư và license

- Xử lý ngay trên thiết bị và không gửi video đi. Với tệp video đầu vào, lưu thêm MP4 có khung nhận diện trên máy, trừ khi dùng `--json-only`. Nguồn RTSP chỉ xuất JSON. JSON không chứa ảnh, khuôn mặt hay danh tính.
- `person_id` chỉ có nghĩa trong một cửa sổ, không theo dõi một người qua nhiều ngày.
- Dữ liệu quay để train/test: có văn bản đồng ý của người tham gia, lưu trữ có kiểm soát truy cập.
- Ultralytics YOLO phát hành theo AGPL-3.0; sản phẩm thương mại đóng mã nguồn cần license doanh nghiệp của Ultralytics. Model YOLO-Face-Person-Detector cũng ghi AGPL-3.0.
- Kiểm tra điều khoản của từng bộ dữ liệu công khai trước khi dùng để train model đưa vào sản phẩm.

---

## 12. Cấu trúc dự án đề xuất

```
room-sense/
├── configs/
│   ├── default.yaml
│   ├── cameras/room_01.yaml          # nguồn video, ROI, vùng loại trừ
│   └── tracker/bytetrack_room.yaml
├── src/roomsense/
│   ├── io/            video_source.py, json_writer.py
│   ├── detect/        pose_tracker.py
│   ├── pose/          features.py, rules.py, smoother.py
│   ├── attributes/    crops.py, classifiers.py, voting.py
│   ├── aggregate/     counter.py, peak.py, window.py
│   ├── schema/        output.schema.json, validate.py
│   ├── pipeline.py
│   └── cli.py
├── tests/
│   ├── unit/          test_geometry.py, test_pose_rules.py, test_voting.py,
│   │                  test_counter.py, test_peak.py, test_json_builder.py
│   ├── model/         test_detection.py, test_pose.py, test_attributes.py
│   ├── integration/
│   ├── e2e/
│   ├── perf/
│   └── fixtures/      skeletons/, sequences/, json/
├── tools/
│   ├── annotate/      cắt crop, gán nhãn sơ bộ
│   ├── eval/          compare_json.py, report.py
│   └── export/
├── data/              (quản lý bằng DVC)
└── docs/              yêu cầu, sổ tay gán nhãn, giới hạn đã biết
```

Cấu hình mẫu:

```yaml
room_id: room_01
camera_id: cam_01
source: rtsp://<camera>/stream1
process_fps: 5
window_s: 300
pose_model: {weights: yolo26s-pose.pt, imgsz: 640, conf: 0.35}
tracker: configs/tracker/bytetrack_room.yaml
roi_polygon: [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
exclusion_zones: []
count: {min_track_age_s: 1.0, max_lost_s: 1.0, min_keypoints: 4, kpt_conf: 0.5}
peak:  {median_window_s: 1.0, min_hold_s: 2.0, max_gap_s: 1.0}
attributes: {every_s: 1.0, min_conf: 0.5, min_crop_px: {upper: 48, lower: 48, feet: 28}}
output: {dir: out/}
```

---

## 13. Lộ trình (ước lượng cho 1–2 kỹ sư)

| Tuần | Việc | Giai đoạn |
|---|---|---|
| 1 | Chốt yêu cầu, schema; dựng khung pipeline chạy `video → JSON`; viết unit test peak và JSON | G0, G1 |
| 2 | Quay dữ liệu, gán nhãn, dựng golden set | G2 |
| 3 | Đo baseline; chọn n hay s; tinh chỉnh luật tư thế | G3 |
| 4–5 | Train 3 classifier; lặp phân tích lỗi → bổ sung dữ liệu | G4 |
| 6 | Hoàn thiện bộ tổng hợp; tích hợp; E2E; test độ bền | G5, G6 |
| 7 | Export, tối ưu, test hiệu năng và chạy dài trên phần cứng thật | G6 |
| 8 | Pilot tại hiện trường, nghiệm thu | G7 |

Đây là ước lượng; khâu quay và gán nhãn dữ liệu thường là khâu dễ trễ nhất.

---

## Phụ lục A — Code tham chiếu chọn peak

Đã chạy với toàn bộ ca PK-01 … PK-16 ở mục 9.7.

```python
from statistics import median_low

EPS = 1e-9


def median_filter(ts, cs, win_s):
    half = win_s / 2
    return [median_low([c for tt, c in zip(ts, cs) if abs(tt - t) <= half + EPS]) for t in ts]


def runs_at_level(ts, sm, k, max_gap_s):
    """Các đoạn liên tục có sm >= k; khoảng trống > max_gap_s thì cắt đoạn."""
    runs, start = [], None
    for i, c in enumerate(sm):
        gap = i > 0 and (ts[i] - ts[i - 1]) > max_gap_s + EPS
        if start is not None and (c < k or gap):
            runs.append((start, i - 1))
            start = None
        if c >= k and start is None:
            start = i
    if start is not None:
        runs.append((start, len(sm) - 1))
    return runs


def compute_peak(ts, cs, window_start=None, median_window_s=1.0, min_hold_s=2.0, max_gap_s=1.0):
    """ts: thời gian (giây, tăng dần); cs: số người hợp lệ tại mỗi mẫu.
    Mẫu có t < window_start là ngữ cảnh lấy từ cuối cửa sổ trước."""
    if not ts:
        return dict(peak_count=0, peak_time=None, peak_hold_s=0.0, warnings=["no_samples"])
    if window_start is None:
        window_start = ts[0]
    sm = median_filter(ts, cs, median_window_s)

    if ts[-1] - ts[0] < min_hold_s - EPS:          # cửa sổ quá ngắn
        k = max(c for t, c in zip(ts, sm) if t >= window_start - EPS)
        return dict(peak_count=k, peak_time=None if k == 0 else window_start,
                    peak_hold_s=round(ts[-1] - window_start, 3),
                    warnings=["window_shorter_than_min_hold"])

    for k in range(max(sm), 0, -1):                # thử từ mức cao nhất xuống
        cands = []
        for a, b in runs_at_level(ts, sm, k, max_gap_s):
            if ts[b] < window_start - EPS:
                continue                            # đoạn nằm trọn trong ngữ cảnh
            if ts[b] - ts[a] >= min_hold_s - EPS:
                start = max(ts[a], window_start)
                cands.append((ts[b] - start, -start, start))
        if cands:
            dur, _, start = max(cands)              # dài nhất; bằng nhau thì sớm nhất
            return dict(peak_count=k, peak_time=round(start, 3),
                        peak_hold_s=round(dur, 3), warnings=[])
    return dict(peak_count=0, peak_time=None, peak_hold_s=0.0, warnings=[])
```

---

## Phụ lục B — JSON Schema (draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "RoomOccupancyWindow",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "generated_at", "room_id", "camera_id", "window",
               "occupancy", "people", "summary", "quality", "models"],
  "properties": {
    "schema_version": {"type": "string", "pattern": "^1\\.[0-9]+\\.[0-9]+$"},
    "generated_at": {"$ref": "#/$defs/datetime"},
    "room_id": {"type": "string", "minLength": 1},
    "camera_id": {"type": "string", "minLength": 1},
    "window": {
      "type": "object",
      "additionalProperties": false,
      "required": ["start", "end", "duration_s", "frames_processed", "fps_processed"],
      "properties": {
        "start": {"$ref": "#/$defs/datetime"},
        "end": {"$ref": "#/$defs/datetime"},
        "duration_s": {"type": "number", "exclusiveMinimum": 0},
        "frames_processed": {"type": "integer", "minimum": 0},
        "fps_processed": {"type": "number", "minimum": 0}
      }
    },
    "occupancy": {
      "type": "object",
      "additionalProperties": false,
      "required": ["peak_count", "peak_time", "peak_hold_s", "snapshot_time",
                   "mean_count", "min_count", "method", "params"],
      "properties": {
        "peak_count": {"type": "integer", "minimum": 0},
        "peak_time": {"anyOf": [{"$ref": "#/$defs/datetime"}, {"type": "null"}]},
        "peak_hold_s": {"type": "number", "minimum": 0},
        "snapshot_time": {"anyOf": [{"$ref": "#/$defs/datetime"}, {"type": "null"}]},
        "mean_count": {"type": "number", "minimum": 0},
        "min_count": {"type": "integer", "minimum": 0},
        "method": {"const": "max_stable_count"},
        "params": {
          "type": "object",
          "additionalProperties": false,
          "required": ["median_window_s", "min_hold_s", "min_track_age_s", "max_gap_s"],
          "properties": {
            "median_window_s": {"type": "number", "minimum": 0},
            "min_hold_s": {"type": "number", "minimum": 0},
            "min_track_age_s": {"type": "number", "minimum": 0},
            "max_gap_s": {"type": "number", "minimum": 0}
          }
        }
      }
    },
    "people": {"type": "array", "items": {"$ref": "#/$defs/person"}},
    "summary": {
      "type": "object",
      "additionalProperties": false,
      "required": ["pose", "upper", "lower", "footwear"],
      "properties": {
        "pose": {"$ref": "#/$defs/counts"},
        "upper": {"$ref": "#/$defs/counts"},
        "lower": {"$ref": "#/$defs/counts"},
        "footwear": {"$ref": "#/$defs/counts"}
      }
    },
    "quality": {
      "type": "object",
      "additionalProperties": false,
      "required": ["status", "warnings"],
      "properties": {
        "status": {"enum": ["ok", "degraded", "error"]},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "frames_dropped_ratio": {"$ref": "#/$defs/prob"}
      }
    },
    "models": {"type": "object", "additionalProperties": {"type": "string"}}
  },
  "$defs": {
    "datetime": {
      "type": "string",
      "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\\.[0-9]+)?(Z|[+-][0-9]{2}:[0-9]{2})$"
    },
    "prob": {"type": "number", "minimum": 0, "maximum": 1},
    "counts": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
    "attribute": {
      "type": "object",
      "additionalProperties": false,
      "required": ["label", "confidence"],
      "properties": {"label": {"type": "string"}, "confidence": {}},
      "if": {"properties": {"label": {"const": "not_visible"}}},
      "then": {"properties": {"confidence": {"type": "null"}}},
      "else": {"properties": {"confidence": {"$ref": "#/$defs/prob"}}}
    },
    "person": {
      "type": "object",
      "additionalProperties": false,
      "required": ["person_id", "bbox_xyxy", "detection_confidence", "pose", "clothing"],
      "properties": {
        "person_id": {"type": "integer", "minimum": 0},
        "bbox_xyxy": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 4, "maxItems": 4},
        "detection_confidence": {"$ref": "#/$defs/prob"},
        "pose": {
          "type": "object",
          "additionalProperties": false,
          "required": ["label", "confidence", "distribution"],
          "properties": {
            "label": {"enum": ["lying", "sitting", "standing", "walking", "unknown"]},
            "confidence": {"$ref": "#/$defs/prob"},
            "distribution": {
              "type": "object",
              "additionalProperties": false,
              "required": ["lying", "sitting", "standing", "walking", "unknown"],
              "properties": {
                "lying": {"$ref": "#/$defs/prob"},
                "sitting": {"$ref": "#/$defs/prob"},
                "standing": {"$ref": "#/$defs/prob"},
                "walking": {"$ref": "#/$defs/prob"},
                "unknown": {"$ref": "#/$defs/prob"}
              }
            }
          }
        },
        "clothing": {
          "type": "object",
          "additionalProperties": false,
          "required": ["upper", "lower", "footwear"],
          "properties": {
            "upper": {"allOf": [{"$ref": "#/$defs/attribute"},
              {"properties": {"label": {"enum": ["short_sleeve", "long_sleeve", "sleeveless", "unknown", "not_visible"]}}}]},
            "lower": {"allOf": [{"$ref": "#/$defs/attribute"},
              {"properties": {"label": {"enum": ["long_pants", "shorts", "skirt_dress", "unknown", "not_visible"]}}}]},
            "footwear": {"allOf": [{"$ref": "#/$defs/attribute"},
              {"properties": {"label": {"enum": ["shoes", "sandals_slippers", "barefoot_socks", "unknown", "not_visible"]}}}]}
          }
        }
      }
    }
  }
}
```

---

## Tài liệu tham khảo

- Ultralytics — Pose estimation (YOLO26-pose, bảng model, 17 keypoint): https://docs.ultralytics.com/tasks/pose
- Ultralytics — Track mode (ByteTrack, BoT-SORT và các tracker khác): https://docs.ultralytics.com/modes/track
- Ultralytics — YOLOE / YOLOE-26 (open-vocabulary, text prompt): https://docs.ultralytics.com/models/yoloe
- YOLO-Face-Person-Detector (YOLOv8x, 2 lớp Face/Person): https://huggingface.co/iitolstykh/YOLO-Face-Person-Detector
- PA-100K (HydraPlus-Net): https://arxiv.org/abs/1709.09930
- MSP60K (Pedestrian Attribute Recognition: A New Benchmark Dataset…): https://arxiv.org/abs/2408.09720
- DeepFashion2: https://github.com/switchablenorms/DeepFashion2
- UT Zappos50K: https://vision.cs.utexas.edu/projects/finegrained/utzap50k
