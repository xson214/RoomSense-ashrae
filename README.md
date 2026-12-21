# RoomSense-ashrae

RoomSense phân tích video phòng để đếm người, nhận diện tư thế và trang phục. Dự án xuất MP4 có khung bao và JSON nhận diện. Giao diện Streamlit dùng JSON và thông số môi trường để tính nhiệt độ phòng mục tiêu và đề xuất mức cài điều hòa thử nghiệm.

## Pipeline

1. **Video → JSON và MP4.** PyAV/FFmpeg lấy mẫu video. YOLO26m-pose phát hiện người và điểm khớp. ByteTrack duy trì ID để đếm người và chọn khung đại diện. SigLIP 2 kết hợp hình ảnh với điểm khớp và chuyển động để xác định tư thế. SegFormer và FashionCLIP hỗ trợ nhận diện trang phục.
2. **JSON → nhiệt độ phòng mục tiêu.** RoomSense quy đổi tư thế thành Met và trang phục thành Clo rồi lấy trung bình tại khung đại diện. PMVNet dùng trọng số `pmv_model.pt` của bộ ASHRAE v4 để dự đoán PMV trên lưới nhiệt độ cách nhau 0,5°C. Hệ thống chọn mức có PMV gần 0 nhất.
3. **Mục tiêu PMV → mức cài điều hòa.** Mô hình `ac_mpc30m_full.pt` dùng mục tiêu PMV, số đo trong phòng và ngoài trời, giờ đo và mã hiện diện. Giao diện hiển thị mức cài để người vận hành thử nghiệm trong khoảng 18–28°C ở mốc 30 phút.

[Báo cáo chi tiết từng bước](docs/bao-cao-pipeline-roomsense.md) · [Kết quả kiểm thử video](docs/ket-qua.md)

## Bắt đầu trên Windows

Cài Python 3.12, chọn kèm Tcl/Tk nếu dùng giao diện nhận diện trên Windows. Lần chạy đầu cần Internet để cài thư viện và tải mô hình thị giác.

```powershell
git clone https://github.com/xson214/RoomSense-ashrae.git
cd RoomSense-ashrae
```

| Nhu cầu | Cách chạy |
|---|---|
| Nhận diện video, lấy MP4 và JSON | Nhấp đúp `RoomSense.bat`. |
| Thử nhiệt độ mục tiêu PMV và mức cài MPC | Đặt tệp mô hình theo hướng dẫn bên dưới rồi nhấp đúp `RoomSense-PMV.bat`. |
| Xử lý hàng loạt hoặc dùng nguồn RTSP | Chạy `python -m roomsense` trong môi trường dự án theo các ví dụ bên dưới. |

## Giao diện nhận diện trên Windows

Nhấp đúp **RoomSense.bat**, chọn video rồi bấm **Phân tích video**. Ứng dụng hiển thị khung hình đại diện với hộp nhận diện, số người tại peak và bảng tư thế, trang phục. Bấm **Mở video đã đánh dấu** để phát MP4 hoặc **Mở thư mục kết quả** để lấy cả JSON và MP4.

Có thể chạy `.\RoomSense.bat --check` để chuẩn bị và kiểm tra cài đặt. Nếu đặt các file MP4 vào thư mục `video_test`, chúng cũng xuất hiện ở thanh bên. Mỗi lượt phân tích từ giao diện có thư mục riêng trong `out/studio`.

RoomSense đọc video phòng, tìm số người đồng thời lớn nhất giữ ổn định và xuất một JSON cho mỗi cửa sổ. Mỗi người tại snapshot có khung bao, tư thế, phân bố tư thế trong cửa sổ và ba thuộc tính trang phục. Với mỗi video đầu vào, RoomSense cũng lưu một MP4 gồm toàn bộ khung hình và luồng âm thanh đầu tiên nếu có. Mọi xử lý diễn ra trên máy.

## Chạy bằng dòng lệnh

Từ thư mục dự án trong PowerShell, dùng môi trường và trọng số đã chuẩn bị. Các ví dụ bên dưới giả định video đã được đặt trong `video_test/`.

```powershell
.\.venv\Scripts\python -s -m roomsense video_test
.\.venv\Scripts\python -s -m roomsense video_test/videotest1.mp4 --config configs/videotest1.yaml
```

Lệnh thứ hai tái tạo bản xuất riêng cho clip 1 với vùng loại trừ trên bức tranh tường từng bị nhận nhầm. Tọa độ vùng này dành cho góc quay 1920×1080 của clip 1.

Kết quả nằm trong `out/<tên clip>/`, gồm `<tên clip>_annotated.mp4` và các tệp JSON. Chạy lại cùng nguồn, cùng mốc đầu và cùng thư mục sẽ thay các tệp kết quả tương ứng. Dùng `--out` riêng cho các lần thử cấu hình khác nhau. Thêm `--json-only` nếu chỉ cần xuất JSON.

```powershell
.\.venv\Scripts\python -s -m roomsense video_test/videotest2.mp4 --window-s 5 --out out_5s
.\.venv\Scripts\python -s -m roomsense video_test/videotest1.mp4 --start 2026-11-26T09:00:00+07:00
.\.venv\Scripts\python -s -m roomsense "rtsp://camera/stream1" --config configs/default.yaml
```

Lệnh thứ hai minh họa cách cung cấp giờ quay thực. Tệp thiếu metadata giờ quay dùng mốc quy ước **1970-01-01 00:00:00 UTC**. Trừ `window.start` của cửa sổ đầu khỏi `snapshot_time` để tìm vị trí phát trong clip. `generated_at` là giờ tạo JSON. Nguồn RTSP chỉ xuất JSON, dùng đồng hồ đơn điệu để chia cửa sổ, mặc định 300 giây, và thử kết nối lại sau khi luồng bị ngắt. Dừng bằng Ctrl+C để ghi cửa sổ cuối.

## Thử nhiệt độ phòng từ video bằng Streamlit

### Chuẩn bị tệp mô hình

Trình khởi chạy tự chuẩn bị mô hình thị giác. Các trọng số nhiệt và bộ chuẩn hóa cần được chép từ bộ PMV–MPC đã huấn luyện vào đúng vị trí. Dùng các cặp trọng số và bộ chuẩn hóa đi cùng nhau.

```text
artifacts_pmv/
├── pmv/
│   ├── metadata.json               # Siêu dữ liệu có sẵn trong repo
│   ├── pmv_model.pt                # Trọng số cần cho PMV
│   └── preprocessor.joblib         # Bộ tiền xử lý PMV
├── ac_mpc30m_full.pt               # Trọng số cần cho nhánh MPC tùy chọn
└── scaler_mpc30m_full.pkl          # Bộ chuẩn hóa MPC
```

[Hướng dẫn tệp mô hình và phiên bản bộ chuẩn hóa](artifacts_pmv/README_PMV_MPC.md)

### Khởi chạy

Nhấp đúp **RoomSense-PMV.bat** để mở giao diện trong trình duyệt. Dùng `.\RoomSense-PMV.bat --check` để kiểm tra thư viện, bộ tệp PMV và sự hiện diện của mô hình thị giác. Nếu dùng MPC, kiểm tra hai tệp MPC theo sơ đồ trên. Nhấn **Ctrl+C** trong cửa sổ lệnh để dừng.

Nếu muốn chạy trực tiếp bằng PowerShell, dùng các lệnh sau từ thư mục gốc.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -s -m pip install -r requirements.txt -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -s -m tools.fetch_models
.\.venv\Scripts\python.exe -s -m streamlit run streamlit_app.py
```

### Phân tích và lưu kết quả

Mở `http://127.0.0.1:8501`. Tải video MP4, MOV, MKV, AVI hoặc WEBM lên rồi bấm **Phân tích video**. Nếu đã đặt clip vào `video_test/`, có thể chọn trực tiếp từ danh sách. Một lần chạy tạo video có khung bao và JSON nhận diện tại `out/thermal/<mã lượt chạy>/`. Ứng dụng lấy những người ở khung đại diện trong JSON, ước lượng **Met** từ tư thế và **Clo** từ áo, quần/váy, giày dép. Mỗi người có trọng số như nhau khi lấy trung bình cho cả phòng.

Met tham chiếu lần lượt là 0,8 khi nằm nghỉ, 1,0 khi ngồi yên, 1,2 khi đứng thư giãn và 1,7 khi đi lại nhẹ. Bảng Clo là quy ước thử nghiệm dựa trên các nhóm trang phục nhận diện được. Khi thiếu nhãn, ứng dụng hiển thị giả định đã dùng cho từng người. Nhãn tư thế chưa rõ dùng 1,2 met. Áo, quần và giày chưa rõ lần lượt dùng mức của áo ngắn tay, quần dài và giày. Có thể nhập Met/Clo thủ công khi biết hoạt động thực tế hoặc người mặc nhiều lớp. [ASHRAE Handbook, Thermal Comfort](https://handbook.ashrae.org/handbooks/F25/IP/F25_Ch09/F25_Ch09_ip.aspx)

PMV dùng thêm khí hậu, mùa, kiểu làm mát, độ ẩm trong phòng và tốc độ gió. Giao diện nạp sẵn ví dụ Aw, Summer, Air Conditioned, 60% RH và 0,15 m/s. Mạng PMV quét các mức nhiệt cách nhau 0,5°C trong phạm vi dữ liệu hỗ trợ và chọn mức có PMV gần 0 nhất. **Nhiệt độ phòng mục tiêu** là kết quả chính. Sau khi phân tích video một lần, chỉnh các thông số PMV để tính lại ngay.

**Mức cài điều hòa (MPC)** hiện cạnh nhiệt độ phòng mục tiêu. Trong mục **Mức cài điều hòa thử nghiệm**, nhập nhiệt độ phòng hiện tại, nhiệt độ và độ ẩm ngoài trời, rồi chọn mã hiện diện 0–3 theo log huấn luyện. MPC dùng lại độ ẩm phòng và nhiệt độ mục tiêu từ PMV. Có thể để trống giờ đo để dùng giờ Việt Nam hiện tại, hoặc bấm **Dùng thông số MPC mẫu** để thử với bộ số đo có sẵn. Khi đủ dữ liệu, ứng dụng hiển thị mức cài và ghi đầu vào, trạng thái, cảnh báo ngoại suy nếu có trong phần `mpc` của JSON tải xuống. Mức cài phục vụ thử nghiệm ở mốc 30 phút. [README của bộ PMV + MPC](artifacts_pmv/README_PMV_MPC.md)

| Đầu ra | Nội dung |
|---|---|
| MP4 có chú thích | Khung bao, ID theo dõi, tư thế và nhãn trang phục. |
| `roomsense.json` | Số người, khung đại diện, thông tin từng người và cảnh báo chất lượng nhận diện. |
| `roomsense-pmv.json` | Met/Clo, điều kiện phòng, `pmv.target_room_temperature_c` và `mpc.experimental_ac_setpoint_c` khi đủ đầu vào MPC. |

## Lưu kết quả vào PostgreSQL

Đặt `ROOMSENSE_DATABASE_URL` để lưu kết quả từ CLI, giao diện Windows và Streamlit vào bảng `roomsense.analysis_results`. Mỗi hàng tương ứng với một cửa sổ phân tích. Hai cột `recognition` và `thermal_result` lưu báo cáo đầy đủ bằng JSONB.

Khi đã phân tích video, Streamlit lưu cả thông số đang hiển thị và kết quả hiện có vào cùng hàng. Mỗi lần đổi thông số sẽ cập nhật hàng đó. Các ô đã nhập được lưu cả khi PMV hoặc MPC chưa tính được. Giá trị chưa nhập và kết quả chưa có xuất hiện dưới dạng `NULL` khi truy vấn. MP4 và các tệp JSON vẫn được xuất như trước. Khi PostgreSQL gặp lỗi, Streamlit hiện cảnh báo, còn CLI và giao diện Windows ghi cảnh báo vào luồng lỗi hoặc nhật ký chạy.

| View PostgreSQL | Dữ liệu truy vấn |
|---|---|
| `roomsense.dashboard_results` | Nguồn video, phòng, camera, số người, mốc lấy tư thế, cảnh báo nhận diện, khí hậu, mùa, kiểu làm mát, độ ẩm và vận tốc gió trong phòng, Met/Clo và nguồn của chúng, nhiệt độ phòng hiện tại, nhiệt độ và độ ẩm ngoài trời, mã hiện diện, giờ đo, khoảng nhiệt trung tính, kết quả và cảnh báo PMV–MPC. |
| `roomsense.dashboard_people` | ID người theo từng lượt, tư thế, áo, quần/váy, giày dép, Met, Clo và các giả định đã dùng. Ghép hai view bằng `analysis_id`. |

`measurement_time_vn` là giờ người dùng nhập. `mpc_hour_vn` là giờ Việt Nam dùng khi gọi mô hình MPC, lưu dưới dạng giờ thập phân. Ví dụ, 15:30 tương ứng với 15,5. Với bản ghi cũ, các view đọc thông số đã có trong JSONB.

### PostgreSQL cục bộ với Docker

Sau khi tạo môi trường Python theo hướng dẫn phía trên, mở Docker Desktop rồi chạy trong PowerShell ở thư mục dự án. Đặt mật khẩu khi tạo cơ sở dữ liệu lần đầu và dùng lại mật khẩu đó khi khởi động với volume đã có.

```powershell
$roomsensePassword = Read-Host 'Mật khẩu PostgreSQL cục bộ' -AsSecureString
$env:ROOMSENSE_DB_PASSWORD = [System.Net.NetworkCredential]::new('', $roomsensePassword).Password
$roomsensePasswordUri = [Uri]::EscapeDataString($env:ROOMSENSE_DB_PASSWORD)
$env:ROOMSENSE_DATABASE_URL = "postgresql://roomsense:$($roomsensePasswordUri)@127.0.0.1:5432/roomsense"
docker compose up -d --wait postgres
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m roomsense.database init
.\RoomSense-PMV.bat
```

Với máy chủ PostgreSQL có sẵn, cài thư viện bằng lệnh `pip install` như trên rồi đặt `ROOMSENSE_DATABASE_URL` trỏ tới database dành cho RoomSense. Chạy `.\.venv\Scripts\python.exe -m roomsense.database init` bằng tài khoản có quyền tạo lược đồ. Nếu đã dùng phiên bản trước, chạy lại cùng lệnh để thêm hai view trên dữ liệu hiện có. Nếu tài khoản chạy ứng dụng tách riêng, cấp quyền `USAGE` trên lược đồ và `SELECT`, `INSERT`, `UPDATE` trên bảng. Cấp quyền `SELECT` trên các view cho tài khoản cần truy vấn. Khởi chạy ứng dụng từ cùng cửa sổ PowerShell để truyền biến kết nối.

### Xem kết quả đã lưu

Mở `psql` với `docker compose exec postgres psql -U roomsense -d roomsense` và chạy truy vấn sau.

```sql
SELECT analysis_id, source_name, peak_count, room_temperature_c, room_humidity_pct,
       outdoor_temperature_c, outdoor_humidity_pct, met, clo, predicted_pmv,
       target_room_temperature_c, experimental_ac_setpoint_c, mpc_status
FROM roomsense.dashboard_results
ORDER BY generated_at DESC
LIMIT 20;
```

Thay `<analysis_id>` bằng mã từ truy vấn trên để xem thông số từng người.

```sql
SELECT person_id, pose, upper_garment, lower_garment, footwear, met, clo, assumptions
FROM roomsense.dashboard_people
WHERE analysis_id = '<analysis_id>'
ORDER BY person_id;
```

Theo mặc định, RoomSense chỉ ghi tệp. Để quay lại chế độ này sau khi bật PostgreSQL, chạy `Remove-Item Env:ROOMSENSE_DATABASE_URL` rồi khởi động lại ứng dụng.

## Môi trường phát triển

Môi trường đã chạy dùng Python 3.12.7, PyTorch 2.6.0 với CUDA 12.4 và torchvision 0.21.0. Trên máy mới, tạo venv rồi cài bộ PyTorch phù hợp với CPU hoặc GPU trước khi cài các gói còn lại.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m tools.fetch_models
.\.venv\Scripts\python -m roomsense video_test --device auto
```

Chạy các lệnh từ thư mục chứa `configs` và `models`. Công cụ tải kiểm SHA-256 của từng tệp. Một khi đã có đủ trọng số, luồng suy luận chạy offline. Cấu hình mặc định dùng YOLO26m-pose với `imgsz: 1600` để phát hiện người ở xa. RoomSense lọc các hộp lồng nhau có keypoint thân trên trùng nhau trước khi cấp ID. ByteTrack nhận phát hiện điểm từ 0,10 để nối các track đang có và dùng ngưỡng 0,20 khi mở track mới. [Ultralytics Pose](https://docs.ultralytics.com/tasks/pose/) · [ByteTrack trong Ultralytics](https://docs.ultralytics.com/modes/track/)

SegFormer phân vùng quần áo, tay và chân trong khung của từng người. RoomSense đối chiếu độ phủ tay áo quanh khuỷu với nhãn của FashionCLIP, xét vùng vải quanh đầu gối để phân loại quần/váy và kiểm tra vùng mắt cá trước khi phân loại giày dép. Khi hai nguồn bằng chứng mạnh mâu thuẫn về tay áo, mẫu đó nhận `unknown`. [SegFormer cho trang phục](https://huggingface.co/mattmdjaga/segformer_b2_clothes) · [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip)

Với tư thế, RoomSense kết hợp vị trí các khớp do YOLO xác định với ảnh của từng người và vùng sát bên. Khi chân bị bàn che, SigLIP 2 có thể nhận tư thế ngồi từ thân trên, ghế và bàn. Bộ theo dõi dùng chuyển động của hông qua nhiều khung để phân biệt đứng và đi. Nếu vùng ảnh chỉ còn khuôn mặt hoặc bằng chứng tư thế quá yếu, kết quả có thể là `unknown`. [SigLIP 2 của Google](https://huggingface.co/google/siglip2-base-patch16-224)

## Đọc kết quả

- MP4 giữ nhịp phát gốc. Bảng trên video ghi model, số thứ tự khung hình và tần suất phân tích. `Seen` đếm các hộp đang hiển thị và `Confirmed` đếm track đang thấy đã đủ tuổi. Cạnh mỗi hộp có ID trong clip, trạng thái `tmp` hoặc `ok`, tư thế và ba nhãn trang phục từ phiếu tích lũy trong cửa sổ. `hidden` cho biết vùng trang phục bị che hoặc crop quá nhỏ. `person_id` được đánh số lại trong mỗi JSON.
- `peak_time` bắt đầu đoạn giữ mức peak, còn `snapshot_time` chỉ frame lấy danh sách người. Bộ đếm chỉ nhận track đủ tuổi, đủ keypoint tin cậy và nằm trong ROI. Cấu hình ROI theo pixel ở độ phân giải **gốc** của từng camera. ROI rỗng bao phủ cả frame.
- Phân bố tư thế được tính theo thời gian track có mặt trong cửa sổ, bao gồm quan sát trước khi đủ tuổi đếm. Khi giữ một track vừa mất dấu, tư thế trong khoảng đó là `unknown`. Điểm tin cậy tổng hợp kết quả từ khớp, ảnh và các quan sát gần nhất.
- Trang phục lấy phiếu theo track trong cửa sổ. Hòa phiếu lấy lớp xuất hiện trước trong taxonomy. Điểm cuối là điểm trung bình các phiếu cho lớp thắng nhân với tỷ trọng phiếu có trọng số của lớp đó. Ngưỡng mặc định là 0,5. Vùng luôn bị che hoặc dưới kích thước crop tối thiểu nhận `not_visible` và confidence `null`.
- `quality.warnings` ghi sự cố quan sát như mất dấu tại snapshot, clip quá ngắn hoặc mất mẫu. Trạng thái `ok` cho biết luồng xử lý không phát hiện các sự cố đó. Độ chính xác đếm và nhận diện cần đối chiếu với nhãn thủ công. Trước khi ghi, RoomSense kiểm tra [lược đồ JSON](roomsense/output.schema.json) và [các ràng buộc dữ liệu](roomsense/output.py).

## Kiểm thử

```powershell
.\.venv\Scripts\python -s -m pytest -q
.\.venv\Scripts\ruff check roomsense tools tests
.\.venv\Scripts\python -s -m mypy roomsense tools
.\.venv\Scripts\python -s -m tools.evaluate <prediction.json> <ground-truth.json>
```

Lệnh đánh giá cần hai JSON cùng camera và cửa sổ. So peak riêng, ghép người bằng Hungarian với IoU ≥ 0,5 tại cùng frame, ghi số bỏ sót và ma trận nhầm lẫn của các cặp ghép được. Ground truth có thể thêm mảng `frames`, mỗi phần tử gồm `time` (ISO 8601) và `people` cùng cấu trúc với danh sách người trong JSON. Khi snapshot hai bên khác nhau, công cụ tìm đúng timestamp trong mảng này. Hai lệnh sau kiểm tra bản xuất ONNX FP32 trên các frame lấy mẫu với cùng kích thước và thiết lập NMS từ cấu hình.

```powershell
.\.venv\Scripts\python -s -m pip install -r requirements-export.txt
.\.venv\Scripts\python -s -m tools.export_pose video_test
```

## Chuẩn bị dữ liệu và huấn luyện

Tách người và phòng giữa train, validation và test trước khi cắt crop. Lệnh sau dành cho bản ghi thu riêng đã được phép lưu crop. Công cụ tạo thư mục mới và `review.csv`, gồm nhãn gợi ý cùng cột cho người duyệt.

```powershell
.\.venv\Scripts\python -s -m tools.prepare_crops recordings/train_01.mp4 data/review/train_01
.\.venv\Scripts\python -s -m tools.train_apparel upper data/upper --base models/yolo26n-cls.pt --device 0
```

Sắp xếp crop đã duyệt vào `data/<group>/{train,val}/<class>/` theo sổ tay. Lặp lại lệnh train cho `lower` và `footwear`. Sau khi đánh giá trên tập validation, thêm ánh xạ `classifier_weights` gồm ba khóa `upper`, `lower`, `footwear` và đường dẫn tới ba `best.pt` trong bản sao cấu hình. Pipeline kiểm tên lớp khi nạp. Báo cáo smoke test và các điều kiện còn thiếu cho nghiệm thu nằm trong [kết quả](docs/ket-qua.md).
