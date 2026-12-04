# RoomSense-ashrae

## Giao diện Windows

Nhấp đúp **RoomSense.bat**, chọn video rồi bấm **Phân tích video**. Ứng dụng hiển thị khung hình đại diện với hộp nhận diện, số người tại peak và bảng tư thế, trang phục. Bấm **Mở video đã đánh dấu** để phát MP4 hoặc **Mở thư mục kết quả** để lấy cả JSON và MP4.

Trên máy mới, cài Python 3.12 có Tcl/Tk rồi chạy file BAT. Lần đầu cần Internet để cài thư viện và tải trọng số đã kiểm SHA-256. Có thể chạy `RoomSense.bat --check` để kiểm tra cài đặt. Bản sao từ GitHub dùng video bạn chọn trên máy. Nếu đặt các file MP4 vào thư mục `video_test`, chúng cũng xuất hiện ở thanh bên. Mỗi lượt phân tích từ giao diện có thư mục riêng trong `out/studio`.

RoomSense đọc video phòng, tìm số người đồng thời lớn nhất giữ ổn định và xuất một JSON cho mỗi cửa sổ. Mỗi người tại snapshot có khung bao, tư thế, phân bố tư thế trong cửa sổ và ba thuộc tính trang phục. Với mỗi video đầu vào, RoomSense cũng lưu một MP4 gồm toàn bộ khung hình và luồng âm thanh đầu tiên nếu có. Mọi xử lý diễn ra trên máy.

## Chạy trên ba clip đã cung cấp

Từ thư mục dự án trong PowerShell, dùng môi trường và trọng số đã chuẩn bị.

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

Nhấp đúp **RoomSense-PMV.bat** để chạy và mở giao diện trong trình duyệt. Lần đầu cần Internet nếu phải cài thư viện hoặc tải trọng số RoomSense. Giữ cửa sổ lệnh mở trong lúc dùng app. Nhấn **Ctrl+C** trong cửa sổ đó để dừng.

Sau khi clone, chép `pmv_model.pt` và `preprocessor.joblib` từ bộ PMV đã được huấn luyện vào `artifacts_pmv/pmv/`. Nếu dùng MPC, chép thêm `ac_mpc30m_full.pt` và `scaler_mpc30m_full.pkl` vào `artifacts_pmv/`. Hãy dùng bộ trọng số và bộ chuẩn hóa đi cùng nhau. [Cấu trúc và hướng dẫn của bộ PMV + MPC](artifacts_pmv/README_PMV_MPC.md)

Nếu muốn chạy trực tiếp bằng PowerShell, dùng các lệnh sau từ thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -s -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -s -m streamlit run streamlit_app.py
```

Mở `http://127.0.0.1:8501`. Chọn `videotest2.mp4` hoặc tải video lên rồi bấm **Phân tích video**. Một lần chạy tạo video có khung bao và JSON nhận diện tại `out/thermal/<mã lượt chạy>/`. Ứng dụng lấy những người ở khung đại diện trong JSON, ước lượng **Met** từ tư thế và **Clo** từ áo, quần/váy, giày dép. Mỗi người có trọng số như nhau khi lấy trung bình cho cả phòng.

Met tham chiếu lần lượt là 0,8 khi nằm nghỉ, 1,0 khi ngồi yên, 1,2 khi đứng thư giãn và 1,7 khi đi lại nhẹ. Bảng Clo là quy ước thử nghiệm dựa trên các nhóm trang phục nhận diện được. Khi thiếu nhãn, ứng dụng hiển thị giả định đã dùng cho từng người. Nhãn tư thế chưa rõ dùng 1,2 met. Áo, quần và giày chưa rõ lần lượt dùng mức của áo ngắn tay, quần dài và giày. Có thể nhập Met/Clo thủ công khi biết hoạt động thực tế hoặc người mặc nhiều lớp. [ASHRAE Handbook, Thermal Comfort](https://handbook.ashrae.org/handbooks/F25/IP/F25_Ch09/F25_Ch09_ip.aspx)

PMV dùng thêm khí hậu, mùa, kiểu làm mát, độ ẩm trong phòng và tốc độ gió. Giao diện nạp sẵn ví dụ Aw, Summer, Air Conditioned, 60% RH và 0,15 m/s. Mạng PMV quét các mức nhiệt cách nhau 0,5°C trong phạm vi dữ liệu hỗ trợ và chọn mức có PMV gần 0 nhất. **Nhiệt độ phòng mục tiêu** là kết quả chính. Sau khi phân tích video một lần, chỉnh các thông số PMV để tính lại ngay.

**Mức cài điều hòa (MPC)** hiện cạnh nhiệt độ phòng mục tiêu. Trong mục **Mức cài điều hòa thử nghiệm**, nhập nhiệt độ phòng hiện tại, nhiệt độ và độ ẩm ngoài trời, rồi chọn mã hiện diện 0–3 theo log huấn luyện. MPC dùng lại độ ẩm phòng và nhiệt độ mục tiêu từ PMV. Có thể để trống giờ đo để dùng giờ Việt Nam hiện tại, hoặc bấm **Dùng thông số MPC mẫu** để thử với bộ số đo có sẵn. Khi đủ dữ liệu, ứng dụng hiển thị mức cài và ghi đầu vào, trạng thái, cảnh báo ngoại suy nếu có trong phần `mpc` của JSON tải xuống. Mức cài phục vụ thử nghiệm ở mốc 30 phút. [README của bộ PMV + MPC](artifacts_pmv/README_PMV_MPC.md)

## Cài lại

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
- `quality.warnings` ghi sự cố quan sát như mất dấu tại snapshot, clip quá ngắn hoặc mất mẫu. Trạng thái `ok` cho biết luồng xử lý không phát hiện các sự cố đó. Độ chính xác đếm và nhận diện cần đối chiếu với nhãn thủ công. JSON được kiểm cả schema lẫn các ràng buộc ở mục 8.3 trước khi ghi.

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
