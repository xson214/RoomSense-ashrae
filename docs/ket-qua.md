# Báo cáo chạy thử RoomSense trên ba video

## Cấu hình ngày 27/11/2026

Đã so sánh YOLO26s-pose, YOLO26m-pose và YOLO26l-pose trên 12 khung lấy từ ba clip. Cấu hình mới dùng YOLO26m-pose ở 1600 px, NMS và lọc hộp lồng nhau theo keypoint. Bản L ở cùng kích thước cho nhiều hộp dư hơn trong các khung đông người của clip 2.

Tại giây 6,0 của clip 2, đã đánh dấu thủ công tâm đầu của 14 người và ghép mỗi điểm với tối đa một hộp của pipeline sau tracking. Cấu hình cũ ghép được 13/14, cấu hình mới ghép được 14/14 và không có hộp dư ở khung này. Ba clip chưa có nhãn đầy đủ theo thời gian để tính precision và recall trên toàn clip. Bản xuất clip 1 dùng `configs/videotest1.yaml` để loại vùng tranh tường riêng của camera đó.

### Đối chiếu tư thế

Đã chạy lại toàn bộ ba video với SigLIP 2 bổ sung tín hiệu từ ảnh cho bộ phân loại tư thế dựa trên khớp. Hai lần chạy cho cùng thời điểm đối chiếu, số người, tọa độ hộp và nhãn trang phục trong JSON.

| Khung đại diện | Số người | `unknown` trước → sau | Tư thế bản mới |
|---|---:|---:|---|
| Clip 1 · 13,6 giây | 21 | 14 → 3 | 15 ngồi, 2 đứng, 1 đi, 3 chưa rõ |
| Clip 2 · 7,8 giây | 14 | 12 → 0 | 14 ngồi |
| Clip 3 · 15,8 giây | 13 | 9 → 0 | 10 ngồi, 3 đứng |

Đã đối chiếu các tư thế ở khung đại diện của clip 2 và 3 với ảnh gốc và chữ trên video đã xuất. Trong clip 1, hai trong ba trường hợp chưa rõ đã mất dấu ở khung đại diện. Bộ đếm vẫn giữ họ trong thời gian chờ. Trong toàn clip 2, trên 748 lượt một người có hộp ở một khung phân tích, video hiển thị 635 lượt ngồi, 111 lượt chưa rõ và 2 lượt đứng. Ở giây 9,8, người tại bàn bên trái còn bị nhầm thành đứng khi đang ngồi cúi xuống.

### Đối chiếu nhãn trang phục

Hai cấu hình dùng cùng bộ phát hiện người và cùng khung bao. Mẫu kiểm tra gồm 30 người có thể phân biệt kiểu tay áo bằng mắt ở ba khung đại diện. Đối chiếu với nhãn `upper` trong JSON, được tổng hợp từ các lần quan sát người đó trong clip. Nhãn `unknown` và `not_visible` đều tính là chưa nhận đúng khi tay áo nhìn rõ.

| Video và mốc đối chiếu | TinyCLIP | SegFormer + FashionCLIP |
|---|---:|---:|
| Video 1 · 13,6 giây | 6/10 | 6/10 |
| Video 2 · 7,8 giây | 0/12 | 12/12 |
| Video 3 · 15,8 giây | 1/8 | 6/8 |
| **Tổng số nhãn đúng** | **7/30** | **24/30** |

Ở video 1, bản mới vẫn nhầm hai áo ngắn tay và một áo sát nách thành dài tay. Ở video 3, phần trang phục bên dưới của người số 3 và số 5 trong JSON lần lượt được nhận đúng là váy và quần dài. Các tỷ lệ trong bảng chỉ áp dụng cho tay áo ở mẫu đã đối chiếu. Chưa có đánh giá định lượng cho giày dép.

## Baseline ngày 26/11/2026

Ngày 26/11/2026. Đã chạy toàn bộ ba clip bằng YOLO26s-pose ở kích thước đầu vào 640, ByteTrack, luật tư thế v1 và TinyCLIP cho trang phục. Dùng cấu hình mặc định, toàn khung hình, một cửa sổ cho mỗi file. Cả ba dùng định danh mẫu `room_01` và `cam_01`. Mốc 0 giây là đầu từng video. Các tệp thiếu metadata giờ quay nên timestamp trong JSON dùng mốc quy ước 1970-01-01 UTC.

## Kết quả trên video

| Clip, định dạng | Dài | Mẫu đã xử lý | Peak dự đoán | Bắt đầu peak | Giữ | Snapshot | Thời gian xử lý¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [videotest1](../out/videotest1/room_01_19700101T000000.json), H.264, 1920×1080, 30 FPS | 15,73 s | 79 | 10 | 8,2 s | 2,2 s | 10,0 s | 5,71 s |
| [videotest2](../out/videotest2/room_01_19700101T000000.json), H.264, 640×352, 20 FPS | 10,95 s | 55 | 13 | 4,8 s | 2,2 s | 6,0 s | 1,73 s |
| [videotest3](../out/videotest3/room_01_19700101T000000.json), AV1, 3840×2160, 25 FPS | 30,96 s | 155 | 11 | 14,0 s | 3,4 s | 15,6 s | 15,53 s |

¹ Đo thời gian thực để giải mã, lấy mẫu, suy luận, tổng hợp và ghi file sau khi đã nạp hai model. Phần cứng thử là Intel Core i5-11400H, NVIDIA GeForce RTX 3050 Laptop 4 GB. Tổng cộng 289 mẫu trong 22,97 giây, khoảng 12,6 mẫu/giây. Số đo này chỉ bao phủ ba clip ngắn.

**Kiểm tra trực quan tại snapshot.** Ở clip 1, có nhiều học sinh nhìn thấy được ở các bàn phía sau nhưng không có bbox trong kết quả. Có cả cảnh báo `lost_track_at_snapshot` vì bộ đếm giữ track vừa mất dấu. Ở clip 2, bàn che phần chân, cả 13 tư thế là `unknown`, cả 13 trường giày dép là `not_visible`. Clip 3 có 7/11 tư thế `unknown` và 7/11 trường giày dép `not_visible`. Trạng thái `ok` ở clip 2 và 3 phản ánh việc xử lý đủ mẫu theo cấu hình. Những cảnh đông người, người nhỏ ở xa và người ngồi sau bàn vẫn cần bộ nhãn chuẩn để đo sai số.

**Thử kích thước 960** theo phương án MT-04, giữ nguyên các thiết lập khác. Peak dự đoán lần lượt là 14, 12 và 12. Thời gian xử lý lần lượt là 6,27, 2,14 và 16,94 giây. Số đếm đổi theo cả hai chiều. Cấu hình bàn giao vẫn là 640 như plan; việc chọn kích thước triển khai cần recall theo kích thước người trên tập validation riêng.

## Kiểm thử kỹ thuật

| Hạng mục | Kết quả |
|---|---|
| Kiểm tĩnh | Ruff đạt. mypy đạt trên 16 file nguồn của pipeline và công cụ. |
| Unit và tích hợp | 54 test pytest đạt. Gồm hình học, luật tư thế, làm mượt, crop, phiếu, tuổi track, đổi ID, ROI, peak, hợp đồng JSON, ánh xạ người khi đánh giá và mô phỏng nguồn RTSP ngắt rồi kết nối lại. |
| Logic peak | PK-01 đến PK-16 có ca biên đúng 2 giây, khoảng trống và ngữ cảnh vắt qua cửa sổ. PK-16 kiểm 3.000 chuỗi liên tục theo bộ tính độc lập. Có ca tráo người, khách xuất hiện ngắn và chọn snapshot khi số thô lệch. |
| Ghi file | Kiểm schema Draft 2020-12, các ràng buộc chéo và ghi atomic có bên đọc đồng thời. Cả Python và Node.js đọc được cả ba JSON. |
| Chạy lặp trên GPU | Hai lần chạy CLI độc lập cho kết quả giống nhau trên cả ba video sau khi bỏ duy nhất `generated_at`. |
| Chia cửa sổ thật | Chạy lại clip 2 với cửa sổ 4 giây, thu 3 JSON cho các khoảng liên tiếp 0–4, 4–8 và 8–10,95 giây. Số mẫu 20, 20, 15; peak 11, 13, 12. |
| Xuất ONNX | Đã tạo `models/yolo26s-pose.onnx`, FP32, opset 17. So đầu ra phát hiện trước tracking bằng PyTorch CPU và ONNX Runtime CPU với cùng đầu vào 640×640 và ngưỡng 0,35. Cùng số phát hiện ở 289/289 frame, ghép IoU ≥ 0,5 không dư bbox, khoảng cách trung bình 0,000052 px trên 33.051 cặp keypoint đủ tin cậy. |

## Phạm vi nghiệm thu

| Giai đoạn | Trạng thái và bằng chứng còn cần |
|---|---|
| G0 | Có schema, cấu hình và sổ tay gán nhãn. Cần xác nhận từ bên tiêu thụ JSON về hợp đồng và định nghĩa peak. |
| G1, G5 | Pipeline và bộ tổng hợp đã chạy trên video thật. Đã kiểm thử mất mẫu và nối lại bằng nguồn mô phỏng. |
| G2, G3 | Đã có công cụ cắt crop, gợi ý nhãn, so sánh bbox và thuộc tính. Ba clip chưa có nhãn người duyệt hoặc chia tập độc lập. Chưa có kappa, precision/recall, MAE, macro-F1, ECE hay độ chính xác peak trên golden set. |
| G4 | Đã có lệnh train cho ba classifier và backend nạp weights đã train. Cần crop train/validation có nhãn được duyệt. Thuộc tính trong báo cáo đến từ TinyCLIP zero-shot. |
| G6, G7 | Đã đo tốc độ trên máy thử và đối chiếu bản xuất ONNX. Kiểm RTSP trên camera thật, mất điện giữa cửa sổ, tải dài 24–72 giờ, pilot 1–2 tuần, đối chiếu 100 cửa sổ và xác nhận của bên dùng vẫn còn mở. |

## Phiên bản dùng để tái lập

| Thành phần | SHA-256 |
|---|---|
| Mã pipeline và cấu hình¹ | `b88e6bcadd0cffa5e1af29d1b4a12f76e23dd25c04a063018fb86cd843a6a327` |
| YOLO26s-pose PyTorch | `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` |
| YOLO26s-pose ONNX | `014046fb93b5a8a4fc312667b54cc13b0acb05554a674ec5048919ccb10ff98f` |
| TinyCLIP safetensors | `9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc` |
| videotest1.mp4 | `8b52cc55c9e8d25a15dfa215f87fe190d195f6d0498f5c0fc61468da3f9e69f8` |
| videotest2.mp4 | `046232123d19d0a7df8d28fe0c3874dcbae6143fd1b23617348e8e5ecede629b` |
| videotest3.mp4 | `d87f48f51d5273718aa14db7c91dc464184b58d573f96a43e92719201e1e5ec2` |

¹ Sắp xếp `roomsense/*.py`, schema và `configs/default.yaml` theo đường dẫn POSIX tương đối. Với mỗi file, nối đường dẫn UTF-8, một byte 0 và SHA-256 nhị phân của nội dung rồi băm toàn bộ chuỗi. Phiên bản thư viện được ghim trong các file requirements. Mã nguồn, đầu vào và trọng số nằm tại máy thử. Hướng dẫn chạy lại nằm trong [README](../README.md).
