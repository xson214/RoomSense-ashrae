# RoomSense — Từ video đến số người, tư thế và trang phục

**Báo cáo kỹ thuật ngày 27/11/2026**, dựa trên cấu hình và các tệp kết quả đã xuất cho ba video thử nghiệm.

RoomSense xác định số người có mặt cùng lúc, tư thế của từng người và các phần trang phục nhìn thấy được. Hệ thống dùng **bốn mô hình đã huấn luyện sẵn**. **Dự án chưa fine-tune mô hình nào trên ba video này.** Các cải thiện đến từ việc chọn mô hình, thay đổi cách cắt ảnh, điều chỉnh ngưỡng và kết hợp nhiều lần quan sát của cùng một người.

## 1. Sơ đồ và vai trò của từng mô hình

```text
Video gốc
  └─ Giải mã và chọn khung hình theo thời gian
       └─ YOLO26m-pose → khung bao người + 17 điểm khớp
            └─ Lọc hộp trùng → ByteTrack nối người giữa các khung → ID theo dõi
                 ├─ Đếm các ID đủ điều kiện → tìm mức đông nhất ổn định
                 ├─ Tư thế → khớp + chuyển động + ảnh người qua SigLIP 2
                 └─ Trang phục → vùng cơ thể qua SegFormer + nhãn qua FashionCLIP
                      ↓
       Ghép các kết quả theo ID và thời gian → video MP4 có khung bao + JSON
```

**Tư thế và trang phục dùng chung khung bao, điểm khớp và ID.** Hai nhánh có thể đưa ra kết quả với mức độ chắc chắn khác nhau. Ví dụ, hệ thống vẫn có thể đếm một học sinh và nhận ra áo dài tay khi bàn che hết chân và giày.

| Thành phần | Nhận đầu vào gì? | Trả về gì cho RoomSense? |
|---|---|---|
| **YOLO26m-pose** | Khung hình của cả phòng | Khung bao, điểm tin cậy phát hiện và 17 điểm khớp cho mỗi người. |
| **SigLIP 2 Base Patch16-224** | Ảnh cắt của một người cùng vùng sát bên và các câu mô tả tư thế | Điểm phù hợp giữa ảnh và các mô tả. RoomSense kết hợp điểm này với hình học và chuyển động để gán tư thế. |
| **SegFormer-B2-Clothes** | Ảnh cắt của từng người | Bản đồ phân vùng cho biết phần nào của ảnh có khả năng là áo, quần, váy, tay, chân hoặc giày. |
| **FashionCLIP** | Ảnh vùng áo hoặc bàn chân và các mô tả trang phục | Điểm phù hợp với các nhãn tay áo hoặc giày dép. |
| **ByteTrack** | Khung bao và điểm phát hiện ở các khung liên tiếp | ID theo dõi để nối các lần quan sát cùng một người. Đây là thuật toán theo dõi, ngoài bốn mô hình trên. |

Tên tệp trọng số, cấu hình bộ theo dõi và cách các thành phần được nạp có trong [cấu hình mặc định](../configs/default.yaml), [cấu hình ByteTrack](../configs/bytetrack.yaml) và [mã điều phối pipeline](../roomsense/pipeline.py).

## 2. Bước 1 — Phát hiện, theo dõi và đếm người

1. **Xử lý ảnh.** RoomSense giải mã video và lấy mẫu theo thời gian. Cấu hình hiện tại phân tích tối đa **5 khung/giây**, tương đương một lần mỗi 0,2 giây trên ba clip thử. Trước khi suy luận, ảnh được đổi kích thước theo `imgsz=1600` và chuẩn hóa cho YOLO. Tần suất này độc lập với tốc độ phát của MP4 xuất ra.
2. **Suy luận.** YOLO tìm người trên toàn khung. Mỗi phát hiện gồm một khung bao, điểm tin cậy và tọa độ các điểm như vai, khuỷu, cổ tay, hông, gối, mắt cá. Ở bước này hệ thống đã biết **người ở đâu**. Để biết **người đang ngồi hay đứng**, RoomSense cần phân tích tiếp ở bước 2.
3. **Loại hộp trùng và gán ID.** Khi một hộp thân trên nằm trong một hộp toàn thân, hệ thống so vị trí các điểm khớp chung trước khi bỏ hộp trùng. Cách này giúp phân biệt hai người ngồi sát nhau. ByteTrack tiếp tục ghép các phát hiện theo thời gian. Ngưỡng phát hiện 0,10 cho phép dùng cả hộp yếu khi nối lại một người đang theo dõi. Ngưỡng mở lượt theo dõi mới là 0,20.
4. **Quyết định có tính vào số người hay chưa.** Một phát hiện phải có ít nhất **4 điểm khớp đạt 0,5**, nằm trong vùng camera được phép đếm và có lịch sử theo dõi đủ **1 giây** để được xác nhận. Người vừa xuất hiện có thể đã có hộp `tmp` trên video. Khi một người đã xác nhận bị khuất ngắn hạn, bộ đếm giữ ID tối đa 1 giây để số người bớt dao động.

**Thay đổi đã thực hiện.** Dự án đã thử các bản YOLO26s, m và l trên 12 khung hình, sau đó chọn bản **m** với kích thước đầu vào 1600 để xử lý người nhỏ ở xa. Riêng clip 1 dùng vùng loại trừ cho bức tranh tường từng bị nhận nhầm là người. Ở giây **6,0** của clip 2, cấu hình cũ ghép được **13/14** người đã đánh dấu bằng tay. Cấu hình mới ghép được **14/14**, không dư hộp ở khung đó. [Mã phát hiện và theo dõi](../roomsense/tracking.py) · [Cấu hình riêng của clip 1](../configs/videotest1.yaml) · [Biên bản đối chiếu](ket-qua.md)

## 3. Bước 2 — Xác định tư thế của từng người

**Vấn đề gặp trong lớp học.** YOLO có thể thấy đầu, vai và tay đủ rõ để phát hiện người. Khi bàn che đầu gối và mắt cá, bộ luật dựa trên khớp lại thiếu dữ liệu để phân biệt ngồi với đứng. Một học sinh cúi viết cũng có thể tạo ra khung bao bè ngang, dễ bị nhầm thành đang nằm.

| Giai đoạn | Hệ thống thực hiện |
|---|---|
| **Xử lý ảnh** | Cắt theo hộp của người đang xét, lấy thêm vùng sát bên để giữ một phần ghế hoặc bàn. Ảnh được giữ tỷ lệ, đệm vào khung 224 × 224 và chuẩn hóa. Nhánh ảnh bỏ qua vùng quá nhỏ hoặc quá ít điểm thân người đáng tin cậy. |
| **Phân tích điểm khớp** | Tính độ nghiêng của trục vai–hông, góc hông–gối–mắt cá và độ chênh cao giữa hông với gối. Chẳng hạn, góc gối dưới 130° là một dấu hiệu ngồi. Khi một bên cơ thể bị che, hệ thống có thể dùng cặp vai–hông của bên còn thấy. |
| **Suy luận bằng SigLIP 2** | Khoảng **0,4 giây/lần cho mỗi ID**, mô hình so ảnh với các câu mô tả người ngồi, đứng, nằm hoặc ở tư thế khác như quỳ và ngồi xổm. Nhờ đó, người ngồi sau bàn vẫn có thể nhận nhãn `sitting` dù thiếu dữ liệu ở chân. |
| **Phân tích chuyển động và chốt nhãn** | Theo dõi vị trí hông qua nhiều khung, chuẩn hóa vận tốc theo chiều dài thân để xét dấu hiệu đi bộ. Kết hợp kết quả ảnh và khớp, rồi dùng lịch sử gần nhất để hạn chế đổi nhãn khi người chỉ cúi xuống trong chốc lát. |

Đầu ra gồm `sitting` (ngồi), `standing` (đứng), `walking` (đi), `lying` (nằm) và `unknown` (chưa rõ). Trong JSON, `pose.label` cho biết tư thế tại khung đại diện. Trường `pose.distribution` cho biết người đó ở mỗi tư thế trong bao nhiêu phần thời gian được theo dõi. [Luật tư thế và lịch sử chuyển động](../roomsense/pose.py) · [Xử lý ảnh và suy luận SigLIP 2](../roomsense/posture_image.py)

## 4. Bước 3 — Nhận diện trang phục

**Thay đổi đã thực hiện.** Bản đầu dùng TinyCLIP để so ảnh cắt với mô tả bằng chữ. Trên clip lớp học, cách này bỏ sót nhiều áo dài tay. Bản hiện tại kết hợp **vị trí vải trên cơ thể** với **hình ảnh trang phục**, theo từng ID khoảng **1 giây/lần**.

Đầu tiên, hệ thống cắt ảnh người từ khung gốc và đổi sang RGB. SegFormer suy luận bản đồ phân vùng. RoomSense đặt các điểm khớp lên bản đồ để lấy đúng vùng cần xét, rồi xử lý riêng ba nhóm sau.

| Nhóm | Bằng chứng và cách gán nhãn | Các nhãn cụ thể |
|---|---|---|
| **Áo** | Xét vải và phần tay lộ ra dọc hai đoạn vai–khuỷu, khuỷu–cổ tay. FashionCLIP đọc thêm ảnh vùng áo có giữ phần quanh cổ tay áo. Hệ thống kết hợp hai kết quả và có thể trả về `unknown` khi chúng mâu thuẫn. | `short_sleeve`, `long_sleeve`, `sleeveless` |
| **Quần hoặc váy** | Đọc trực tiếp bản đồ SegFormer quanh đùi và dưới gối. Vùng váy ở đùi là tín hiệu cho váy. Khi thấy quần ở đùi, hệ thống xét thêm vải hoặc phần chân lộ dưới gối để phân biệt quần dài với quần ngắn. | `long_pants`, `shorts`, `skirt_dress` |
| **Giày dép** | Dùng vị trí gối và mắt cá để cắt vùng bàn chân. Kiểm tra bản đồ phân vùng trước khi đưa vùng đủ rõ vào FashionCLIP. Ví dụ, cạnh bàn gần vị trí mắt cá có thể khiến ảnh cắt không đủ bằng chứng để phân loại. | `shoes`, `sandals_slippers`, `barefoot_socks` |

RoomSense tích lũy các dự đoán theo **từng người và từng nhóm trang phục**. Nhãn nhận nhiều bằng chứng nhất được giữ nếu điểm tổng hợp đạt **0,5**. `unknown` nghĩa là có quan sát nhưng chưa phân biệt được lớp. `not_visible` nghĩa là hệ thống không có vùng nhìn thấy đủ dùng cho nhóm đó, chẳng hạn giày bị bàn che suốt thời gian quan sát. MP4 viết ngắn `not_visible` thành `hidden`. [Mã phân vùng và kết hợp bằng chứng](../roomsense/garments.py) · [Mã phân loại và tổng hợp nhãn](../roomsense/attributes.py)

## 5. Phần nào là xử lý ảnh, phần nào là fine-tuning?

| Khái niệm | Ví dụ trong RoomSense | Trạng thái trên ba video |
|---|---|---|
| **Xử lý ảnh** | Chọn khung hình, cắt quanh một người, đổi kích thước, giữ tỷ lệ, đổi hệ màu, chuẩn hóa điểm ảnh, vẽ khung bao. | Đã thực hiện. |
| **Suy luận bằng mô hình** | YOLO tìm người và khớp, SigLIP 2 đọc tư thế, SegFormer phân vùng, FashionCLIP chấm điểm nhãn trang phục. | Đã thực hiện với trọng số tải sẵn. |
| **Hậu xử lý và điều chỉnh cấu hình** | Lọc hộp trùng, gán ID, đặt ngưỡng xác nhận, tính góc gối, sửa cách cắt ảnh và tổng hợp nhiều lần dự đoán. | Đã thực hiện và đối chiếu trên video thử. |
| **Fine-tuning** | Dùng ví dụ có nhãn để tính sai số và cập nhật trọng số của mô hình đã huấn luyện sẵn. | **Chưa thực hiện trên dữ liệu của dự án.** |

Nếu triển khai fine-tuning, mỗi bài toán cần nhãn khác nhau. Phát hiện người cần khung bao, và cần thêm tọa độ khớp nếu huấn luyện lại phần định vị khớp. Phân loại tư thế cần ảnh người có nhãn tư thế, còn phân biệt đi với đứng có thể dùng chuỗi khung có nhãn. Phân loại trang phục cần ảnh cắt đã gán loại áo, quần/váy hoặc giày dép. Huấn luyện một mô hình phân vùng cần nhãn đến từng điểm ảnh.

Dự án đã có công cụ cắt ảnh để người duyệt nhãn và công cụ huấn luyện **bộ phân loại YOLO riêng cho từng nhóm trang phục**. Đây là đường huấn luyện tùy chọn. Ba video trong báo cáo dùng SegFormer và FashionCLIP cho nhánh trang phục. [Chuẩn bị ảnh cắt](../tools/prepare_crops.py) · [Công cụ huấn luyện](../tools/train_apparel.py) · [Quy ước gán nhãn](gan-nhan.md)

## 6. Đọc kết quả trên video và trong JSON

**MP4** giữ nhịp phát và các khung hình của video gốc, vẽ kết quả phân tích gần nhất lên hình và giữ âm thanh đầu tiên nếu nguồn có âm thanh. Trên mỗi hộp có ID, trạng thái `tmp` hoặc `ok`, tư thế và ba nhãn trang phục theo thứ tự áo, quần/váy, giày dép. `Seen` đếm số hộp đang hiển thị. `Confirmed` đếm số người đang thấy và đã qua thời gian xác nhận.

**JSON** tóm tắt một cửa sổ thời gian. Với ba lần chạy này, mỗi video tạo một JSON. Hệ thống làm mượt số người bằng trung vị trong cửa sổ 1 giây, tìm mức đông nhất duy trì ít nhất 2 giây, rồi chọn khung đại diện. `occupancy.peak_count` là mức đông ổn định đó. `people` liệt kê người tại `snapshot_time`, với hộp, điểm phát hiện, tư thế và trang phục. `person_id` được đánh số lại trong mỗi JSON. Khi đối chiếu với MP4, dùng **mốc thời gian và vị trí hộp**, vì số ID trên video có thể khác số trong JSON.

**Ví dụ đọc một người thực tế.** Ở giây **7,8** của clip lớp học, người số 1 trong JSON có điểm phát hiện **0,860**, tư thế `sitting` với điểm **0,635** và áo `long_sleeve` với điểm **0,963**. Cả quần/váy và giày dép đều là `not_visible`, có điểm `null`. Ví dụ này cho thấy cùng một người có đủ bằng chứng cho tư thế và tay áo dù phần thân dưới bị che. [JSON của clip lớp học](../out/videotest2/room_01_19700101T000000.json) · [Cách chọn khung đại diện](../roomsense/peak.py) · [Cách xuất MP4](../roomsense/annotated.py)

## 7. Kết quả kiểm tra trên ba video

| Video và khung đại diện | Số người trong JSON | Tư thế `unknown` trước → sau khi bổ sung nhận diện từ ảnh | Tư thế bản hiện tại | Nhãn tay áo đúng trước → sau trên mẫu đối chiếu |
|---|---:|---:|---|---:|
| Clip 1 · 13,6 giây · [MP4](../out/videotest1/videotest1_annotated.mp4) · [JSON](../out/videotest1/room_01_19700101T000000.json) | 21 | 14 → 3 | 15 ngồi, 2 đứng, 1 đi, 3 chưa rõ | 6/10 → 6/10 |
| Clip 2 · 7,8 giây · [MP4](../out/videotest2/videotest2_annotated.mp4) · [JSON](../out/videotest2/room_01_19700101T000000.json) | 14 | 12 → 0 | 14 ngồi | 0/12 → 12/12 |
| Clip 3 · 15,8 giây · [MP4](../out/videotest3/videotest3_annotated.mp4) · [JSON](../out/videotest3/room_01_19700101T000000.json) | 13 | 9 → 0 | 10 ngồi, 3 đứng | 1/8 → 6/8 |

Cột tư thế đếm các nhãn còn chưa rõ. Cột tay áo đếm các nhãn khớp với đối chiếu bằng mắt trên **30 trường hợp nhìn rõ tay áo**. Tổng số tay áo đúng tăng từ **7/30 lên 24/30** sau khi chuyển từ TinyCLIP sang SegFormer kết hợp FashionCLIP. Riêng clip 1 vẫn chỉ đúng 6/10. Độ chính xác của giày dép và độ chính xác trên toàn bộ các khung hình chưa được đo bằng một tập nhãn độc lập.

Ở khung đại diện của clip 2 và clip 3, kết quả tư thế trong bảng khớp với hình gốc. Ở giây **9,8** của clip 2, một học sinh ngồi cúi xuống vẫn bị gán là đứng. Trong clip 1, hai trong ba trường hợp `unknown` tại khung đại diện là người vừa mất dấu nhưng vẫn còn trong thời gian chờ của bộ đếm. Đây là hai nguyên nhân khác nhau có thể gặp khi xem MP4 và đọc JSON. [Chi tiết đối chiếu và giới hạn đánh giá](ket-qua.md)

## 8. Chạy lại để đối chiếu

Để **xem** kết quả đã có, mở các liên kết MP4 và JSON trong bảng trên. Để **chạy lại** trên máy đã cài môi trường và trọng số, dùng PowerShell tại thư mục gốc của dự án. Các lệnh dưới đây ghi vào thư mục kết quả riêng `out/doi-chieu`. Clip 1 dùng cấu hình loại vùng tranh tường của chính camera đó.

```powershell
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest1.mp4 --config configs/videotest1.yaml --out out/doi-chieu
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest2.mp4 --config configs/default.yaml --out out/doi-chieu
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest3.mp4 --config configs/default.yaml --out out/doi-chieu
```
