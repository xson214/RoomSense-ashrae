# RoomSense — Từ video đến nhiệt độ phòng mục tiêu

**Báo cáo kỹ thuật cập nhật ngày 05/12/2026.** RoomSense phân tích video để tạo JSON về số người, tư thế và trang phục. Streamlit dùng JSON để ước lượng mức hoạt động và độ cách nhiệt của quần áo, rồi đưa các mức nhiệt thử vào PMVNet để dự đoán cảm nhận nhiệt. Chương trình chọn mức có điểm PMV gần 0 nhất làm mục tiêu phòng. Khi có đủ thông số vận hành, MPC dùng mục tiêu này để đề xuất mức cài điều hòa thử nghiệm.

## 1. Sơ đồ và vai trò của từng mô hình

```mermaid
flowchart TD
    V["Video"] --> D["PyAV và FFmpeg · Giải mã và lấy mẫu"]
    D --> T["YOLO26m-pose và ByteTrack · Khung bao, điểm khớp và ID"]
    T --> C["Chuỗi số người · Chọn mức đông ổn định"]
    T --> P["Hình học và SigLIP 2 · Tư thế"]
    T --> G["SegFormer và FashionCLIP · Trang phục"]
    C --> J["JSON nhận diện · Danh sách người tại khung đại diện"]
    P --> J
    G --> J
    T --> O["MP4 có chú thích"]
    P --> O
    G --> O
    J --> F["Quy đổi tư thế thành Met và trang phục thành Clo"]
    F --> M["PMVNet nạp pmv_model.pt · Chấm điểm PMV cho từng mức nhiệt"]
    E["Điều kiện phòng trên Streamlit"] --> M
    M --> VPMV["Chọn mức nhiệt có trị tuyệt đối PMV nhỏ nhất"]
    VPMV --> R["Nhiệt độ phòng mục tiêu · JSON nhiệt độ"]
    VPMV --> A["MPC khi đủ dữ liệu · Mức cài điều hòa thử nghiệm"]
    S["Số đo hiện tại, ngoài trời, giờ và mã hiện diện"] --> A
    A --> R
```

**Tư thế và trang phục dùng chung khung bao, điểm khớp và ID.** Hai nhánh có thể đưa ra kết quả với mức độ chắc chắn khác nhau. Ví dụ, hệ thống vẫn có thể đếm một học sinh và nhận ra áo dài tay khi bàn che hết chân và giày.

| Thành phần | Nhận đầu vào gì? | Trả về gì cho RoomSense? |
|---|---|---|
| **YOLO26m-pose** | Khung hình của cả phòng | Khung bao, điểm tin cậy phát hiện và 17 điểm khớp cho mỗi người. |
| **SigLIP 2 Base Patch16-224** | Ảnh cắt của một người cùng vùng sát bên và các câu mô tả tư thế | Điểm phù hợp giữa ảnh và các mô tả. RoomSense kết hợp điểm này với hình học và chuyển động để gán tư thế. |
| **SegFormer-B2-Clothes** | Ảnh cắt của từng người | Bản đồ phân vùng cho biết phần nào của ảnh có khả năng là áo, quần, váy, tay, chân hoặc giày. |
| **FashionCLIP** | Ảnh vùng áo hoặc bàn chân và các mô tả trang phục | Điểm phù hợp với các nhãn tay áo hoặc giày dép. |
| **ByteTrack** | Khung bao và điểm phát hiện ở các khung liên tiếp | ID theo dõi để nối các lần quan sát cùng một người. Đây là thuật toán theo dõi, ngoài bốn mô hình trên. |
| **PMVNet với trọng số `pmv_model.pt`** | Một mức nhiệt độ thử, Met, Clo, độ ẩm, tốc độ gió, khí hậu, mùa và kiểu làm mát | Một điểm PMV dự đoán cho mức nhiệt đó. |
| **InverseThermalMPCNet, MPC full 30 phút** | Nhiệt độ mục tiêu PMV và các thông số vận hành được nhập thêm | Mức cài điều hòa thử nghiệm sau khi làm tròn và giới hạn đầu ra. |

Tên tệp trọng số, cấu hình bộ theo dõi và cách các thành phần được nạp có trong [cấu hình mặc định](../configs/default.yaml), [cấu hình ByteTrack](../configs/bytetrack.yaml) và [mã điều phối pipeline](../roomsense/pipeline.py).

**PMVNet**, **ASHRAE v4** và **`pmv_model.pt`** là ba tên chỉ các thành phần của cùng nhánh dự đoán PMV. `PMVNet` là kiến trúc mạng trong mã PyTorch. **ASHRAE v4** là tên bộ mô hình PMV đã huấn luyện mà dự án sử dụng. `pmv_model.pt` chứa các trọng số đã học của mạng. Giao diện nạp tệp tại `artifacts_pmv/pmv/pmv_model.pt` để chạy bước 12, sau khi đã xử lý JSON nhận diện. [Mã PMVNet và hàm nạp trọng số](../artifacts_pmv/ket_hop_pmv_mpc_ngoai_troi.py) · [Hướng dẫn bộ PMV ASHRAE v4](../artifacts_pmv/README_PMV_MPC.md)

## 2. Chặng A — Từ video đến JSON nhận diện

### Bước 1 — Nhận video, giải mã và lấy mẫu

**Công nghệ.** Streamlit nhận video mẫu hoặc tệp tải lên. Python gọi CLI `roomsense` trong một tiến trình riêng. PyAV dùng FFmpeg để giải mã, còn NumPy biểu diễn khung đã chọn dưới dạng mảng ảnh BGR.

**Cách làm.** Streamlit tạo một thư mục riêng cho lượt chạy. Clip mẫu `videotest1.mp4` dùng cấu hình có vùng loại trừ tranh tường. Các video khác dùng cấu hình mặc định. RoomSense mở luồng hình đầu tiên, đọc mốc trình chiếu của mỗi khung và quy về số giây từ đầu clip. Nếu khung thiếu mốc trình chiếu, chương trình ước tính từ tốc độ khung nguồn. Tần suất lấy mẫu bằng giá trị thấp hơn giữa **5 khung/giây** và FPS trung bình của nguồn. Trên ba clip thử, một khung được đưa vào nhánh nhận diện khoảng mỗi 0,2 giây.

**Đầu ra.** Chuỗi cặp **thời điểm và ảnh BGR** cho bước phát hiện. Luồng xuất MP4 vẫn sử dụng toàn bộ các khung đã giải mã. [Mã giao diện](../streamlit_app.py) · [Giải mã và lấy mẫu](../roomsense/video.py) · [Điều phối](../roomsense/pipeline.py)

### Bước 2 — Phát hiện người và điểm khớp

**Công nghệ.** Ultralytics và PyTorch chạy checkpoint `yolo26m-pose.pt`. OpenCV và NumPy hỗ trợ xử lý hình học ở các bước sau.

**Cách làm.** Ultralytics đổi kích thước và chuẩn hóa khung đầu vào theo `imgsz=1600`, chạy suy luận chỉ cho lớp `person` ở ngưỡng phát hiện **0,10**. Mô hình xác định người ở đâu và trả vị trí các điểm cơ thể như vai, khuỷu, hông, đầu gối, mắt cá.

**Đầu ra.** Mỗi phát hiện có `bbox_xyxy` theo tọa độ ảnh gốc, độ tin cậy của hộp và **17 điểm khớp** có độ tin cậy riêng. [Cấu hình mặc định](../configs/default.yaml) · [Mã phát hiện](../roomsense/tracking.py)

### Bước 3 — Lọc hộp trùng, gán ID và xác nhận số người

**Công nghệ.** Quy tắc hình học trên NumPy, bộ theo dõi ByteTrack và kiểm tra vùng bằng OpenCV.

1. **Lọc hộp trùng.** RoomSense kiểm tra các hộp lồng nhau có phần giao bao phủ ít nhất 75% hộp nhỏ hơn. Hai hộp chỉ được coi là trùng khi có ít nhất bốn điểm thân trên chung đủ tin cậy và quá nửa số điểm chung nằm gần nhau.
2. **Nối phát hiện theo thời gian.** ByteTrack ghép các hộp liên tiếp vào một lượt theo dõi. Ngưỡng mở lượt mới là **0,20**. Các phát hiện từ **0,10** có thể tiếp tục hỗ trợ lượt đang theo dõi.
3. **Xác nhận để đếm.** RoomSense kiểm tra điểm giữa cạnh đáy hộp có thuộc vùng được đếm và ngoài vùng loại trừ hay không. Phát hiện hợp lệ phải có ít nhất **4 điểm khớp đạt 0,5**. Lượt theo dõi cần đủ **1 giây** để được tính vào số người. Lượt đã xác nhận có thời gian chờ tối đa **1 giây** khi vừa mất dấu. Khi ByteTrack đổi ID, RoomSense có thể giữ lịch sử cũ nếu cặp hộp ghép là duy nhất và IoU đạt ít nhất 0,7.

**Đầu ra.** Danh sách người đang thấy kèm ID theo dõi cho bước tư thế và trang phục, cùng danh sách người đã xác nhận để tính số đếm theo thời gian.

**Thay đổi đã thực hiện.** Dự án đã thử các bản YOLO26s, m và l trên 12 khung hình, sau đó chọn bản **m** với kích thước đầu vào 1600 để xử lý người nhỏ ở xa. Riêng clip 1 dùng vùng loại trừ cho bức tranh tường từng bị nhận nhầm là người. Ở giây **6,0** của clip 2, cấu hình cũ ghép được **13/14** người đã đánh dấu bằng tay. Cấu hình mới ghép được **14/14**, không dư hộp ở khung đó. [Mã phát hiện và theo dõi](../roomsense/tracking.py) · [Cấu hình riêng của clip 1](../configs/videotest1.yaml) · [Biên bản đối chiếu](ket-qua.md)

### Bước 4 — Xác định tư thế của từng người

**Vấn đề gặp trong lớp học.** YOLO có thể thấy đầu, vai và tay đủ rõ để phát hiện người. Khi bàn che đầu gối và mắt cá, bộ luật dựa trên khớp lại thiếu dữ liệu để phân biệt ngồi với đứng. Một học sinh cúi viết cũng có thể tạo ra khung bao bè ngang, dễ bị nhầm thành đang nằm.

| Giai đoạn | Hệ thống thực hiện |
|---|---|
| **Xử lý ảnh bằng OpenCV** | Cắt theo hộp của người đang xét, lấy thêm vùng sát bên để giữ một phần ghế hoặc bàn. Ảnh được giữ tỷ lệ, đệm vào khung 224 × 224, đổi sang RGB và chuẩn hóa. Nhánh ảnh bỏ qua vùng quá nhỏ hoặc quá ít điểm thân người đáng tin cậy. |
| **Phân tích điểm khớp** | Tính độ nghiêng của trục vai–hông, góc hông–gối–mắt cá và độ chênh cao giữa hông với gối. Chẳng hạn, góc gối dưới 130° là một dấu hiệu ngồi. Khi một bên cơ thể bị che, hệ thống có thể dùng cặp vai–hông của bên còn thấy. |
| **Suy luận bằng SigLIP 2 qua Transformers và PyTorch** | Khoảng **0,4 giây/lần cho mỗi ID**, mô hình mã hóa ảnh và so với véc-tơ của các câu mô tả người ngồi, đứng, nằm hoặc ở tư thế khác như quỳ và ngồi xổm. Nhờ đó, người ngồi sau bàn vẫn có thể nhận nhãn `sitting` dù thiếu dữ liệu ở chân. |
| **Phân tích chuyển động và chốt nhãn** | Theo dõi vị trí hông qua nhiều khung, chuẩn hóa vận tốc theo chiều dài thân để xét dấu hiệu đi bộ. Kết hợp kết quả ảnh và khớp, rồi dùng lịch sử **1,5 giây**. Sau nhãn đầu tiên, lớp mới cần chiếm ưu thế và duy trì liên tiếp khoảng **0,6 giây** để được chọn. |

Đầu ra gồm `sitting` (ngồi), `standing` (đứng), `walking` (đi), `lying` (nằm) và `unknown` (chưa rõ). Trong JSON, `pose.label` cho biết tư thế tại khung đại diện. Trường `pose.distribution` cho biết người đó ở mỗi tư thế trong bao nhiêu phần thời gian được theo dõi. [Luật tư thế và lịch sử chuyển động](../roomsense/pose.py) · [Xử lý ảnh và suy luận SigLIP 2](../roomsense/posture_image.py)

### Bước 5 — Nhận diện trang phục

**Thay đổi đã thực hiện.** Bản đầu dùng TinyCLIP để so ảnh cắt với mô tả bằng chữ. Trên clip lớp học, cách này bỏ sót nhiều áo dài tay. Bản hiện tại kết hợp **vị trí vải trên cơ thể** với **hình ảnh trang phục**, theo từng ID khoảng **1 giây/lần**.

**Công nghệ và cách làm.** OpenCV và NumPy cắt ảnh người từ khung gốc, đổi sang RGB và hỗ trợ xử lý bản đồ điểm ảnh. Hugging Face Transformers và PyTorch chạy SegFormer để tạo bản đồ phân vùng theo lớp. RoomSense ánh xạ các điểm khớp lên bản đồ để xác định vùng cần xét. Với ảnh áo hoặc bàn chân đủ rõ, FashionCLIP so ảnh cắt với các mô tả trang phục.

| Nhóm | Bằng chứng và cách gán nhãn | Các nhãn cụ thể |
|---|---|---|
| **Áo** | Xét vải và phần tay lộ ra dọc hai đoạn vai–khuỷu, khuỷu–cổ tay. FashionCLIP đọc thêm ảnh vùng áo có giữ phần quanh cổ tay áo. Hệ thống kết hợp hai kết quả và có thể trả về `unknown` khi chúng mâu thuẫn. | `short_sleeve`, `long_sleeve`, `sleeveless` |
| **Quần hoặc váy** | Đọc trực tiếp bản đồ SegFormer quanh đùi và dưới gối. Vùng váy ở đùi là tín hiệu cho váy. Khi thấy quần ở đùi, hệ thống xét thêm vải hoặc phần chân lộ dưới gối để phân biệt quần dài với quần ngắn. | `long_pants`, `shorts`, `skirt_dress` |
| **Giày dép** | Dùng vị trí gối và mắt cá để cắt vùng bàn chân. Kiểm tra bản đồ phân vùng trước khi đưa vùng đủ rõ vào FashionCLIP. Ví dụ, cạnh bàn gần vị trí mắt cá có thể khiến ảnh cắt không đủ bằng chứng để phân loại. | `shoes`, `sandals_slippers`, `barefoot_socks` |

**Đầu ra.** Với mỗi ID và mỗi nhóm, RoomSense tích lũy phiếu có trọng số theo điểm tin cậy trong cửa sổ phân tích. Điểm cuối của lớp thắng bằng điểm trung bình của các phiếu lớp đó nhân tỷ trọng điểm của lớp đó trong tổng phiếu, rồi so với ngưỡng **0,5**. `unknown` nghĩa là có quan sát nhưng chưa phân biệt được lớp. `not_visible` nghĩa là cả cửa sổ thiếu quan sát đủ dùng cho nhóm đó, chẳng hạn giày bị bàn che. MP4 viết ngắn `not_visible` thành `hidden`. [Mã phân vùng và kết hợp bằng chứng](../roomsense/garments.py) · [Mã phân loại và tổng hợp nhãn](../roomsense/attributes.py)

### Bước 6 — Tìm mức đông nhất ổn định và chọn khung đại diện

**Công nghệ.** Thuật toán Python dùng trung vị trượt và tìm các đoạn liên tục trong chuỗi số người đã xác nhận.

1. Lấy số người ở mỗi mẫu và làm mượt bằng trung vị thấp trong cửa sổ **1 giây** quanh mẫu. Khoảng cách giữa hai mẫu lớn hơn **1 giây** tách chuỗi thành các đoạn riêng.
2. Thử mức đếm `k` từ cao xuống thấp. Chọn mức lớn nhất mà số đã làm mượt duy trì từ `k` trở lên trong ít nhất **2 giây**. Nếu có nhiều đoạn đạt cùng mức, ưu tiên đoạn dài hơn, sau đó ưu tiên đoạn sớm hơn.
3. Trong đoạn đã chọn, tìm mẫu gần điểm giữa và ưu tiên mẫu có số đếm thô đúng bằng `k`. Khi cửa sổ ngắn hơn thời gian giữ tối thiểu, phần mềm ghi cảnh báo `window_shorter_than_min_hold`.

**Đầu ra.** `peak_count` là mức đông ổn định, `peak_time` là lúc bắt đầu đoạn giữ mức đó và `snapshot_time` là thời điểm chọn người để lập JSON. [Thuật toán chọn khung đại diện](../roomsense/peak.py)

### Bước 7 — Tạo và kiểm tra JSON nhận diện, xuất MP4 có chú thích

**Công nghệ.** Python tổng hợp dữ liệu và kiểm tra theo JSON Schema Draft 2020‑12. OpenCV vẽ chú thích, còn PyAV/FFmpeg mã hóa MP4 bằng H.264 và giữ luồng âm thanh đầu tiên dưới dạng AAC nếu có.

Mỗi lượt chạy trên Streamlit dùng cả video làm một cửa sổ phân tích và tạo một JSON dưới `out/thermal/<mã lượt chạy>/`. Thư mục con mang tên clip mẫu hoặc tên `video` với tệp tải lên. RoomSense kiểm tra kiểu và trường bắt buộc, số người, ID trùng lặp, thứ tự mốc thời gian, tính hợp lệ của hộp và tổng phân bố tư thế. Sau khi kiểm tra, chương trình ghi JSON UTF‑8 vào tệp tạm rồi thay tệp đích.

| Thành phần JSON | Dữ liệu được ghi |
|---|---|
| `window` | Thời điểm đầu và cuối, thời lượng, số mẫu và tốc độ phân tích thực tế. |
| `occupancy` | Số người ổn định cao nhất, thời điểm bắt đầu, thời gian giữ mức đếm, thời điểm chọn khung và thống kê số người. |
| `people[]` | ID được đánh lại theo từng JSON, hộp và tư thế của người tại khung đại diện. `pose.distribution` là tỷ lệ theo thời lượng, còn `clothing` tổng hợp các phiếu trong cả cửa sổ. |
| `summary`, `quality`, `models` | Thống kê các nhãn, cảnh báo phân tích, cấu hình bộ theo dõi và thông tin trọng số nhận diện. |

Nếu một người vẫn được bộ đếm giữ nhưng vừa mất dấu tại khung đại diện, JSON ghi hộp ở lần thấy gần nhất, tư thế `unknown` với điểm 0 và cảnh báo `lost_track_at_snapshot`. MP4 vẽ các hộp nhìn thấy từ mẫu phân tích gần nhất lên khung hình ở nhịp phát gốc. Khi so với JSON, dùng **mốc thời gian và vị trí hộp** vì ID hiển thị có thể khác `person_id` trong tệp. [Cách dựng JSON](../roomsense/output.py) · [Lược đồ JSON](../roomsense/output.schema.json) · [Cách xuất MP4](../roomsense/annotated.py)

## 3. Chặng B — Từ JSON nhận diện đến nhiệt độ phòng mục tiêu

### Bước 8 — Đọc JSON và chọn dữ liệu cho nhánh nhiệt

**Công nghệ.** Streamlit dùng Python `json` đọc tệp vừa xuất. Hàm `estimate_people()` dùng lại bộ kiểm tra JSON của RoomSense trước khi quy đổi giá trị.

**Cách làm.** Đọc `occupancy` để hiển thị số người và khung đại diện. Với từng phần tử `people[]`, lấy `person_id`, `pose.label` và ba nhãn `clothing.upper.label`, `clothing.lower.label`, `clothing.footwear.label`. Nhánh nhiệt dùng nhãn tư thế tại khung đại diện và nhãn trang phục đã tổng hợp. Các trường confidence và `pose.distribution` được giữ trong JSON nhận diện để tra cứu. Phép tính trung bình ở bước sau dùng trọng số bằng nhau cho mọi người.

**Đầu ra.** Danh sách người để tính Met và Clo. Nếu `people[]` rỗng, giao diện báo chưa có người được xác nhận và để trống nhiệt độ mục tiêu. [Mã quy đổi từ JSON](../roomsense/thermal.py) · [Cách giao diện đọc kết quả](../streamlit_app.py)

### Bước 9 — Quy đổi từng người thành Met và Clo, rồi tính trung bình phòng

**Công nghệ.** Python tra bảng quy ước trong `roomsense/thermal.py` và dùng `statistics.mean` để tổng hợp. Met biểu thị mức hoạt động. Clo biểu thị độ cách nhiệt của trang phục.

| Tư thế trong JSON | Giá trị quy đổi |
|---|---:|
| `lying` · nằm nghỉ | 0,8 met |
| `sitting` · ngồi yên | 1,0 met |
| `standing` · đứng thư giãn | 1,2 met |
| `walking` · đi lại nhẹ | 1,7 met |
| `unknown` | 1,2 met, giá trị thay thế |

Clo được tính bằng **0,10 clo nền + phần áo + phần quần/váy + phần giày dép**. Các số dưới đây là quy ước của bản thử và có thể điều chỉnh qua giá trị Clo nhập tay khi biết người mặc nhiều lớp hoặc mặc chất liệu khác.

| Nhóm trang phục | Phần Clo cộng thêm theo nhãn | Khi nhãn là `unknown` hoặc `not_visible` |
|---|---|---|
| Áo | Sát nách 0,12 · ngắn tay 0,19 · dài tay 0,25 | Dùng áo ngắn tay, cộng 0,19. |
| Quần/váy | Quần ngắn 0,08 · quần dài 0,22 · váy 0,14 | Dùng quần dài, cộng 0,22. |
| Giày dép | Giày 0,06 · sandal/dép 0,02 · chân trần/tất 0,01 | Dùng giày, cộng 0,06. |

**Đầu ra.** Mỗi người có `met`, `clo` và `assumed` ghi phần đã thay thế, đồng thời vẫn giữ các nhãn nhận diện gốc. Phần mềm lấy trung bình Met và Clo của các người tại khung đại diện, làm tròn riêng từng giá trị đến ba chữ số thập phân. [Bảng quy đổi và cách tính](../roomsense/thermal.py)

### Bước 10 — Ghép với điều kiện phòng và kiểm tra phạm vi hỗ trợ

**Công nghệ.** Streamlit lấy các lựa chọn và số đo từ người dùng. Python đối chiếu đầu vào với `artifacts_pmv/pmv/metadata.json`.

| Thông số | Nguồn trong lượt chạy | Điều kiện kiểm tra |
|---|---|---|
| Met và Clo | Trung bình từ video hoặc giá trị người dùng nhập tay | Met từ 0,8 đến 2,0. Clo từ 0,12 đến 1,788. |
| Độ ẩm tương đối trong phòng | Số đo do người dùng nhập. Mặc định thử là 60%. | Từ 29,3% đến 81,8%. |
| Vận tốc gió trong phòng | Số đo do người dùng nhập. Mặc định thử là 0,15 m/s. | Từ 0 đến 1,42 m/s. |
| Khí hậu Köppen, mùa và kiểu làm mát | Người dùng chọn. Mặc định là `Aw`, `Summer`, `Air Conditioned`. | Mùa phải có trong metadata. Cặp khí hậu và kiểu làm mát phải có dữ liệu hỗ trợ. |

**Đầu ra.** Cấu hình gồm bảy đầu vào cố định cho lượt dự đoán. **Nhiệt độ thử** là đầu vào thứ tám do chương trình tạo ở bước 11. Nhiệt độ hiện tại, thời tiết ngoài trời và mã hiện diện chỉ được dùng ở nhánh MPC. [Metadata hỗ trợ của PMV](../artifacts_pmv/pmv/metadata.json) · [Mã ghép đầu vào](../streamlit_app.py)

### Bước 11 — Tạo lưới nhiệt độ có thể thử

**Công nghệ.** Python và NumPy tạo danh sách ứng viên. Pandas tạo bảng đầu vào để chạy tất cả ứng viên trong một lượt suy luận.

1. Lấy khoảng nhiệt độ hỗ trợ của cặp **khí hậu và kiểu làm mát** từ metadata. Làm tròn cận dưới lên và cận trên xuống theo bước **0,5°C**, rồi lấy phần giao với giới hạn **18–32°C**.
2. Tạo dãy nhiệt cách đều 0,5°C. Với `Aw` và `Air Conditioned`, khoảng ghi trong metadata là **24,0–31,6°C**. Lưới sau khi làm tròn có **16 mức từ 24,0 đến 31,5°C**.
3. Tạo một dòng Pandas cho mỗi mức thử. Bảng có năm cột số gồm nhiệt độ thử, độ ẩm, Clo, Met, vận tốc gió và ba cột phân loại gồm khí hậu, mùa, kiểu làm mát. Giữa các dòng, chỉ cột nhiệt độ thử thay đổi.

**Đầu ra.** Bảng ứng viên giữ nguyên thứ tự đặc trưng mà bộ tiền xử lý PMV đã dùng khi huấn luyện. [Cách tạo lưới và DataFrame](../artifacts_pmv/ket_hop_pmv_mpc_ngoai_troi.py)

### Bước 12 — Chuẩn hóa và chạy PMVNet trên từng mức nhiệt

**Công nghệ.** Joblib nạp bộ tiền xử lý scikit-learn **1.7.2** từ `artifacts_pmv/pmv/preprocessor.joblib`. PyTorch nạp trọng số `artifacts_pmv/pmv/pmv_model.pt` để suy luận trên CPU. Cả hai tệp đi cùng `metadata.json` trong thư mục `artifacts_pmv/pmv/`.

1. `ColumnTransformer` chia đầu vào thành hai nhóm. `StandardScaler` chuẩn hóa năm cột số bằng thống kê đã học. `OneHotEncoder` mã hóa ba cột phân loại thành các cột chỉ báo. Mỗi mức nhiệt trở thành **15 đặc trưng**.
2. Chuyển bảng đã biến đổi sang tensor `float32` và đưa vào mạng truyền thẳng **15 → 64 → 32 → 1**. Hai lớp ẩn dùng ReLU. Mạng chạy ở chế độ đánh giá và tắt tính gradient.
3. Đọc một **điểm PMV** cho mỗi hàng. PMV là chỉ số dự đoán cảm nhận nhiệt trung bình. Điểm âm thiên về lạnh, điểm dương thiên về nóng và điểm gần 0 thiên về trung tính.

**Đầu ra.** Một dãy điểm PMV cùng thứ tự với dãy nhiệt độ ứng viên. [Mã nạp và chạy mô hình](../artifacts_pmv/ket_hop_pmv_mpc_ngoai_troi.py) · [Phiên bản thư viện](../requirements-streamlit.txt)

### Bước 13 — Chọn nhiệt độ phòng mục tiêu

**Công nghệ.** NumPy dùng `argmin(abs(pmvs))` để chọn ứng viên có trị tuyệt đối PMV nhỏ nhất. Chương trình lưu nhiệt độ của ứng viên đó vào `target_room_temperature_c`.

**Cách làm.** Dùng điểm PMV trước khi làm tròn để so sánh các ứng viên. Sau khi chọn, ghi lại `predicted_pmv` đã làm tròn đến ba chữ số thập phân. Từ các ứng viên có `|PMV| ≤ 0,5`, lấy hai mốc thấp nhất và cao nhất để báo `neutral_range_c`. Khoảng này phản ánh các mức đã thử trên lưới 0,5°C. Nếu thiếu ứng viên trung tính, khoảng là `null`. Giao diện hiện cảnh báo khi mức được chọn nằm ở biên lưới hoặc khi thiếu ứng viên trung tính.

**Đầu ra chính.** **Nhiệt độ không khí mục tiêu** theo điều kiện đã nhập và Met/Clo đã dùng, cùng điểm PMV, khoảng trung tính và thông tin kiểm tra biên. [Mã chọn nhiệt độ](../artifacts_pmv/ket_hop_pmv_mpc_ngoai_troi.py)

### Bước 14 — Tính mức cài điều hòa bằng MPC khi đủ đầu vào

**Công nghệ.** Joblib/scikit-learn nạp `artifacts_pmv/scaler_mpc30m_full.pkl`. PyTorch chạy `InverseThermalMPCNet` với trọng số `artifacts_pmv/ac_mpc30m_full.pt`.

1. Dùng nhiệt độ mục tiêu từ bước 13, độ ẩm phòng và các đầu vào bổ sung gồm nhiệt độ phòng hiện tại, nhiệt độ và độ ẩm ngoài trời, giờ đo Việt Nam, mã hiện diện **0–3**. Người dùng chọn mã hiện diện theo log huấn luyện. Số người trong `occupancy.peak_count` dùng để tham chiếu trên giao diện. Có thể dùng thông số mẫu để thử hoặc nhập số đo. Nếu để trống giờ đo, phần mềm dùng giờ Việt Nam hiện tại.
2. Tính `delta_temp_30m = nhiệt độ mục tiêu − nhiệt độ phòng hiện tại`. Mã hóa giờ Việt Nam theo chu kỳ 24 giờ bằng `sin(2πh/24)` và `cos(2πh/24)`, với `h` là giờ dạng thập phân. Ghép đúng thứ tự chín cột trong scaler.
3. Chuẩn hóa hàng dữ liệu, chạy mạng **9 → 64 → 32 → 1** và cộng mốc 24°C vào đầu ra của mạng. Nếu chênh lệch mục tiêu nhỏ hơn −0,5°C, chương trình giới hạn dự đoán ở nhiệt độ mục tiêu. Sau đó làm tròn và kẹp mức cài trong **18–28°C**.
4. Gắn cảnh báo nếu trị tuyệt đối của bất kỳ đặc trưng đã chuẩn hóa nào vượt **3 độ lệch chuẩn** so với dữ liệu huấn luyện.

**Đầu ra.** `experimental_ac_setpoint_c` là **mức cài thử nghiệm trên điều hòa**. Mốc **30 phút** là mốc thiết kế của mô hình. Khả năng phòng đạt mục tiêu sau thời gian đó cần được đo kiểm tại nơi lắp đặt. Giao diện hiển thị kết quả để đánh giá và đặt `automatic_ir_control_allowed` bằng `false` trong JSON. [Mô hình và các bước MPC](../artifacts_pmv/ket_hop_pmv_mpc_ngoai_troi.py) · [Hướng dẫn PMV + MPC](../artifacts_pmv/README_PMV_MPC.md)

Thứ tự chín cột mà mô hình và scaler dùng chung.

```text
room_temp_now, room_humid_now, desired_temp_30m, delta_temp_30m, occupancy_now,
outdoor_temp_now, outdoor_humid_now, hour_sin, hour_cos
```

### Bước 15 — Hiển thị và tải kết quả

**Công nghệ.** Streamlit lưu kết quả nhận diện trong phiên và lưu mô hình đã nạp qua `st.cache_resource`. Khi đổi điều kiện phòng hoặc Met/Clo cho video đang chọn, giao diện tính lại PMV từ danh sách người hiện có.

| Kết quả | Nội dung |
|---|---|
| **Video có chú thích** | MP4 giữ nhịp phát gốc, hiển thị hộp, ID, tư thế và trang phục theo thời gian. |
| **`roomsense.json`** | JSON nhận diện của bước 7, có thể tải để kiểm tra hoặc đưa vào hệ thống tiếp theo. |
| **`roomsense-pmv.json`** | Tệp tải từ giao diện, chứa `occupancy`, `room_conditions` đã dùng, `met_clo_source`, `video_estimates`, `profiles` từng người, `video_quality`, `pmv` và `mpc`. Trường `mpc` là `null` khi nhánh tùy chọn chưa có kết quả. |

Giao diện hiển thị **Mục tiêu phòng (PMV)** và **Mức cài điều hòa (MPC)** cạnh nhau. Ô MPC chờ đến khi có mục tiêu PMV và đủ số đo, mã hiện diện. Có thể bấm **Dùng thông số MPC mẫu** để điền bộ đầu vào thử. JSON ghi mục tiêu phòng ở **`pmv.target_room_temperature_c`**, mức cài điều hòa ở **`mpc.experimental_ac_setpoint_c`**. Khi có kết quả MPC, phần `mpc` cũng ghi đầu vào, trạng thái, khoảng mức cài **18–28°C** và các đặc trưng có cảnh báo ngoại suy nếu có. [Mã hiển thị và tải kết quả](../streamlit_app.py)

## 4. Kết quả kiểm tra trên ba video

| Video và khung đại diện | Số người trong JSON | Tư thế `unknown` trước → sau khi bổ sung nhận diện từ ảnh | Tư thế bản hiện tại | Nhãn tay áo đúng trước → sau trên mẫu đối chiếu |
|---|---:|---:|---|---:|
| Clip 1 · 13,6 giây · [MP4](../out/videotest1/videotest1_annotated.mp4) · [JSON](../out/videotest1/room_01_19700101T000000.json) | 21 | 14 → 3 | 15 ngồi, 2 đứng, 1 đi, 3 chưa rõ | 6/10 → 6/10 |
| Clip 2 · 7,8 giây · [MP4](../out/videotest2/videotest2_annotated.mp4) · [JSON](../out/videotest2/room_01_19700101T000000.json) | 14 | 12 → 0 | 14 ngồi | 0/12 → 12/12 |
| Clip 3 · 15,8 giây · [MP4](../out/videotest3/videotest3_annotated.mp4) · [JSON](../out/videotest3/room_01_19700101T000000.json) | 13 | 9 → 0 | 10 ngồi, 3 đứng | 1/8 → 6/8 |

Cột tư thế đếm các nhãn còn chưa rõ. Cột tay áo đếm các nhãn khớp với đối chiếu bằng mắt trên **30 trường hợp nhìn rõ tay áo**. Tổng số tay áo đúng tăng từ **7/30 lên 24/30** sau khi chuyển từ TinyCLIP sang SegFormer kết hợp FashionCLIP. Riêng clip 1 vẫn chỉ đúng 6/10. Độ chính xác của giày dép và độ chính xác trên toàn bộ các khung hình chưa được đo bằng một tập nhãn độc lập.

Ở khung đại diện của clip 2 và clip 3, kết quả tư thế trong bảng khớp với hình gốc. Ở giây **9,8** của clip 2, một học sinh ngồi cúi xuống vẫn bị gán là đứng. Trong clip 1, hai trong ba trường hợp `unknown` tại khung đại diện là người vừa mất dấu nhưng vẫn còn trong thời gian chờ của bộ đếm. Đây là hai nguyên nhân khác nhau có thể gặp khi xem MP4 và đọc JSON. [Chi tiết đối chiếu và giới hạn đánh giá](ket-qua.md)

### Ví dụ đầy đủ với clip lớp học

1. **Video → JSON.** RoomSense phân tích **55 mẫu** của `videotest2.mp4`. Mức đông nhất ổn định có **14 người**, tính từ **4,8 giây** và giữ **6,0 giây**. Khung đại diện được lấy tại **7,8 giây**. Người số 1 có điểm phát hiện **0,860**, tư thế `sitting` với điểm **0,635** và áo `long_sleeve` với điểm **0,963**. Quần/váy và giày dép đều có nhãn `not_visible` và điểm `null`. [JSON nhận diện của clip lớp học](../out/videotest2/room_01_19700101T000000.json)
2. **JSON → Met/Clo.** Người số 1 được quy đổi thành **1,000 met**. Chương trình cộng **0,10 + 0,25 + 0,22 + 0,06 = 0,630 clo**, trong đó 0,22 và 0,06 là giá trị thay thế cho quần và giày. Trong clip, cả 14 người có nhãn ngồi và áo dài tay, một người được nhận là mặc quần dài, 13 người dùng giá trị thay thế cho quần/váy và cả 14 người dùng giá trị thay thế cho giày. Trung bình phòng là **1,000 met và 0,630 clo**.
3. **Met/Clo → PMV → nhiệt độ.** Dùng độ ẩm **60%**, tốc độ gió **0,15 m/s**, khí hậu `Aw`, mùa `Summer` và kiểu làm mát `Air Conditioned`. Trong số 16 mức được thử, **25,5°C** cho **PMV +0,062**, gần 0 nhất. Khoảng trung tính trên lưới là **24,0–26,5°C**.
4. **MPC tùy chọn.** Giả sử đo được phòng **30°C/60% RH**, ngoài trời **35°C/70% RH**, chọn mã hiện diện **2** và giờ đo **15:00** tại Việt Nam. MPC trả dự đoán **23,14°C** và làm tròn thành mức cài thử **23°C**. Chênh lệch mục tiêu **−4,5°C** cách trung bình huấn luyện **10,12 độ lệch chuẩn**, nên lượt này có cảnh báo ngoại suy.

Một phần kết quả trên lưới PMV của clip 2. So sánh trị tuyệt đối của ba điểm cho thấy tại sao 25,5°C được chọn.

| Nhiệt độ thử | PMV dự đoán | Trị tuyệt đối |
|---|---:|---:|
| 25,0°C | −0,121 | 0,121 |
| **25,5°C** | **+0,062** | **0,062** |
| 26,0°C | +0,257 | 0,257 |

### Kết quả PMV chạy lại trên ba JSON nhận diện

Cả ba lượt đều dùng điều kiện phòng mẫu ở trên và Met/Clo ước lượng từ video.

| Video | Số người tại khung đại diện | Met trung bình | Clo trung bình | Nhiệt độ mục tiêu | PMV tại mục tiêu | Khoảng trung tính trên lưới |
|---|---:|---:|---:|---:|---:|---|
| Clip 1 | 21 | 1,081 | 0,587 | 25,0°C | −0,014 | 24,0–26,0°C |
| Clip 2 | 14 | 1,000 | 0,630 | 25,5°C | +0,062 | 24,0–26,5°C |
| Clip 3 | 13 | 1,046 | 0,562 | 25,5°C | +0,025 | 24,5–26,5°C |

Các kết quả này mô tả đầu ra của phần mềm dưới điều kiện thử và các giả định đã nêu. Cả ba clip đều có người cần giá trị thay thế cho ít nhất một nhãn. Báo cáo huấn luyện PMV ghi **MAE 0,10509** và **RMSE 0,14955** theo đơn vị chỉ số PMV, trên **1.194** dòng kiểm thử ở Bangalore và Changsha. Đánh giá nhiệt độ phòng thực tế cần có số đo và đối chiếu tại nơi lắp đặt. [Chỉ số kiểm thử PMV](../artifacts_pmv/pmv/metrics.json)

## 5. Xử lý ảnh, suy luận và fine-tuning

| Công việc | Ví dụ trong RoomSense |
|---|---|
| **Xử lý ảnh** | Giải mã và lấy mẫu, đổi kích thước, đổi hệ màu, cắt ảnh từng người, chuẩn hóa điểm ảnh và vẽ hộp lên MP4. |
| **Suy luận** | YOLO, SigLIP 2, SegFormer và FashionCLIP chạy trên ảnh hoặc khung hình. PMVNet và mạng MPC chạy trên dữ liệu bảng đã chuẩn hóa. |
| **Quy tắc và tổng hợp** | Ghép ID, tính góc khớp, giữ nhãn qua thời gian, tổng hợp phiếu trang phục, quy đổi Met/Clo, tìm ứng viên PMV gần 0 và giới hạn mức cài thử nghiệm. |
| **Fine-tuning** | Cập nhật trọng số bằng dữ liệu có nhãn. Các lượt thử trong báo cáo dùng trọng số có sẵn của các mô hình nhận diện và bộ PMV/MPC đã huấn luyện. |

Nếu fine-tune để cải thiện nhận diện trên camera triển khai, bộ phát hiện cần nhãn hộp và có thể cần thêm điểm khớp. Bộ phân loại tư thế cần nhãn hoạt động, có thể kèm chuỗi khung để phân biệt đứng yên với đi lại. Bộ phân loại trang phục cần nhãn cho ảnh cắt. Nếu huấn luyện lại bộ phân đoạn, cần nhãn đến từng điểm ảnh. Dự án có công cụ chuẩn bị ảnh cắt và huấn luyện bộ phân loại YOLO riêng cho từng nhóm trang phục. [Chuẩn bị ảnh cắt](../tools/prepare_crops.py) · [Công cụ huấn luyện](../tools/train_apparel.py) · [Quy ước gán nhãn](gan-nhan.md)

## 6. Chạy lại để đối chiếu

Để chạy cả hai chặng, nhấp đúp `RoomSense-PMV.bat`, chọn video mẫu hoặc tải video lên, rồi bấm **Phân tích video**. Mở phần **Điều kiện phòng dùng để tính PMV** để nhập số đo nếu có và tải **JSON nhận diện** cùng **kết quả nhiệt độ**. Sau khi clone, làm theo README để bổ sung trọng số và bộ tiền xử lý PMV/MPC. Các đường dẫn MP4 và JSON mẫu trong báo cáo trỏ đến kết quả sinh trên máy. [File khởi động Windows](../RoomSense-PMV.bat) · [Hướng dẫn cài và chạy](../README.md)

Để đối chiếu riêng **chặng A**, chạy các lệnh sau tại thư mục gốc của dự án. Chúng tạo MP4 và JSON nhận diện trong `out/doi-chieu`. Clip 1 dùng cấu hình loại vùng tranh tường của chính camera đó.

```powershell
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest1.mp4 --config configs/videotest1.yaml --out out/doi-chieu
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest2.mp4 --config configs/default.yaml --out out/doi-chieu
.\.venv\Scripts\python.exe -s -m roomsense video_test/videotest3.mp4 --config configs/default.yaml --out out/doi-chieu
```
