# Hướng dẫn sử dụng hệ thống PMV + MPC điều hòa (30 phút)

Hệ thống kết hợp **hai mô hình PyTorch đã huấn luyện**:

1. **PMV (ASHRAE v4):** tìm nhiệt độ **không khí trong phòng mục tiêu** có PMV dự đoán gần 0, dựa trên khí hậu, kiểu làm mát, mùa, độ ẩm, vận tốc gió, Met và Clo.
2. **MPC 30 phút (log thực tế):** nhận mục tiêu từ PMV, cùng nhiệt độ/độ ẩm phòng hiện tại, thời tiết ngoài trời, mức hiện diện và giờ trong ngày, sau đó xuất **một mức cài điều hòa thử nghiệm** trong khoảng **18–28°C**.

> **Giới hạn quan trọng:** Mức cài do MPC đưa ra **chưa được kiểm chứng** sẽ đưa phòng về nhiệt độ PMV trong đúng 30 phút (hay trong sai lệch ±0,5–0,75°C). Chương trình **không tự gửi lệnh IR** và không thay thế bộ điều khiển phản hồi an toàn. Hãy dùng để kiểm thử, ghi log và đánh giá trước khi triển khai thực tế.

## 1. Luồng xử lý

```text
Cảm biến + dữ liệu camera đã xử lý
      │
      ├─ Nhiệt độ / độ ẩm phòng
      ├─ Nhiệt độ / độ ẩm ngoài trời
      ├─ Mức hiện diện occupancy_level (0–3)
      └─ Met, Clo, vận tốc gió, khí hậu, mùa, kiểu làm mát
      │
      ▼
PMV từ ASHRAE (pmv_model.pt)
      │
      └─ Nhiệt độ phòng mục tiêu, ví dụ 25,0°C
      │
      ▼
MPC 30 phút từ log (ac_mpc30m_full.pt)
      │
      └─ Một mức cài điều hòa thử nghiệm 18–28°C
```

**Phân biệt:** `target_room_temperature_c` là **nhiệt độ phòng mong muốn**; `experimental_ac_setpoint_c` là **nhiệt độ cài trên điều hòa**. Hai giá trị không nhất thiết giống nhau.

## 2. Cấu trúc thư mục cần có

Đặt các file cùng một thư mục dự án, ví dụ `D:\dl rai\qlda\new`:

```text
new/
├── ket_hop_pmv_mpc_ngoai_troi.py   # Chương trình chạy chính
├── ac_mpc30m_full.pt               # Trọng số MPC 30 phút, 9 đặc trưng
├── scaler_mpc30m_full.pkl          # Scaler + thứ tự đặc trưng MPC
├── artifacts_v4/
│   └── pmv/
│       ├── pmv_model.pt            # Trọng số mạng PMV
│       ├── preprocessor.joblib     # Bộ chuẩn hóa/mã hóa đầu vào PMV
│       └── metadata.json           # Nhóm khí hậu, phạm vi dữ liệu hỗ trợ
└── README_PMV_MPC.md
```

Các file `metrics.json`, `training_history.csv` của PMV và `room_30/`, `room_60/` trong v4 **không bắt buộc** cho chương trình kết hợp này. `room_30`/`room_60` là các mô hình khác; chương trình hiện tại **không tải chúng**.

> Chỉ tải file `.pkl`/`.joblib` từ nguồn đáng tin cậy vì việc đọc các file này có thể thực thi mã Python.

## 3. Cài môi trường (Windows PowerShell)

Khuyên dùng Python 3.12 cùng phiên bản thư viện tương thích với môi trường huấn luyện.

```powershell
cd "D:\dl rai\qlda\new"
python -m pip install "torch>=2.5,<3" "numpy>=1.26" "pandas>=2.2" "scikit-learn>=1.7,<1.9" "joblib>=1.4"
```

Nếu xuất hiện `InconsistentVersionWarning` khi nạp `preprocessor.joblib`/`scaler_mpc30m_full.pkl`, cần dùng **đúng phiên bản scikit-learn đã dùng để lưu file**, hoặc tạo lại scaler bằng bộ huấn luyện tương ứng; không nên mặc định mọi phiên bản đều tương thích.

## 4. Chạy nhập thông số trực tiếp

Lệnh đơn giản nhất:

```powershell
python ket_hop_pmv_mpc_ngoai_troi.py --pmv-dir artifacts_v4/pmv
```

Chương trình sẽ lần lượt hỏi:

| Thông số | Ví dụ | Ý nghĩa |
|---|---|---|
| Nhiệt độ phòng | `30` | °C đo hiện tại |
| Độ ẩm phòng | `60` | % RH đo hiện tại |
| Nhiệt độ ngoài trời | `35` | °C |
| Độ ẩm ngoài trời | `70` | % RH |
| Mức hiện diện | `2` | **Mã 0, 1, 2, 3**, không phải số người thực tế |
| Khí hậu Köppen | `Aw` | Hoặc `Cfa`, `Cwa` nếu nhóm dữ liệu PMV hỗ trợ |
| Mùa | `Summer` | Autumn, Spring, Summer, Winter |
| Kiểu làm mát | `Air Conditioned` | Hoặc Mixed Mode, Naturally Ventilated |
| Vận tốc gió | `0.15` | m/s |
| Met | `1.2` | Mức hoạt động của người |
| Clo | `0.5` | Độ cách nhiệt của trang phục |

Nhấn **Enter** để giữ giá trị mặc định ở từng câu hỏi. **Không phải nhập nhiệt độ phòng mục tiêu:** mô hình PMV tự tính. **Không phải nhập nhiệt độ phòng ở lần đo trước.** Chương trình tự lấy **giờ Việt Nam (UTC+7)** cho phần MPC.

Để lưu kết quả vào JSON:

```powershell
python ket_hop_pmv_mpc_ngoai_troi.py --pmv-dir artifacts_v4/pmv --output ket_qua.json
```

## 5. Chạy bằng tham số, không nhập tay

Hữu ích khi phía xử lý camera/cảm biến đã tạo sẵn dữ liệu:

```powershell
python ket_hop_pmv_mpc_ngoai_troi.py `
  --pmv-dir artifacts_v4/pmv `
  --mpc-model ac_mpc30m_full.pt `
  --mpc-scaler scaler_mpc30m_full.pkl `
  --room-temp 30 `
  --room-humid 60 `
  --outdoor-temp 35 `
  --outdoor-humid 70 `
  --occupancy 2 `
  --climate Aw `
  --season Summer `
  --cooling "Air Conditioned" `
  --met 1.2 `
  --clo 0.5 `
  --air-velocity 0.15 `
  --hour 15 `
  --json-only `
  --output ket_qua.json
```

**Lưu ý PowerShell:** dấu `` ` `` phải ở **cuối dòng**, không có dấu cách sau nó. Bạn cũng có thể viết lệnh trên cùng một dòng. `--hour 15` nghĩa là 15:00 giờ Việt Nam; nếu bỏ tùy chọn này, chương trình tự lấy giờ hiện tại.

## 6. Ý nghĩa kết quả

Ví dụ **kết quả kiểm thử** với phòng 30°C, độ ẩm phòng 60%, ngoài trời 35°C/70%, mức hiện diện 2, Aw, Summer, Air Conditioned, Met 1.2, Clo 0.5, gió 0.15 m/s và **giờ 15:00**:

```json
{
  "target_room_temperature_c": 25.0,
  "predicted_pmv": 0.068,
  "experimental_ac_setpoint_c": 23,
  "forecast_horizon_minutes": 30,
  "allowed_setpoint_range_c": [18, 28],
  "status": "experimental_outside_training_distribution",
  "automatic_ir_control_allowed": false
}
```

Đây là đầu ra từ bộ thử nghiệm, **không phải bằng chứng cài 23°C sẽ đạt phòng 25°C sau 30 phút**. Kết quả còn phụ thuộc dữ liệu và trọng số bạn dùng.

| Trường đầu ra | Ý nghĩa |
|---|---|
| `target_room_temperature_c` | Nhiệt độ phòng mục tiêu PMV |
| `predicted_pmv` | PMV dự đoán tại mức mục tiêu |
| `experimental_ac_setpoint_c` | **Một** mức cài điều hòa thử nghiệm, đã làm tròn/kẹp trong 18–28°C |
| `forecast_horizon_minutes` | Mốc thiết kế của MPC: 30 phút |
| `status` | Trạng thái cảnh báo/đánh giá; xem mục dưới |
| `automatic_ir_control_allowed` | `false`: chương trình không xác nhận tự động điều khiển |
| `diagnostics.pmv` | Khoảng PMV trung tính và phạm vi hỗ trợ |
| `diagnostics.mpc.outside_training_distribution` | Có đặc trưng đầu vào nằm xa phân bố huấn luyện hay không |

Các trạng thái có thể gặp:

- `experimental_unvalidated`: mô hình tạo được đề xuất thử nghiệm, **chưa được kiểm chứng thực tế**.
- `experimental_outside_training_distribution`: đầu vào MPC có đặc trưng cách trung bình huấn luyện trên 3 độ lệch chuẩn; rủi ro ngoại suy cao.
- `experimental_pmv_target_limited`: PMV không tìm thấy mức trung tính trong vùng hỗ trợ hoặc mức tốt nhất nằm ở biên vùng tìm kiếm.

**Điểm cần nhớ:** Mô hình MPC hiện tại **dự đoán trực tiếp mức cài** dựa trên dữ liệu và mục tiêu 30 phút; nó **không** chạy mô phỏng 11 mức cài 18–28°C để xác minh từng mức. Giới hạn 18–28°C được áp dụng ở **đầu ra**. Trong trường hợp PMV mục tiêu cách xa nhiệt độ hiện tại, kết quả có thể bị ngoại suy và rất sai.

## 7. Các đặc trưng thực sự dùng trong hai mô hình

### PMV từ ASHRAE

Gồm 5 đặc trưng số và 3 đặc trưng phân loại:

```text
Air temperature (C)
Relative humidity (%)
Clo
Met
Air velocity (m/s)
Koppen climate classification
Season
Cooling startegy_building level
```

Mô hình tìm nhiệt độ không khí phòng sao cho PMV gần 0 trong **phạm vi dữ liệu được hỗ trợ**; loại khí hậu/mùa không thay cho thời tiết ngoài trời đo tại thời điểm chạy.

### MPC từ log Excel — 9 đặc trưng theo thứ tự cố định

```text
room_temp_now
room_humid_now
desired_temp_30m
delta_temp_30m
occupancy_now
outdoor_temp_now
outdoor_humid_now
hour_sin
hour_cos
```

Trong đó:

- `desired_temp_30m` do PMV tạo ra, **không cần nhập tay**.
- `delta_temp_30m = desired_temp_30m - room_temp_now`.
- `hour_sin` và `hour_cos` được tính tự động từ giờ Việt Nam.
- `occupancy_now` là mã mức hiện diện **0–3** trong log, **không suy ra 30 người = mức 3** trừ khi quy ước ghi log xác nhận như vậy.

**Không tự ý đổi thứ tự 9 đặc trưng** hoặc dùng `scaler_mpc30m_core.pkl` của bản 5 đặc trưng với mô hình full.

## 8. Huấn luyện lại và phân biệt các bộ trọng số

Hệ thống đang dùng **trọng số đã train sẵn**. Không cần train lại để chạy dự đoán.

Nếu muốn train lại **ASHRAE PMV v4** từ code đã có, có thể chạy:

```powershell
python ac_pipeline_v4.py train --ashrae "ashrae_asian_vn_climate.csv" --log "du_lieu_log_finetune.xlsx" --out artifacts_v4 --pmv-epochs 100
```

Lệnh này **đồng thời tạo thêm hai mô hình dự báo phòng v4** (`room_30`, `room_60`). Chúng **không phải** mô hình `ac_mpc30m_full.pt` đang dùng trong file kết hợp mới.

**Chưa có script huấn luyện MPC full 9 đặc trưng trong bộ file sử dụng hiện tại.** Nếu muốn train lại MPC full, cần có code huấn luyện tương ứng và tạo lại `ac_mpc30m_full.pt` **cùng** `scaler_mpc30m_full.pkl` theo đúng 9 đặc trưng và đúng thứ tự. Không nên thay một file mà giữ file kia từ mô hình khác.

## 9. Lỗi thường gặp

| Triệu chứng | Nguyên nhân & xử lý |
|---|---|
| `FileNotFoundError` cho PMV | Kiểm tra `artifacts_v4/pmv/pmv_model.pt`, `preprocessor.joblib`, `metadata.json` và thư mục hiện tại |
| Không tìm thấy `ac_mpc30m_full.pt` | Đặt hai file MPC full cùng thư mục chạy hoặc truyền `--mpc-model`, `--mpc-scaler` với đường dẫn đúng |
| `size mismatch` / số đặc trưng không khớp | Đang trộn mô hình 5 đặc trưng với scaler 9 đặc trưng; dùng đúng cặp **full + full** |
| `InconsistentVersionWarning` | Đồng bộ phiên bản scikit-learn với bộ scaler đã lưu |
| `occupancy_level` không hợp lệ | Chỉ nhập các mã `0`, `1`, `2`, `3` |
| Không hỗ trợ khí hậu/kiểu làm mát | Chọn tổ hợp có trong dữ liệu huấn luyện PMV; xem `metadata.json` |
| Kết quả bất thường hoặc cảnh báo ngoài phân bố | Kiểm tra số đo, Met/Clo, giờ trong ngày và phạm vi huấn luyện; không dùng trực tiếp để gửi IR |

## 10. Hướng tích hợp và kiểm chứng thực tế

- Cho module cảm biến/camera gửi đủ các đầu vào cần thiết. Code ở đây **không xử lý video hay đọc cảm biến trực tiếp**.
- Mỗi lần chạy, lưu: đầu vào, nhiệt độ mục tiêu PMV, mức cài thử nghiệm, thời điểm thực hiện, nhiệt độ phòng sau ~30 phút.
- Đánh giá tỷ lệ đạt **sai lệch ≤0,5°C** và **≤0,75°C** so với mục tiêu PMV; đánh giá riêng từng mức hiện diện và tình huống thời tiết.
- Nếu muốn tự động điều khiển thực tế, cần thêm kiểm tra cảm biến lỗi, giới hạn mức cài, thời gian chờ/hysteresis, thao tác ghi log và khả năng tắt điều khiển tự động. File hiện tại **không gửi lệnh điều hòa**.

---

**Lệnh sử dụng nhanh nhất:**

```powershell
python ket_hop_pmv_mpc_ngoai_troi.py --pmv-dir artifacts_v4/pmv --output ket_qua.json
```
