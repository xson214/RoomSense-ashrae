# Sổ tay gán nhãn v1

Mỗi giây, đếm tất cả người thật có tâm đáy khung bao trong ROI. Giữ cùng ID khi người đi qua các frame trong một clip. Đánh dấu đoạn bị che, giờ bắt đầu mỗi lần xuất hiện và bbox tại frame đại diện. Vùng TV, tranh, gương phản chiếu thuộc vùng loại trừ của camera. Với người bị che, lưu căn cứ nhìn thấy trong các frame liền kề. Nếu không xác định được, chuyển mẫu sang hàng chờ để người thứ hai duyệt.

![Minh họa chín lớp trang phục](nhan-trang-phuc.svg)

| Trường | Quy tắc khi duyệt |
|---|---|
| Tư thế | Thân tựa giường/sàn theo phương ngang → `lying`. Trọng lượng dồn lên ghế hoặc mông chạm sàn → `sitting`. Chống trọng lượng trên chân và đứng yên → `standing`. Thấy bước chân, hông dịch chuyển qua chuỗi frame → `walking`. Quỳ, ngồi xổm và vóc người không đủ rõ → `unknown`. |
| Áo | Gán lớp ngoài cùng nhìn thấy. Không có tay áo → `sleeveless`. Tay áo tới khuỷu hoặc ngắn hơn, kể cả tay dài xắn lên → `short_sleeve`. Qua khuỷu → `long_sleeve`. Quy ước tay lỡ dựa vào vị trí gấu tay so với khuỷu. |
| Quần/váy | Hai ống quần có gấu ở đầu gối hoặc cao hơn → `shorts`. Ống qua đầu gối, gồm quần lửng → `long_pants`. Chân váy hoặc váy liền → `skirt_dress`. Khi váy phủ lên quần, gán lớp ngoài nhìn rõ. |
| Giày/dép | Thân giày kín ngón và gót, kể cả bốt → `shoes`. Dép lê, sandal và dép quai hậu → `sandals_slippers`. Chân trần hoặc chỉ mang tất → `barefoot_socks`. |
| Khả năng nhìn thấy | Khi bàn, váy dài hoặc mép ảnh che hết vùng cần xét → `not_visible`. Khi nhìn được vùng nhưng không phân biệt chắc hai lớp → `unknown`. Đánh dấu riêng theo từng giây. Với video gốc có vùng rất nhỏ, lưu cả kích thước để phân tích theo độ phân giải. |

Gán nhãn tư thế thật từ ngữ cảnh video nếu đủ bằng chứng, kể cả khi bộ luật chỉ trả `unknown`. Lưu nhãn cho từng người, từng giây, đánh dấu riêng thời điểm đổi áo hoặc giày. Hai người gán độc lập 20% tập test trước khi hòa giải. Đo Cohen’s kappa cho từng trường, ghi lý do bất đồng và đưa ảnh ca biên đã được phép sử dụng vào lần sửa sổ tay tiếp theo. Hình trên là minh họa quy ước.
