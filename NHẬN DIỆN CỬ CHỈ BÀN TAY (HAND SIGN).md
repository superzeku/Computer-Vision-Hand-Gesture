## NHẬN DIỆN CỬ CHỈ BÀN TAY (HAND SIGN) BẰNG OPENCV + MEDIAPIPE, SAU ĐÓ CHUYỂN THÀNH CÁC PHÍM TẮT TRÊN YOUTUBE ĐỂ ĐIỀU KHIỂN VIDEO

- Dữ liệu đầu vào: webcam hoặc camera laptop
- Nhận diện bàn tay (hand detection) bằng MEDIAPIPE
- Xây dựng logic nhận diện cử chỉ dựa trên vị trí ngón tay:
+ cử chỉ like -> k (play/pause)
+ mở bàn tay -> f (full screen/ thoát full screen)
+ chỉ ngón trỏ sang phải -> l (tua tới 10s)
+ chỉ ngón trỏ sang trái -> j (tua lùi 10s)
+ chỉ ngón trỏ lên trên -> Fn + f3 (tăng âm lượng)
+ chỉ ngón trỏ xuống dưới -> Fn + f2 (giảm âm lượng)
- Huấn luyện model XGBoost nhận diện cử chỉ bàn tay
- Dùng PyAutoGUI điều kiển bàn phím hệ thống

- Ưu điểm: 
+ không cần huấn luyện mô hình mới
+ chạy trực tiếp gần như realtime trên laptop
+ ứng dụng đa dạng trên youtube, thao tác window, điều khiển thiết bị IoT...

- Vấn đề gặp phải: 
+ hiệu quả nhận diện có thể giảm trong điều kiện ánh sáng kém hoặc góc tay phức tạp.
+ có độ trễ so với nhấn phím trực tiếp
+ hệ thống phụ thuộc vào trạng thái focus của cửa sổ YouTube, thao tác điều khiển không được thực hiện đúng nếu người dùng chuyển sang ứng dụng khác.

* Note:
- thu thập dữ liệu với confidence 0.1 sau đó mới tiền xử lý....
- làm về 3 trường hợp: chưa chuẩn hóa, chuẩn hóa vị trí tay, chuẩn hóa khoảng cách
- làm slide report

[Link slide: ](https://www.canva.com/design/DAHDaov1ONY/q6OtocpqVLJ014RwK1iEQQ/edit?utm_content=DAHDaov1ONY&utm_campaign=designshare&utm_medium=link2&utm_source=sharebutton)