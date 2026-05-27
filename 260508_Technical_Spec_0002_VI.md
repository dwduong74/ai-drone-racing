# Thông Số Kỹ Thuật Vòng Loại Ảo AI Grand Prix

**Mã tài liệu:** VADR-TS-002  
**Phiên bản:** 00.02  
**Ngày:** 2026-05-08

---

## Mục Lục

1. [Kiểm Soát Tài Liệu](#1-kiểm-soát-tài-liệu)
   - 1.1 Lịch Sử Sửa Đổi
   - 1.2 Đối Tượng Đọc
2. [Mục Đích và Phạm Vi](#2-mục-đích-và-phạm-vi)
   - 2.1 Mục Đích
   - 2.2 Phạm Vi
   - 2.3 Ngoài Phạm Vi
3. [Môi Trường Mô Phỏng](#3-môi-trường-mô-phỏng)
   - 3.1 Môi Trường Chung
   - 3.2 Mô Hình Vật Lý Mô Phỏng
   - 3.3 Mô Hình Tham Chiếu Không Gian
   - 3.4 Môi Trường Hình Ảnh
   - 3.5 Tính Xác Định Của Môi Trường
   - 3.6 Khung Drone
   - 3.7 Kích Thước Cổng
   - 3.8 Hệ Tọa Độ
4. [Giao Thức Truyền Thông — Giao Diện MAVLink](#4-giao-thức-truyền-thông--giao-diện-mavlink)
   - 4.1 Tổng Quan
   - 4.2 Giao Thức Vận Chuyển
   - 4.3 Các Tin Nhắn MAVLink Được Hỗ Trợ
   - 4.4 Thời Gian
   - 4.5 Dữ Liệu Telemetry
   - 4.6 Luồng Video
   - 4.7 Cầu Nối Software-in-the-Loop
5. [Môi Trường Phần Mềm Thí Sinh](#5-môi-trường-phần-mềm-thí-sinh)
   - 5.1 Môi Trường Chạy
   - 5.2 Trách Nhiệm Phía Client
   - 5.3 Kiến Trúc Điều Khiển Dự Kiến
6. [Ví Dụ Phiên Điều Khiển](#6-ví-dụ-phiên-điều-khiển)
7. [Tuân Thủ](#7-tuân-thủ)
8. [Vòng Một — Giai Đoạn Vòng Loại](#8-vòng-một--giai-đoạn-vòng-loại)
   - 8.1 Mục Tiêu
   - 8.2 Cấu Trúc Đường Đua
   - 8.3 Thời Gian Chạy Tối Đa

---

## 1. Kiểm Soát Tài Liệu

### 1.1 Lịch Sử Sửa Đổi

| Phiên bản | Ngày | Tác giả | Tóm tắt thay đổi |
|-----------|------|---------|------------------|
| 00.01 | 2026-03-09 | KH | Phát hành lần đầu |
| 00.02 | 2026-05-04 | NT | Camera |

### 1.2 Đối Tượng Đọc

Thông số kỹ thuật này được gửi đến các thí sinh tham gia cuộc thi ("Đội"). Nó xác định giao diện kỹ thuật và các yêu cầu vận hành cần thiết để phát triển phần mềm điều khiển tự động cho Cuộc Đua Drone AI Ảo.

---

## 2. Mục Đích và Phạm Vi

### 2.1 Mục Đích

Tài liệu này xác định giao diện giữa phần mềm điều khiển do thí sinh phát triển và bộ mô phỏng đua xe. Thông số kỹ thuật đảm bảo rằng tất cả các đội tương tác với bộ mô phỏng thông qua một giao diện truyền thông và điều khiển thống nhất.

### 2.2 Phạm Vi

- Giao diện truyền thông giữa phần mềm thí sinh và bộ mô phỏng
- Yêu cầu đầu vào điều khiển
- Giao diện telemetry
- Giao diện dữ liệu hình ảnh
- Ràng buộc thời gian và hiệu suất mô phỏng
- Định nghĩa môi trường đua ảo
- Yêu cầu lần chạy vòng loại

### 2.3 Ngoài Phạm Vi

- Kiến trúc nội bộ của bộ mô phỏng
- Vận hành sự kiện
- Các vấn đề hợp đồng hoặc thương mại

---

## 3. Môi Trường Mô Phỏng

### 3.1 Môi Trường Chung

Cuộc đua diễn ra trong bộ mô phỏng vật lý thời gian thực độ chính xác cao.

- Cổng xuất phát
- Cổng đua tuần tự
- Cổng đích
- Chướng ngại vật dọc và ngang
- Các phần tử biên giới
- Địa hình và các cấu trúc môi trường

Các cổng sẽ nổi bật về mặt hình ảnh so với môi trường, nhưng nhất quán trong toàn bộ đường đua Virtual Qualifier 1.

### 3.2 Mô Hình Vật Lý Mô Phỏng

Bộ mô phỏng triển khai mô hình bay drone dạng vật thể rắn bao gồm tạo lực đẩy, lực cản khí động học, trọng lực và vật lý va chạm.

**Tần suất cập nhật vật lý:** 120 Hz

### 3.3 Mô Hình Tham Chiếu Không Gian

Bộ mô phỏng sử dụng hệ tọa độ Descartes cục bộ bên trong. Không cung cấp tọa độ địa lý. Mô phỏng GPS không có sẵn và vị trí tuyệt đối toàn cầu không được hiển thị.

### 3.4 Môi Trường Hình Ảnh

Bộ mô phỏng cung cấp camera góc nhìn thứ nhất hướng về phía trước và môi trường hình ảnh bao gồm cổng, cấu trúc hướng dẫn đường đua, các đối tượng cảnh tĩnh và ánh sáng động.

### 3.5 Tính Xác Định Của Môi Trường

- Hình học đường đua giống nhau cho tất cả người tham gia
- Các thông số vật lý giống nhau
- Điều kiện môi trường có tính xác định

### 3.6 Khung Drone

| Thông số | Giá trị |
|----------|---------|
| Chiều rộng | 280 mm |
| Chiều dài | 280 mm |
| Chiều cao | 160 mm |

### 3.7 Kích Thước Cổng

**Biên giới cổng ngoài:**

| Thông số | Giá trị |
|----------|---------|
| Chiều rộng | 2700 mm |
| Chiều cao | 2700 mm |
| Chiều sâu | 260 mm |

**Biên giới ô vuông bên trong cổng:**

| Thông số | Giá trị |
|----------|---------|
| Chiều rộng | 1500 mm |
| Chiều cao | 1500 mm |
| Chiều sâu | 260 mm |

### 3.8 Hệ Tọa Độ

Quy ước tọa độ MAVLink 2 là **NED** (Bắc-Đông-Xuống).

| Hệ tọa độ | Mô tả |
|-----------|-------|
| `MAV_FRAME_LOCAL_NED` | Gốc tọa độ (0,0,0) là một điểm vật lý cố định trên mặt đất (thường là nơi drone được khởi động). |
| `MAV_FRAME_BODY_NED` | Gốc tọa độ là chính phương tiện. X hướng về phía trước, Y hướng sang phải, Z hướng xuống. |

**Từ Body đến Camera:**  
Camera và hệ body frame có cùng gốc tọa độ. Camera được nghiêng lên trên **20°**. Lưu ý rằng tất cả tọa độ đều theo hệ NED và bạn có thể cần xoay hệ camera frame sang quy ước tọa độ camera của thư viện xử lý ảnh cụ thể mà bạn sử dụng.

**Từ Body đến IMU:**  
Phép biến đổi body sang IMU là phép đồng nhất (identity map).

**Thông số nội tại camera:**  
Sử dụng mô hình camera lỗ kim tiêu chuẩn không méo ống kính.

| Thông số | Giá trị |
|----------|---------|
| Độ phân giải ảnh | 640 × 360 px |
| Tâm ảnh [cx, cy] | [320 px, 180 px] |
| Tiêu cự [fx, fy] | [320, 320] |
| Góc nhìn dọc (VFoV) | 90° |

---

## 4. Giao Thức Truyền Thông — Giao Diện MAVLink

### 4.1 Tổng Quan

Bộ mô phỏng giao tiếp với phần mềm điều khiển của thí sinh sử dụng thư viện MAVLink tại https://github.com/mavlink/c_library_v2 thông qua các giao diện tương thích MAVSDK.

### 4.2 Giao Thức Vận Chuyển

**Giao thức vận chuyển được hỗ trợ:** UDP

### 4.3 Các Tin Nhắn MAVLink Được Hỗ Trợ

Vui lòng tham khảo tài liệu MAVLink 2 để biết định nghĩa các tin nhắn:  
https://mavlink.io/en/guide/mavlink_2.html

| Tin nhắn | Chiều | Mục đích |
|----------|-------|----------|
| `HEARTBEAT` | Simulator → Client | Trạng thái kết nối |
| `ATTITUDE` | Simulator → Client | Thái độ (góc nghiêng) của phương tiện |
| `HIGHRES_IMU` | Simulator → Client | Trạng thái phương tiện |
| `SET_POSITION_TARGET_LOCAL_NED` | Client → Simulator | Giao diện điều khiển |
| `SET_ATTITUDE_TARGET` | Client → Simulator | Giao diện điều khiển |
| `TIMESYNC` | Simulator → Client | Đồng bộ thời gian |
| `HIGHRES_IMU` | Simulator → Client | Đo lường |

### 4.4 Thời Gian

| Thông số | Giá trị |
|----------|---------|
| Tần suất mô phỏng vật lý | 120 Hz |
| Tần suất lệnh điều khiển | < 100 Hz |
| Tần suất heartbeat tối thiểu | 2 Hz |

### 4.5 Dữ Liệu Telemetry

- Thái độ phương tiện (vehicle attitude)
- Định hướng (orientation)
- Vận tốc dài (linear velocities)
- Cờ trạng thái hệ thống (system status flags)

### 4.6 Luồng Video

Tần suất luồng camera là **30 Hz** với độ phân giải **640 × 360 pixels**.

**Tóm tắt giao thức vận chuyển:**

| Thông số | Giá trị |
|----------|---------|
| Giao thức | UDP |
| Cổng | 5600 (Mặc định) |
| Thứ tự byte | Little-Endian (<) |
| Kích thước header | 24 Bytes |

**Cấu trúc gói tin:**

Mỗi gói tin bao gồm một Header Metadata có độ dài cố định, theo sau ngay là Payload nhị phân có độ dài thay đổi.

| Trường | Kiểu | Kích thước | Mô tả |
|--------|------|-----------|-------|
| `frame_id` | uint32 | 4B | ID chuỗi duy nhất cho khung ảnh |
| `chunk_id` | uint16 | 2B | Chỉ số của gói tin trong khung (0 đến total_chunks - 1) |
| `total_chunks` | uint16 | 2B | Tổng số gói tin cần thiết để hoàn thành một khung |
| `jpeg_size` | uint32 | 4B | Tổng kích thước tệp JPEG được tái tạo cuối cùng tính bằng bytes |
| `payload_size` | uint32 | 4B | Kích thước lát dữ liệu JPEG trong gói tin này |
| `sim_time_ns` | uint64 | 8B | Timestamp epoch mô phỏng tính bằng nanoseconds |

### 4.7 Cầu Nối Software-in-the-Loop (SITL)

Bộ mô phỏng cung cấp cầu nối UDP SITL độ trễ thấp cho phép các bộ điều khiển AI bên ngoài trao đổi dữ liệu telemetry và lệnh điều khiển.

---

## 5. Môi Trường Phần Mềm Thí Sinh

### 5.1 Môi Trường Chạy

Người tham gia có thể giả định môi trường chạy dựa trên Python. **Python 3.14.2** được biết là hoạt động chính xác. Người tham gia được phép chọn môi trường khác.

Phần mềm DCL Simulator chạy trên **Windows 11** với PC tiêu chuẩn và GPU phù hợp với **8GB VRAM**.

> **Lưu ý:** Hiện tại không hỗ trợ hệ điều hành Linux.

### 5.2 Trách Nhiệm Phía Client

- Thiết lập kết nối MAVLink
- Duy trì tin nhắn heartbeat
- Gửi lệnh điều khiển
- Xử lý dữ liệu telemetry
- Xử lý dữ liệu luồng video

### 5.3 Kiến Trúc Điều Khiển Dự Kiến

Pipeline điều khiển khái niệm điển hình:

```
Hình ảnh + Telemetry → Nhận thức → Lập kế hoạch → Điều khiển → Lệnh phi công → Bộ điều khiển ổn định
```

---

## 6. Ví Dụ Phiên Điều Khiển

1. Client khởi tạo MAVSDK
2. Client kết nối đến endpoint của bộ mô phỏng
3. Bộ mô phỏng truyền `HEARTBEAT`
4. Client gửi liên tục các lệnh điều khiển
5. Bộ mô phỏng áp dụng các lệnh
6. Dữ liệu telemetry và luồng video được trả về

---

## 7. Tuân Thủ

Người tham gia phải đảm bảo việc triển khai của họ tuân thủ thông số kỹ thuật này. Cụ thể, **việc can thiệp của con người trong quá trình bay mà người tham gia nộp như một lần chạy được tính giờ là cơ sở để bị loại khỏi cuộc thi ngay lập tức**.

---

## 8. Vòng Một — Giai Đoạn Vòng Loại

### 8.1 Mục Tiêu

Vòng Một xác minh rằng phần mềm của thí sinh có thể điều hướng thành công qua đường đua.

### 8.2 Cấu Trúc Đường Đua

- Cổng xuất phát
- Các cổng trung gian
- Cổng đích

### 8.3 Thời Gian Chạy Tối Đa

**Thời gian chạy tối đa: 8 phút**

---

*Tài liệu gốc: VADR-TS-002 | Phiên bản 00.02 | 2026-05-08*  
*Bản dịch tiếng Việt được tạo ngày 2026-05-09*
