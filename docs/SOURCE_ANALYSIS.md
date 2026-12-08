> Tài liệu lịch sử về pipeline Stage 1 trong VH-main. Pipeline T64 và kết quả kiểm tra mới được ghi tại [README](../README.md).

# Đối chiếu mã nguồn VITAL HORIZON

Bản ZIP nhận được có nhánh AI_and_Stream/AI, dịch vụ stream/relay và ứng dụng Flutter kết nối Firebase. Hệ thống trong gói này dùng Pi như một thiết bị cho một hộ gia đình. Flask phục vụ camera, cấu hình, tài khoản và cảnh báo cục bộ. Video, tín hiệu quang và mật khẩu SMTP không được đưa lên Firebase. Các tệp thông tin xác thực đi kèm dự án cũ không nằm trong gói.

| Thành phần gốc | Cách tích hợp và lý do |
|---|---|
| ai/configs/detector/rtmdet_nano_320-8xb32_coco-person.py và weights/detector/*05d8511e.pth | Kế thừa config RTMDet-L qua namespace mmdet, ghi đè Nano depthwise, một lớp person, ảnh 320×320 theo test pipeline. Dùng output xyxy gốc; giữ cả confidence trên 0,1 để ByteTrack có lượt ghép với detection điểm thấp. |
| ai/tracking/bytetrack/{byte_tracker_full,basetrack_bt,kalman_filter_bt,matching_bt}.py | Dùng BYTETracker thực với lapjv, Kalman và 2 lượt ghép. Kể cả khung không có người vẫn update bằng mảng (0,5) để track già đi. Lấy ID và bbox trực tiếp từ STrack. Không áp bộ lọc hình hộp dọc lên người đang nằm. Giới hạn lịch sử removed_stracks phục vụ dọn track. |
| ai/configs/pose/rtmpose-t_8xb256-420e_coco-256x192.py và weights/pose/rtmpose_tiny.pth | Giữ RTMPose-Tiny, input rộng 192 × cao 256, SimCC, COCO-17 và flip test của bản gốc. Sửa đường dẫn base config sang mmpose::_base_/default_runtime.py. inference_topdown nhận toàn khung hình và các bbox xyxy đã track; khớp trả về trong hệ tọa độ ảnh. Wrapper pose cũ dùng MMPoseInferencer có detector riêng. |
| ai/action/fsa_2stage_cnn/action_model.py, action_preprocessor.py, weights/action/stage1_best.pt | Giữ FSABlock, ResidualFSABlock, hidden_dim 192 và binary classifier. Sao bộ tiền xử lý gốc. Bỏ bộ phân loại hoạt động chi tiết và heuristic cần nhãn chi tiết. Khởi tạo FSACNN(277, 2), load_state_dict(strict=True), eval và inference_mode. |
| edge_ai_pipeline.py, YAML action/tracker | Giữ cửa sổ 64, tối thiểu 15 skeleton hợp lệ, stride 2, ngưỡng gốc 0,35. Buffer theo từng ID, dọn sau khoảng trống >2 s. Có trạng thái Unknown/Warmup trước khi có dự đoán. |
| requirements_windows_py310.txt | Wheel MMCV CUDA/Windows, torch+cu118, pywin32 và hai thế hệ MMCV không phù hợp với Pi. Script Pi dùng Python 3.11 ARM64, Torch CPU, một bản MMCV 2.1.0 có extension NMS CPU. |

## Hợp đồng dữ liệu

1. RTMPose trả về 17 hàng theo thứ tự COCO từ mũi đến mắt cá phải. Kiểm tra danh sách tên khớp trong metadata khi nạp, mỗi khung có đúng (17,3), hữu hạn, tối thiểu 6 khớp có score ≥0,15 và xy khác 0. Ba cột là x pixel, y pixel, score. Bộ vẽ skeleton dùng cạnh COCO giải phẫu và ngưỡng hiển thị 0,3.
2. Stage 1 giữ cả cột score như pipeline gốc. Mỗi ID tích lũy riêng, rồi normalize_skeleton → filter_valid_frames ở chế độ suy luận → Gaussian smoothing → nội suy 64 mốc → augment_features. Có 5 nhóm × 51, thêm 16 góc xương hợp lệ và 6 khoảng cách, tổng 277. Đầu vào float32 [1,64,277], lớp convolution đầu có weight [192,277,3], output [1,2]. SHA-256 chính xác của ba file có trong weights/SHA256SUMS.
3. P(Abnormal) lấy từ softmax ở index 1. Nếu xác suất đạt ngưỡng, confidence là P(Abnormal); nếu thấp hơn, confidence của Normal là 1−P(Abnormal). Ngưỡng là chính sách quyết định, vì vậy confidence của nhãn được chọn có thể dưới 50%. Khi đổi ngưỡng, áp dụng ở frame suy luận tiếp theo, kể cả frame dùng lại xác suất giữa hai stride.
4. Có điểm cần xác minh với bộ dữ liệu huấn luyện. BONE_PAIRS trong bộ tạo feature gốc có chỉ số 17 bị bỏ qua cho COCO-17; hàm normalize ưu tiên khớp 8 và 1, tương ứng khuỷu phải và mắt trái theo COCO. Mã cũng chuẩn hóa cả kênh score. Giữ những quy ước này để tái hiện feature của checkpoint. Shape đúng và suy luận thành công chưa xác minh được chuẩn ngữ nghĩa training. Muốn sửa cách mã hóa khớp cần đối chiếu dữ liệu huấn luyện và đánh giá lại.
5. Nhãn Abnormal bao hàm hành vi bất thường. Cảnh báo đỏ hiển thị **nghi ngờ té ngã**. Bộ đính kèm chưa cung cấp tập tham chiếu gắn nhãn dùng cho bản triển khai này để báo cáo độ nhạy, độ đặc hiệu hay hiệu chuẩn xác suất.

## Đồng thời và dữ liệu

Một process phục vụ nhiều HTTP thread; camera đọc liên tục vào đúng một slot, AI lấy frame gần nhất và bỏ qua backlog. Ảnh JPEG nén một lần phía Pi, gửi cùng metadata của chính frame đó; trình duyệt vẽ bbox, nhãn và skeleton. Dữ liệu lưu trong RAM bị giới hạn. Mỗi client chỉ yêu cầu frame mới và tạm ngừng khi tab ẩn. Khóa worker theo thư mục thiết bị và khóa ngắn khi công bố trạng thái. Camera lỗi thì giải phóng thiết bị và mở lại. Lỗi AI hiển thị trạng thái riêng, hệ thống tiếp tục đo cảm biến. Trạng thái cũ và mất tiếp xúc hiện thiếu giá trị.

Worker cảm biến đọc FIFO độc lập, giữ cửa sổ 8 giây. Hai bộ quản lý sự kiện đỏ/cam ghi SQLite bằng transaction. Servo và buzzer điều khiển ở worker riêng, hàng đợi email bền qua khởi động lại, worker Socket.IO chỉ phát tín hiệu yêu cầu cập nhật. Mọi tải dữ liệu sức khỏe và camera qua HTTP đều kiểm tra phiên. Video không được ghi xuống đĩa. Biểu đồ giữ tối đa 180 mẫu trong RAM và lịch sử sự kiện nằm trong SQLite.

**SMTP** dùng STARTTLS hoặc TLS ngầm định, timeout, retry lùi dần 5 giây đến 1 giờ. Mỗi sự kiện có tối đa một bản ghi email, một Message-ID cố định và địa chỉ người nhận tại thời điểm tạo. Người dùng có thể xem trạng thái chờ/gửi lại/đã gửi trong lịch sử. Nếu SMTP nhận thư rồi đường truyền đứt trước phản hồi cuối, hoặc process dừng giữa gửi và commit, SMTP có thể giao trùng. Việc xác nhận cảnh báo dừng còi cho sự kiện đó, không hủy thư đã vào hàng đợi. Thư đã gửi là máy chủ SMTP đã nhận.

**Phạm vi một hộ gia đình**. Mã mời ADMIN/VIEWER cấp quyền theo vai trò. Các tài khoản được mời cùng xem một camera và bộ chỉ số. Quản trị viên được đổi ngưỡng, email người thân, chọn lại mục tiêu hoặc xác nhận sự kiện. Người xem chỉ đọc và sửa hồ sơ cá nhân. Dùng mã mời độc lập, có thể xoay mã trong .env và khởi động lại để dừng cấp quyền bằng mã cũ. Mỗi lần đăng nhập tạo phiên lưu ở server, hết hạn sau 8 giờ. Logout thu hồi ngay token đó và đổi mật khẩu thu hồi các phiên khác. Đăng ký không tự cấp quyền qua thứ tự đăng ký.

**Giới hạn vận hành**. Xác nhận đỏ/cam tắt âm của sự kiện đó. Sự kiện đang diễn ra giữ cùng ID; trở lại bình thường liên tục 3 giây thì đóng. Đỏ ưu tiên ở còi và hiển thị đầu danh sách. Khi mất hình/mất tiếp xúc, dữ liệu không đủ để kết luận đã an toàn. Giữ cảnh báo đã mở; người trực có thể xác nhận. Servo giữ target đầu tiên dù người đó rời khung; khi ByteTrack cấp ID mới, quản trị viên chọn lại thủ công. ByteTrack có thể đổi lẫn ID khi che khuất và camera quay. MAX30100 chỉ phản ánh người đang chạm cảm biến, chưa có liên kết định danh giữa tín hiệu ngón tay và Track ID trong phòng.
