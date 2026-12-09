# VH-T64 V4 — Low FPS Recovery

## Bối cảnh và giới hạn

Người dùng báo tốc độ thực tế 1.5 FPS (~667 ms giữa hai kết quả AI). V3 xóa các timer xác minh khi khoảng cách pose vượt 0.50 s, dù camera vẫn có thể thu đủ hình. V4 ưu tiên giảm số lần chạy YOLOX và giữ bằng chứng trong khoảng thời gian hợp lệ. Đây là bản cải tiến thử nghiệm, không phải thiết bị y tế hoặc bảo đảm nhận diện mọi lần ngã.

## Thay đổi

- `ai/pipeline.py`: khi chỉ có một track rõ, ROI optical flow ổn định, có pose hợp lệ và không có sự kiện nghi ngã, có thể bỏ qua tối đa một lần detector. Pose là kết quả RTMPose trên ảnh thật. Quan sát được lưu tạm; chỉ đưa vào lịch sử khi lần detector tiếp theo xác minh lại cùng Track ID, không ghép lịch sử giữa người. Khung tạm không được phát cảnh báo đỏ. Với khung thay đổi nhanh, ưu tiên detector thật. Khôi phục tối đa một pose trung gian trên ảnh đã lưu, không chạy thêm YOLOX nếu flow hợp lệ. ROI redetection khi mất detector được giới hạn 2 giây giữa các lần thử. Replay đầy đủ của V3 mặc định tắt ở chế độ V4; có thể bật riêng để đối chứng.
- `ai/t64/motion_filter.py`: ở chế độ sparse giữ các quan sát liên tiếp trong khoảng <=0.80 s; giữ tiêu chí hình học, yêu cầu quan sát trung gian thật khi khoảng trống >0.35 s, yêu cầu ít nhất hai quan sát tư thế sau ngã. Mốc nhớ điểm cao là 1.1 s thay vì 0.65 s. Khi mất dấu/pose không hợp lệ, xóa các timer cần quan sát liên tục. Không giảm ngưỡng Fall.
- `ai/t64/decision.py`: khi hết cửa sổ xác minh, hiển thị thiếu dữ liệu, không kéo dài trạng thái xác nhận vô hạn. Tư thế ổn định với điểm cao nhưng không có sự kiện hạ nhanh không tự phát cảnh báo. Không tạo skeleton giả; vẫn sử dụng đúng hàm resampling T64 gốc.
- `services/runtime.py`, `frame_buffer.py`, `static/dashboard.js`: sửa pacing camera USB, đo tốc độ camera (laptop: tốc độ nhận frame tại Pi) riêng với tốc độ AI, lưu lịch sử tới 1.5 s cho scheduler, in tuổi kết quả; hiển thị lý do.
- `ai/t64/inference.py`, `scripts/benchmark_t64.py`: đo latency từng model, benchmark synthetic ảnh 640x480 và skeleton T64; không đo độ chính xác.
- `scripts/evaluate_fall_video.py`: xuất thêm số lần detector, pose-only và replay vào CSV.
- Ba file ONNX và `features.py` giữ nguyên; không thêm thư viện cho V4.

## Chạy trên Pi

Giải nén vào thư mục riêng, ví dụ `/home/pi/IoT/VH-T64_LowFPS_V4/VH-T64`. Dừng V3 trước khi sao chép `.env` và database. Không dùng hai chương trình live cùng lúc. Nếu `.env` chứa DATA_DIR tuyệt đối, kiểm tra để không vô tình dùng chung DB. Không chuyển `.env` lên GitHub hoặc gửi cho người khác.

```bash
cd /home/pi/IoT/VH-T64_LowFPS_V4/VH-T64
source /home/pi/IoT/VitalHorizon/.venv311/bin/activate
OLD=/home/pi/IoT/VH-T64_Fall_Recovery_V3/VH-T64
cp -n "$OLD/.env" .env
chmod 600 .env
if [ -d "$OLD/instance" ] && [ ! -e instance ]; then cp -a "$OLD/instance" .; fi
python scripts/preflight.py --models
python -m pytest -q
```

Benchmark khi app cũ đã dừng:

```bash
python scripts/benchmark_t64.py --threads 2
python scripts/benchmark_t64.py --threads 4
```

Chọn số luồng tốt hơn về median và p90 (không mặc định 4 nhanh hơn trên tất cả Pi). Bắt đầu 2 luồng. Dùng camera cố định, không xoay servo khi thử ngã; thử video có nhãn trước khi chạy với người thật.

```bash
AI_THREADS=2 VH_LOW_FPS=1 VH_FULL_REPLAY=0 VH_REPLAY=1 VH_ROI_REDETECT=1 VH_EVENT_CLIP=1 VH_TEMPORAL_SCORES=1 VH_TRACE_TRACKS=1 MODE=live python -u app.py 2>&1 | tee vh_v4_debug.log
```

Giao diện hiển thị AI FPS và Camera FPS. `VH_PERF`: `det_ms`, `pose_ms`, `classifier_ms` (lần gọi gần nhất), `det_calls`, `pose_only`, `pose_replay`, `capture_gap`. `VH_RATE`: capture_fps, ai_fps, age_ms. `VH_TRACK`: ID, số pose, xác suất, lý do chưa xác nhận. Đừng thay đổi cùng lúc nhiều tham số. Có thể A/B với `VH_LOW_FPS=0` để dùng scheduler/filter V3 (các thay đổi pacing và đo tốc độ vẫn giữ). `VH_FULL_REPLAY=1` cho phép replay thêm YOLOX khi flow không có, có thể tăng latency.

Đối chứng video (không kích hoạt email/còi):

```bash
VH_LOW_FPS=0 python scripts/evaluate_fall_video.py video_nga.mp4 --sample-fps 1.5 --csv v3.csv
VH_LOW_FPS=1 python scripts/evaluate_fall_video.py video_nga.mp4 --sample-fps 1.5 --csv v4.csv
```

CSV dùng thời gian video, không tái hiện độ trễ thực trên thiết bị; cần thử nhiều video dương và âm, kiểm tra false positives. Nếu camera/nguồn thực chỉ cung cấp 1.5 FPS, không thể phục hồi chuyển động chưa từng thu. Nếu AI vẫn 1.5 FPS, kết quả có thể vẫn thiếu dữ liệu, nhất là ngã quá nhanh, che khuất hoặc nhiều người. Không bảo đảm khôi phục mọi tracking hoặc báo đỏ khi classifier luôn cho điểm thấp. Với hệ thống chăm sóc người già, cần thêm phương án kiểm tra trực tiếp/cảnh báo dự phòng.

## Kiểm thử trong môi trường đóng gói

- 46 test độc lập thành công (gồm V3 và V4), 1 test bus MAX30100 bỏ qua do thiếu smbus2; test real ONNX không chạy do thiếu runtime. 
- 9 test pipeline mô phỏng thành công, dùng stub import ONNX và phép gán SciPy có dummy unmatched thay cho LAPJV trong môi trường kiểm thử. Các stub không có trong ZIP. Khi chạy Pi dùng `lap` và ONNX Runtime thật.
- Kiểm tra SHA-256 của 3 ONNX: OK. Chưa đo FPS thực hoặc đánh giá video có nhãn trên Pi; chưa chạy bộ test Flask do thiếu dependency. Không cam kết FPS cụ thể hoặc không bỏ sót.
