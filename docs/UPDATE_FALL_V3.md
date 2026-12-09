# VH-T64 Fall Recovery V3 — triển khai trên Raspberry Pi

## Nguồn và phạm vi
- Nền: VH-T64_Updated.zip (bản V2 của dự án Pi).
- Ba file ONNX sao chép nguyên byte từ Thu_camera_FSACNN_T64_Windows (2).zip; tất cả SHA-256 khớp với bản Linux. features.py giống bản Windows.
- Không kèm `.env`, thư mục `instance`, venv, hoặc trọng số legacy .pth/.pt; T64 live không dùng chúng.
- Giữ YOLOX-Tiny, ByteTrack, RTMPose-Tiny COCO17 và FSA-CNN, preprocessing 64×277, ngưỡng cấu hình (mặc định 0,85 nếu DB mới), logic hạ nhanh/tư thế nằm cũ. Không đổi các worker SpO2/email/GPIO. Servo hiện điều khiển tay như V2, không tuyên bố tự động bám người.

## Triển khai (Pi)
Dừng web cũ (Ctrl+C hoặc dừng service). Tải `VH-T64_Fall_Recovery_V3.zip` từ Windows lên `~/IoT/` (ví dụ `scp VH-T64_Fall_Recovery_V3.zip pi@192.168.1.5:/home/pi/IoT/`). Sau đó:

```bash
cd /home/pi/IoT
mkdir -p VH-T64_V3
unzip -n VH-T64_Fall_Recovery_V3.zip -d VH-T64_V3
cd VH-T64_V3/VH-T64
source /home/pi/IoT/VitalHorizon/.venv311/bin/activate
which python
sha256sum -c ai/t64/models/SHA256SUMS
```

Sao chép cấu hình từ bản đang chạy (ví dụ dưới là V2, nếu bạn thực sự chạy bản gốc thì đổi OLD thành `/home/pi/IoT/VH-T64`). Không in nội dung `.env` ra màn hình chia sẻ.

```bash
OLD=/home/pi/IoT/VH-T64_Updated/VH-T64
# Nếu bản V2 không có .env, chọn bản thực sự có cấu hình.
ls -ld "$OLD" "$OLD/.env"
cp -n "$OLD/.env" .env
chmod 600 .env
# Chỉ sao chép instance khi ứng dụng cũ đã dừng và thư mục mới chưa tồn tại.
if [ -d "$OLD/instance" ] && [ ! -e instance ]; then cp -a "$OLD/instance" .; fi
```

Nếu `.env` chứa `DATA_DIR`, kiểm tra riêng và chỉnh nó đến bản sao DB nếu không muốn dùng chung dữ liệu. Không chạy hai tiến trình đồng thời dù chúng có DB riêng. Nếu cài mới hoàn toàn: `python scripts/setup_env.py` và cấu hình .env tại Pi. Không gửi secret lên chat/GitHub.

```bash
python -m pip check
python scripts/preflight.py --models
python -m pytest -q
```

Môi trường Pi đang dùng chung với dự án cũ: chỉ cài phụ thuộc bị thiếu sau khi kiểm tra, không nâng cấp đại trà. Nếu thiếu pytest, `python -m pip install 'pytest>=8,<10'`. Nếu thiếu ONNX Runtime, dự án yêu cầu 1.20.1 cho Python 3.11, Pi OS 64-bit. Không dùng thư viện .venv Windows.

```bash
VH_REPLAY=1 VH_ROI_REDETECT=1 VH_EVENT_CLIP=1 VH_TEMPORAL_SCORES=1 VH_TRACE_TRACKS=1 MODE=live python app.py
```

Truy cập 127.0.0.1:8000 qua port-forward của VS Code. Với camera laptop, dùng giao diện web và giữ camera cố định khi thử.

## V3 thay đổi gì?
- ROI: nếu YOLOX toàn ảnh không phát hiện và Optical Flow tin cậy một track duy nhất, thử detector thật trên crop mở rộng; yêu cầu score >= 0,45, đúng một ứng viên và IoU >= 0,35 với ROI ước lượng; tối đa một lần thử mỗi 0,35 giây. Không sinh detection/skeleton giả. Khung cũ chỉ hiển thị nét đứt tối đa 0,5 giây.
- Clip sự kiện: khi bộ lọc đã quan sát hạ nhanh, score toàn cửa sổ dưới ngưỡng, thử lại classifier trên đoạn quan sát quanh anchor (>=6 mẫu thật, >=0,4 giây, khoảng cách liên mẫu <=0,5 giây). Cùng preprocessing, cùng threshold; vẫn cần bộ lọc hạ nhanh + tư thế nằm + điều kiện score/thời gian cũ. Không huấn luyện lại. Điểm clip mới có thể thay đổi phân bố xác suất; phải đo báo giả, không bảo đảm độ chính xác.
- Không gán Normal chỉ vì mất quan sát giữa đứng và nằm; đánh dấu thiếu dữ liệu đến khi thấy lại tư thế đứng/ngồi thẳng ổn định. Không phát cảnh báo đỏ từ thiếu dữ liệu đơn độc. Báo đỏ đã lưu vẫn phải được xác nhận theo cơ chế DB V2.
- `VH_ROI_REDETECT=0` hoặc `VH_EVENT_CLIP=0` tắt riêng hai chức năng thử nghiệm; `VH_REPLAY=0` nếu CPU quá tải. So sánh trên cùng video trước khi chọn cấu hình. Log `VH_PERF` có số lần replay/ROI; `VH_TRACK` có score toàn cửa sổ và score clip.

## Kiểm tra video (không kích hoạt còi/email)
```bash
python scripts/evaluate_fall_video.py /path/to/video.mp4 --csv fall_all.csv
python scripts/evaluate_fall_video.py /path/to/video.mp4 --sample-fps 3 --csv fall_3fps.csv
VH_EVENT_CLIP=0 VH_ROI_REDETECT=0 python scripts/evaluate_fall_video.py /path/to/video.mp4 --sample-fps 3 --csv fall_baseline.csv
```
CSV ghi nhãn, score, ID, lý do, độ trễ. Đọc toàn chuỗi thời gian, đối chiếu nhãn thật của từng clip. Timestamps giả định FPS cố định, `--sample-fps` mô phỏng tốc độ bỏ mẫu không phải benchmark Pi live. Số ID có FALL không phải số sự kiện hoặc accuracy. Dùng video có sự đồng ý; không yêu cầu người cao tuổi diễn cảnh ngã. Nên kiểm thử video có sẵn, ngã nhanh/chậm, nằm ngủ, đứng-ngồi-nằm, trở mình, che khuất, nhiều người, ánh sáng yếu và camera chuyển động. Nếu thiếu dữ liệu, cần kiểm tra người thật trực tiếp.

## Kiểm thử khi đóng gói
- SHA256: 3/3 khớp. features.py giống bản Windows nguyên byte.
- 39 passed, 1 skipped (smbus2 chưa có), 1 deselected (suy luận ONNX thật) trên Linux x86-64: motion filter, decision, event memory, optical flow, buffer, logic DB/PPG, V3 clip/mất quan sát.
- 5 passed pipeline mô phỏng: detector/classifier fixtures, LAPJV thay bằng SciPy assignment tương đương cho ca kiểm thử; shims chỉ dùng ở môi trường test ngoài dự án, không đóng gói.
- Không chạy được full Flask tests hoặc ONNX inference thật do môi trường đóng gói không có các phụ thuộc, pip không tìm được gói. Không tuyên bố đã chạy trên Pi. Kiểm tra thực tế bằng lệnh preflight và pytest trên Pi.
- Unit test không chứng minh khả năng phát hiện mọi ca ngã hoặc duy trì tỷ lệ báo giả cũ trên người thật. Đây là nguyên mẫu giám sát bổ trợ, không thay thế người chăm sóc/thiết bị cấp cứu được kiểm chứng. Ngã và chủ động nằm nhanh có thể khó phân biệt bằng một camera, kể cả khi có model tốt.
