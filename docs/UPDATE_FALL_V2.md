# VH-T64 Fall Recovery V2 – hướng dẫn cập nhật

## Phạm vi

Bản mã nguồn này dựa trên ZIP VH-vh-t64-raspberry-pi của người dùng (commit f98506f01043276233a199846a0c724ccaefa84f). Không đổi YOLOX-Tiny, RTMPose-Tiny, classifier ONNX T64, trọng số, preprocessing hay ngưỡng Fall lưu trong database. Giữ 64 mẫu tối đa và 5 quan sát khởi động như mã nguồn đầu vào; feature tensor vẫn 64 × 277.

- `ai/pipeline.py`: dùng lại tối đa một khung thật ở giữa hai lần inference nếu có một người, có dấu hiệu thay đổi nhanh và còn ảnh trong buffer; không nội suy skeleton mới. Tối đa một lần thử replay trong 0,70 giây theo capture timestamp. Nếu không đủ bằng chứng, vẫn báo mất dấu/chưa xác nhận. Không bảo đảm tăng FPS.
- `ai/bytetrack/byte_tracker_full.py`: hint Optical Flow chỉ hỗ trợ ghép một detection thật mạnh với một track duy nhất; không tạo detection giả hoặc trộn lịch sử ID khác.
- `ai/t64/decision.py`: quản lý từng sự kiện, giữ cảnh báo đã xác nhận qua score thấp/mất pose, re-arm khi quan sát lại tư thế thẳng ổn định. Xóa lịch sử khi không xác minh được tính liên tục; không xem mất dấu dài là bằng chứng ngã.
- `ai/t64/motion_filter.py`: giữ nguyên ngưỡng hình học, giới hạn thời gian, điều kiện trung gian khi FPS thưa và logic loại trừ nằm chậm. Nhánh điểm thời gian mới yêu cầu hai lần score cao trong 0,65s, cùng sự kiện và tư thế thấp duy trì ít nhất 0,26s; không tự báo ngã chỉ vì P cao. Mất dữ liệu, thay đổi ngưỡng hay không còn nằm thấp làm mất các điểm nhớ cũ. Đây là thay đổi điều kiện xác nhận score, cần thử nghiệm thực tế lại cả fall lẫn non-fall.
- `ai/t64/{optical_tracker,fall_event_memory,fall_state_machine}.py`, `services/frame_buffer.py`: module mới. Optical Flow là ước lượng có giới hạn 0,75 giây; không phải pose thật. Buffer tối đa 3 giây, 45 ảnh, 48 MiB, tùy điều kiện nào đến trước.
- `services/runtime.py`, `routes/web.py`: dùng luồng camera/AI có sẵn, tích hợp buffer cho Pi và laptop, xóa buffer khi đổi nguồn/quay servo. Bảo toàn sự kiện xác nhận ở khung replay. Cảnh báo đỏ chưa được người dùng xác nhận không tự đóng vì model trả Normal; sau xác nhận, cần 3 giây Normal hoặc mất track để đóng như chính sách cập nhật. Còi vẫn tuân theo logic `alarm_kind` cũ, ngừng với sự kiện đã ack.
- `static/dashboard.js`: khung dự đoán nét đứt, xác suất sự kiện phân biệt với score khung hiện tại.
- `tests/`: bổ sung kiểm thử; cập nhật test T64 cũ để phản ánh warmup 5 mẫu hiện có (trước đó test đòi 64 mẫu trong khi code chạy từ 5) và test episode cho chính sách ack. Giữ các bài test hình học cũ.

## Cập nhật trên Pi đang chạy VH-T64

Dừng chương trình web trước (Ctrl+C tại terminal chạy app; nếu dùng systemd, dừng đúng service của bạn). Không xóa hoặc di chuyển dự án đang chạy; file ZIP không chứa `.env`, database, venv hoặc trọng số.

Trên Windows PowerShell, chuyển tới Downloads và tải ZIP lên Pi:

```powershell
cd "$HOME\Downloads"
scp VH-T64_Updated.zip pi@192.168.1.5:/home/pi/IoT/
```

Đổi IP nếu Pi dùng IP khác. Trong terminal Pi:

```bash
cd ~/IoT/VH-T64
UPDATE_DIR=$(mktemp -d /tmp/vh-t64-update.XXXXXX)
BACKUP_DIR=$(mktemp -d "$HOME/VH-T64-backup.XXXXXX")
unzip -q ~/IoT/VH-T64_Updated.zip -d "$UPDATE_DIR"
printf 'Backup: %s\n' "$BACKUP_DIR"
rsync -av --backup --backup-dir="$BACKUP_DIR" \
    --exclude='.git' --exclude='.env' --exclude='instance/' \
    --exclude='.venv*/' --exclude='venv*/' --exclude='*.onnx' \
    --exclude='*.pth' --exclude='*.pt' \
    "$UPDATE_DIR/VH-T64/" ./
```

Không thêm `--delete`. Lệnh giữ nguyên trọng số, cấu hình cá nhân và dữ liệu. Thư mục backup lưu các file cũ bị thay đổi; ghi lại đường dẫn. Trước khi mở app kiểm tra:

```bash
cd ~/IoT/VH-T64
ls -lh ai/t64/models/*.onnx
python scripts/preflight.py --models
python -m pytest -q
```

Dùng Python từ venv đã kích hoạt (`.venv311` của VitalHorizon cũ nếu đó là venv đang dùng). Nếu thiếu pytest, `python -m pip install -r requirements-test.txt` khi có mạng; không nâng cấp thư viện đang hoạt động nếu không cần. Chỉ chạy sau khi preflight đạt. Dùng đúng lệnh khởi động cũ; theo README gốc:

```bash
VH_TRACE_TRACKS=1 MODE=live python app.py
```

Log `VH_TRACK` cho ID, gap, số skeleton, nhãn, score và lý do lọc; `VH_PERF` cho latency, số replay tích lũy, detections và tracks. Thử với camera cố định. Không thử bằng việc để người cao tuổi tự ngã; dùng video có sự đồng ý hoặc diễn tập an toàn với đệm và người hỗ trợ. So sánh nhiều lần ngã nhanh, nằm xuống từ từ, nằm ngủ, trở mình, ngồi/cúi, mất khung, nhiều người và quay servo. Không sử dụng để thay thế giám sát trực tiếp cho đến khi đã kiểm tra.

Nếu Pi quá tải, thử `VH_REPLAY=0 VH_TRACE_TRACKS=1 MODE=live python app.py` để tắt replay. Nếu muốn so sánh nhánh score cũ, dùng `VH_TEMPORAL_SCORES=0`; tùy chọn này không tắt các thay đổi tracking/FSM khác. Không tự giảm ngưỡng để ép cảnh báo.

Khôi phục các file cũ nếu cần (dừng app trước): `rsync -av "$BACKUP_DIR/" ~/IoT/VH-T64/` trong terminal còn biến BACKUP_DIR hoặc thay bằng đường dẫn đã ghi. Module mới còn lại không được import bởi code cũ; có thể xóa riêng sau khi xác minh bản backup. Nếu đã có cảnh báo hoặc dữ liệu mới, không ghi đè database.

## Kiểm thử trong môi trường soạn bản cập nhật

- 30 test trực tiếp: motion filter cũ, module mới, decision/runtime với pose/score tổng hợp và SQLite.
- 5 test logic cũ pass, 1 skip (thiếu smbus2), 2 deselected (thiếu model).
- 3 test pipeline tổng hợp pass với detector/classifier giả lập, kiểm tra ByteTrack bằng trình gán cặp SciPy thay LAPJV chỉ trong môi trường test. Shim không nằm trong ZIP; Pi phải dùng lap thật. Test mới kiểm tra trường hợp khung replay thật bổ sung được quan sát trung gian và cải thiện xác nhận trong mô phỏng.
- Chưa chạy test Flask/SocketIO (thiếu dependency), ONNX thực (không có file trọng số), camera, servo, MAX30100, còi và SMTP thực. Không có kết quả FPS hoặc độ chính xác trên Raspberry Pi.

Giới hạn: hoàn toàn không có bằng chứng chuyển động thì không thể phân biệt chắc chắn ngã với chủ động nằm. Không chuyển cảnh báo nghi ngờ thành cảnh báo đỏ chỉ để che lỗi thiếu dữ liệu. Bản này là bản tích hợp thử nghiệm, không phải hệ thống đã được xác nhận an toàn lâm sàng.
