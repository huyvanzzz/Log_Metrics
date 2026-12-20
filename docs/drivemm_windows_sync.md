# Đồng bộ DriveMM từ Colab về Windows

## Chạy nền toàn bộ 16.817 câu

Chế độ này cần một phiên L4 riêng tên `drivemm-full` đã được cấp trên Colab CLI.
File `run_drivemm_background.bat` không tự thuê GPU. Khi có phiên, mở file này một lần.
Máy Windows phải giữ kết nối mạng và không ở chế độ ngủ để đồng bộ và dừng phiên.
Không cần mở chat. Không chạy thêm `sync_drivemm.bat` cùng lúc vì tiến trình nền đã đồng bộ tự động.

- Trên Colab, tiến trình Python chạy độc lập sau khi SSH đóng. Nó tải dữ liệu, chọn batch, sinh câu trả lời, kiểm tra attention và chấm điểm.
- Trên Windows, xem `monitor_drivemm.bat` hoặc đọc `supervisor.log` và `supervisor.err` trong `attention_outputs/drivemm_full`.
- Khi đủ kết quả, máy Windows tạo `notebooks/drivemm_attention_report_full.ipynb` và 6 hình PNG/PDF. Tiến trình chỉ gửi lệnh dừng khi báo cáo đã tạo thành công và mã công việc, fingerprint, tên phiên, endpoint đều khớp.
- Nếu có lỗi, **kiểm tra phiên Colab ngay**. Phiên có thể tiếp tục tốn Compute Units. Khi tiến trình Windows đã thoát nhưng công việc trên Colab vẫn chạy, dùng `run_drivemm_background.bat --attach`. Nếu runtime đã mất, phải cấp phiên L4 mới cùng tên trước khi chạy lại. Tiến trình sẽ khôi phục các batch đã đồng bộ trước khi chạy tiếp. Số đo thời gian và đỉnh tài nguyên trên một runtime mới chỉ phản ánh phiên đó.

## Chỉ đồng bộ thủ công

Khi chạy attention qua SSH, mở một tiến trình đồng bộ riêng trên Windows sau khi đã tạo phiên Colab. Giữ tiến trình chạy đến khi đã tải đủ kết quả và metrics. Không cần mở monitor để đồng bộ.

```powershell
.\sync_drivemm.bat -s TEN_PHIEN
```

Nếu chỉ có một phiên, có thể nhấp đúp `sync_drivemm.bat`. Chương trình dùng Google Colab CLI tại `.cache/colab-cli/Scripts/colab.exe`, không tự cấp GPU. Nó tìm thư mục kết quả từ `/content/drivemm_attention/execution.json` do bước prepare tạo. Lệnh `colab exec` cần kernel rảnh, nên chạy worker độc lập qua SSH. Nếu đang chạy cell chờ trong kernel, đồng bộ có thể phải đợi cell kết thúc.

Mỗi 30 giây, chương trình tìm batch mới đã có receipt, đóng gói tối đa khoảng 24 MiB một lượt và tải bằng `colab download`. Nó kiểm tra SHA-256 của gói, receipt và attention trước khi ghi vào SQLite. Đóng cửa sổ đồng bộ chỉ dừng tải về. Mở lại để tiếp tục. Khi mất mạng, tiến trình tự thử lại. Các batch chưa đồng bộ có thể mất nếu Colab thu hồi runtime và không có bản sao trên Drive.

## Đọc kết quả

Thư mục mặc định là `attention_outputs/drivemm_full/`. Trong lúc chạy, xem `sync.json` hoặc dòng Windows sync trong `monitor_drivemm.bat`. Dự đoán của từng câu nằm ở cột `questions.prediction` trong `attention.sqlite`. Sau khi chấm điểm, `predictions.jsonl` và `metrics.json` cũng được tải về. Đợi `complete` trong `sync.json` bằng `true` trước khi dừng phiên.

Từ thư mục repo, dùng Python có NumPy để lấy một câu đã đồng bộ.

```python
from scripts.drivemm_sync import load_attention

maps = load_attention(0)
print(maps['last'].shape, maps['mean'].shape)
```

Mỗi mảng có dạng [layer, camera, patch]. Có thể truyền `folder='attention_outputs/drivemm_smoke8_synced'` để đọc 8 câu thử. Chỉ số camera theo thứ tự Front, Front-Left, Front-Right, Back, Back-Left, Back-Right.

## Khôi phục sau khi mất runtime

Trên phiên mới, tải lại model, cache và chạy prepare với cùng cấu hình. Trước khi launch worker, chạy lệnh sau từ Windows để khôi phục các batch đã nhận. Không chạy song song với tiến trình đồng bộ hoặc worker.

```powershell
.\sync_drivemm.bat -s TEN_PHIEN_MOI --restore
```

Chương trình kiểm tra fingerprint, giữ nguyên các file đã khớp và dừng khi có xung đột. Sau đó chạy lại worker và mở lại đồng bộ với tên phiên mới. Calibration có thể cần đo lại. Nếu chạy một cấu hình khác, chọn thư mục riêng bằng `--folder`.
