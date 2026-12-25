---
name: paper-faithful-repro
description: Tái lập (re-implement) một phương pháp từ paper (pruning, benchmark, TPE, predictor...) đúng như paper viết, đối chiếu với code chính thức và dữ liệu gốc. Dùng khi cài một baseline mới, khi kiểm tra một cài đặt có giống paper/code gốc không, khi trả lời "họ làm thế nào / dữ liệu của họ là gì", hoặc khi kết quả lạ cần soát lại thuật toán.
---

# Tái lập phương pháp đúng theo paper

Mục tiêu: cài đặt **giống hệt paper**, minh bạch từng chỗ lệch, và không bao giờ khẳng định điều chưa kiểm tra.
Người dùng nói tiếng Việt; trả lời và viết tài liệu bằng tiếng Việt.

## Nguyên tắc cứng

1. **Paper thắng code.** Paper và code chính thức khác nhau thì làm theo paper. Chỉ dùng code ở chỗ paper không nói.
   Paper mơ hồ hoặc tự mâu thuẫn ("potentially", hai chỗ nói khác nhau) thì **hỏi người dùng**, không tự chọn.
   Người dùng có thể quyết định khác (ví dụ "theo code") — khi đó ghi rõ "theo code gốc" kèm vị trí, **không ghi lý do
   kiểu "cho nhanh"** nếu người dùng không nói thế.
2. **Phân biệt đã kiểm tra và suy luận** trong mọi câu về paper, code, dữ liệu:
   - Đã kiểm tra: nêu nguồn cụ thể (`file:dòng`, mục/bảng/phương trình của paper, lệnh đã chạy và kết quả).
   - Suy luận: nói rõ "mình suy ra từ X, chưa kiểm tra" **ngay trong câu đó**, không để cuối bài.
   - Không có nguồn thì không được viết như sự thật.
3. **Hỏi trước khi code.** Chỉ viết code dự án khi người dùng bảo. Gặp lựa chọn trong lúc code thì dừng lại hỏi.
4. **Không tự ý đổi thiết lập của paper** (bỏ một số hạng, đổi cách lấy mẫu, đổi số lần chạy...) dù thấy hợp lý hơn.
   Nếu thấy cần đổi, đề xuất và chờ người dùng quyết.
5. **Trả lời đúng câu được hỏi.** Hỏi "cắt thẳng 500–1000 trên file train" thì chỉ đưa số của đúng cách đó, không kèm
   cách khác người dùng không hỏi.
6. **Gặp câu mơ hồ thì hỏi lại** (ví dụ "trong output" là in ra chat hay tạo file?), không đoán rồi làm.

## Quy trình

### Bước 1. Thu thập nguồn — đủ, không bỏ sót
- **Paper**: đọc bản đầy đủ gồm phụ lục (bảng siêu tham số, thiết lập thí nghiệm thường nằm ở phụ lục). Ghi lại số
  mục/bảng/dòng cho mọi chi tiết dùng đến.
- **Code chính thức**: clone **đầy đủ lịch sử**, không dùng bản shallow:
  ```bash
  git clone <repo>            # hoặc nếu đã clone --depth 1:
  git fetch --unshallow
  git log --all --oneline
  git log --all --name-status --format="%h %ad %s" -- "*.json" "*.jsonl" "*data*"
  ```
  File dữ liệu, config, checkpoint thường bị **xóa ở commit sau** nhưng vẫn còn trong lịch sử
  (`git show <commit>:<path> > file`).
- Liệt kê **mọi** file trong repo (không cắt `| head` khi đang tìm file dữ liệu), kể cả thư mục `scripts/`.
- **Pipeline dữ liệu**: nếu paper/README trỏ sang repo khác (ví dụ DriveLM `challenge/`), tải các script tạo dữ liệu
  và đọc phần `__main__` để biết **file đầu vào thật** (ví dụ `extract_data.py` đọc `train_sample.json` — tên đầu ra
  `test_llama.json` không có nghĩa là tập test).
- Phân biệt rõ **model** và **dữ liệu** (ví dụ DriveMM là model; dữ liệu là DriveLM).

### Bước 2. Bảng đối chiếu paper ↔ code ↔ cài đặt của mình
Trước khi code, lập bảng cho từng chi tiết:

| Chi tiết | Paper (vị trí) | Code gốc (file:dòng) | Mình làm | Nguồn quyết định |
|---|---|---|---|---|

Gồm ít nhất: dữ liệu và cách lấy mẫu (ngẫu nhiên hay cắt, từ train hay test, seed), hàm mục tiêu/điểm (các số hạng,
trọng số, câu nào chấm metric nào), siêu tham số (bảng phụ lục), tầng/vị trí áp dụng, khởi tạo (ngẫu nhiên hay
argmax), dtype, số lần chạy, cách chuẩn hóa ngân sách, những đoạn code bị tắt (`if False`, cờ `Use_x = False`,
dòng bị comment) — **code có mà không chạy thì không phải là "code làm vậy"**.
Đưa bảng cho người dùng xem các chỗ lệch và hỏi những chỗ cần quyết.

### Bước 3. Cài đặt
- Ghi nguồn của từng tham số ngay trong code/docstring (paper mục X / code gốc file:dòng / người dùng chọn).
- Viết test so với **bản chép nguyên văn** hàm của code gốc (cả FP32 và dtype thực tế như FP16).
- Cố định seed ở mọi chỗ ngẫu nhiên mình kiểm soát; ghi rõ chỗ nào code gốc không có seed.

### Bước 4. Tài liệu
Viết/cập nhật `docs/setup/<method>.md` (tiếng Việt): cách setup trên Kaggle (input, cell, tham số, smoke rồi full,
chạy tiếp qua version, lỗi hay gặp) và thuật toán đủ chi tiết để soát với paper (từng bước kèm mục/phương trình,
công thức đúng như code, vị trí trong code, nguồn từng tham số, bảng lệch so với paper kèm lý do, test nào kiểm tra
bước nào). Cập nhật `docs/setup/README.md`.

### Bước 5. Khi kết quả lạ
Trước khi kết luận "thuật toán sai" hay "kết quả cao bất thường":
1. Đối chiếu lại từng dòng với code gốc + chạy test so khớp.
2. Kiểm tra pipeline: đúng số câu, đúng số token giữ, đúng cache/export khớp nhau.
3. Đặt mốc so sánh: model đầy đủ, uniform/ngẫu nhiên, đoán theo đa số (majority).
4. Nói rõ phương pháp nào là oracle (dùng thông tin của chính câu hỏi/model đầy đủ) và phương pháp nào không.
5. Xin số liệu/link thật trước khi giải thích; không đoán nguyên nhân khi chưa thấy kết quả.

## Các lỗi mình đã mắc (đừng lặp lại)

| # | Lỗi | Hậu quả | Cách tránh |
|---|---|---|---|
| 1 | Nói như chắc chắn rằng Prune2Drive tìm TPE trên câu A/B/C/D, trong khi chỉ suy ra từ `drive_nni.py` + `convert_data.py`, chưa thấy dữ liệu thật | Người dùng hiểu sai, rất bực | Nguyên tắc 2: gắn nhãn suy luận ngay trong câu |
| 2 | Clone repo Prune2Drive dạng shallow, rồi kết luận "`test_llama.json` không được public" | Sai: file có trong commit `91396f7`, bị xóa ở `a483218`; mất nhiều vòng trao đổi dùng dữ liệu thay thế | Bước 1: luôn `git fetch --unshallow` và tìm trong `git log --all` trước khi nói "không có" |
| 3 | Tìm file bằng `find ... \| head`, bỏ sót `scripts/test_llama_eval.json` | Kết luận "repo không có dữ liệu" | Không cắt danh sách khi đang tìm file |
| 4 | Suy từ **tên file** `test_llama.json` rằng họ chạy TPE trên tập test (trái paper) | Sai: script tạo file đọc `train_sample.json` | Đọc script tạo ra file, không suy từ tên |
| 5 | Gọi dữ liệu là "của DriveMM" | Nhầm model với dữ liệu | Bước 1: tách model / dữ liệu / pipeline |
| 6 | Tự chọn chạy TPE riêng cho từng ngân sách và bỏ số hạng phạt λ mà không hỏi | Trái paper, trái yêu cầu "giống họ nhất" | Nguyên tắc 1 và 4 |
| 7 | Lấy trọng số reward, bỏ λ, tầng cắt theo code thay vì paper | Người dùng yêu cầu làm lại theo paper | Nguyên tắc 1; bảng đối chiếu ở Bước 2 |
| 8 | Được hỏi thống kê "cắt thẳng 500–1000 trên file train" lại đưa thêm số của tập lấy ngẫu nhiên | Người dùng phải nhắc nhiều lần | Nguyên tắc 5 |
| 9 | Coi đoạn code bị tắt (`Use_redundancy = False`) như thể code gốc dùng | Hiểu sai cách tỉ lệ được áp dụng | Bước 2: kiểm tra code có thật sự chạy |
| 10 | Ghi lý do "cho nhanh" cho một quyết định người dùng bảo ghi là "theo code" | Người dùng phải sửa | Nguyên tắc 1: ghi đúng nguồn người dùng nêu |
| 11 | Hiểu "viết file .md trong output" là in ra chat, không tạo file, cũng không hỏi | Người dùng phải hỏi lại 3 lần | Nguyên tắc 6 |

Thêm lỗi mới vào bảng này mỗi khi bị người dùng sửa.
