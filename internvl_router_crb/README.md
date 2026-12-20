# CRB · Generation NLL Layer 17

Mở [notebook Kaggle](../notebooks/kaggle_layer17_crb.ipynb), bật Internet và GPU, ưu tiên 2 × T4.
Gắn ba nguồn dữ liệu đã giải nén rồi chọn Run All.

- [Generation NLL](../docs/router-result/data-router-generation) gồm router_nll.json, manifest.json và export.json.
- [Projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector) cho tất cả các split.
- [Official attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) để xếp hạng token lúc generation.

Notebook tự tìm đường dẫn. Nếu có nhiều bản dữ liệu, đặt đường dẫn trong cell cấu hình.
Phần train không dùng attention map. Mã CRB được nhúng trong notebook. Setup tải benchmark
ở commit cc60b773 và áp dụng cùng các thay đổi Layer 17 như notebook train_four.

## Thiết kế

Dùng đúng split theo frame của Five router ablations, 27.313 / 3.412 / 3.413 câu.
E0 là text-only, E1 là CurveRouter self-attention với MP4. E2 và E3 khởi tạo từ E0 tốt nhất
với cùng seed, lịch batch và head cuối bằng 0. E2 cập nhật cả hai nhánh. E3 giữ text ở eval
và loại tham số text khỏi AdamW. So sánh E3 với E0 để đo mức cải thiện, với E2 để đo tác động của freeze.

## Đọc kết quả

Trong /kaggle/working/crb_layer17, offline_summary.csv chứa validation và internal test.
curves.png và pareto.png dùng cùng bố cục với Five router ablations. FLOPs chỉ tính matmul router
và LLM prefill. Kiểm tra mean_k và reached trước khi so sánh các chính sách ở mục tiêu 64.

- interventions.csv so sánh full và disabled. Với E2, disabled dùng text branch sau joint training.
- correction.csv dùng sai số của nhánh text tương ứng. Correlation để trống nếu một biến là hằng.
- shuffle_runs.csv lưu metric E0, full và shuffle trên cùng tập con cho từng seed.
  Shuffle theo câu hỏi và template yêu cầu khác log ghi hình. Template thay tham chiếu trong dấu
  ngoặc nhọn bằng cùng một placeholder. Xem coverage.csv và shuffle_summary.csv.
- official_comparison.csv chứa điểm generation trên 16.817 câu cho mỗi biến thể E2 và E3.

Để chạy tiếp ở phiên Kaggle mới, gắn thư mục output đầy đủ và đặt RESUME_ROOT tới crb_layer17.
ZIP rút gọn không chứa journal của các batch generation. Giữ nguyên cấu hình và phiên bản thư viện.

## Ba cell sau E8–E10

Mỗi file dưới đây tương ứng với một cell trong notebook. Copy toàn bộ file vào một cell
trong session Kaggle còn TRAIN, OUTPUT_ROOT và kết quả E0/E1. Các cell chạy độc lập.

1. [So sánh checkpoint](extras/01_checkpoints_cell.py) đọc best và latest của E0/E1/E8/E9/E10.
   Nếu E9 đã chọn epoch cuối thì chỉ đánh giá một lần. E8_RUN có thể trỏ đến thư mục hoặc ZIP E8–E10.
   Nếu thiếu latest của baseline thì bảng dùng best và ghi rõ mục bị thiếu.
   Chạy tiếp [Cell 1b](extras/01b_pareto_cell.py) để vẽ riêng 5 hình Pareto từ các logits của Cell 1.
   Mỗi hình so sánh best và latest trên validation và internal test với 40 giá trị λ.
   File `priority_1_pareto.zip` chứa 5 PNG và bảng `pareto_points.csv`.
2. [E11](extras/02_E11_cell.py) dùng một sigmoid gate chung cho cả 7 budget.
3. [E12](extras/03_E12_cell.py) dùng 7 gate như E8. Mỗi epoch hiệu chỉnh lambda từ
   prediction train theo policy gốc. Loss bổ sung dùng softmax với nhiệt độ 0.005,
   expected degradation và phạt 0.01 × (mean K / 64 − 1)². Hệ số tổng mặc định 1.
   Validation và test dùng lại quyết định rời rạc và hiệu chỉnh lambda riêng cho từng split.

Hai cell train lưu latest để resume và lưu riêng best_mse, best_bce, best_deg, best_cvar.
Tiêu chí chính là best_deg trên validation với mean K trong khoảng 64 ± 1. Dùng best_mse
để đối chiếu cùng tiêu chí với checkpoint gốc của E0/E1. Không chọn epoch dựa vào internal test.
Các file NPZ lưu cả raw residual, gate, residual sau gate, logits và K. Mỗi cell xuất ZIP riêng.
Sửa priority_common.py, priority_compare.py, priority_train.py hoặc cấu hình trong build.py
rồi build lại để đồng bộ ba file cell và notebook.

## Kiểm thử

Chạy `python internvl_router_crb/build.py` để tạo lại notebook sau khi sửa module.
Chạy `python -m pytest internvl_router_crb` để kiểm tra bản đóng gói.
Các test CPU train và journal cần PyTorch và PYTHONPATH trỏ tới SOURCE đã chuẩn bị như cell setup.

