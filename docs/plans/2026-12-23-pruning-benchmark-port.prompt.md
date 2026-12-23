Hãy đọc kỹ toàn bộ bản thiết kế tại `docs/plans/2026-12-23-pruning-benchmark-port.md` (trong repo này). Mục A là các quyết định đã chốt với tôi, không được tự đổi.

Mục tiêu: chuyển logic benchmark chất lượng MVPruner + FastV từ repo 2B (`D:/AD/Visualize-InternVL2_5-2B`, chỉ đọc) sang repo này, chạy 4 config `mvpruner_153`, `mvpruner_76`, `fastv_153`, `fastv_76` trên toàn bộ 4.634 câu test, rồi chấm ACC offline. GPT score tôi tự chạy sau bằng `drivelmm_o1.judge`. Không đo thời gian, không xuất attention, không chấm BLEU, không chạy lại base.

Bắt buộc làm theo đúng 3 giai đoạn:

GIAI ĐOẠN 1 – VERIFY PLAN (chưa viết code)
1. Đọc lại thật kỹ code thật để kiểm từng điểm trong mục C, D, E và bảng số token của mục F:
   - `drivelmm_o1/` (model.py, runner.py, prompt.py, data.py, judge.py, judge_prompt.py, vision_cache/cache.py)
   - `drivelmm_o1/remote/` (modeling_internlm2.py, modeling_internvl_chat.py)
   - các file nguồn trong repo 2B mà mục E liệt kê
   - code gốc MVPruner ở `D:/AD/Repo_code/MVPruner/drivelmm-o1/`
2. Báo cáo từng điểm là "khớp" hoặc "lệch", kèm file:dòng.
3. Nếu có bất kỳ điểm nào lệch, mơ hồ, hoặc bạn thấy thiết kế chưa đúng: DỪNG LẠI, báo rõ và hỏi tôi. Không tự ý đổi thiết kế, không sang giai đoạn 2 khi tôi chưa trả lời.

GIAI ĐOẠN 2 – CODE (chỉ khi tôi đã duyệt kết quả giai đoạn 1)
- Chỉ tạo code mới: package mới, test mới, script mới như mục G. Không sửa bất kỳ file cũ nào trong `drivelmm_o1/`, `scripts/`, `tests/`.
- Nhánh này là orphan nên không import được package của repo 2B: chép logic sang và sửa cho hợp, ghi chú nguồn.
- Làm theo TDD: viết test trước, xem nó fail đúng lý do, rồi mới viết code.
- Trước khi bắt đầu, verify lại plan một lần nữa. Gặp chỗ không chắc thì hỏi, không đoán.

GIAI ĐOẠN 3 – VERIFY KẾT QUẢ
- Chạy và gửi output thật của mọi mục trong H: test CPU với model InternLM2 nhỏ, kiểm tokenizer thật trên đủ 4.634 prompt, `pytest` toàn repo (báo đúng tên các test lỗi), `git status` chỉ có file mới.
- Không được kết luận "xong" hay "đúng" khi chưa có output chứng minh. Cái gì chưa kiểm được (ví dụ phần GPU) thì ghi rõ là chưa kiểm.

Luôn luôn:
- Verify lại plan thật kỹ trước mỗi giai đoạn.
- Không tự quyết những gì không chắc chắn, không sửa những gì không được yêu cầu.
- Không commit, push, gọi API hay chạy GPU khi tôi chưa bảo.
