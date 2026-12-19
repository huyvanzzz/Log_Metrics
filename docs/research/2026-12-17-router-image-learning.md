# Ép router dùng ảnh bằng cách tách phần câu hỏi đã giải thích

**Kết luận ngắn.** Router không học ảnh vì câu hỏi là đường tắt dễ học: nó khiến phần ảnh bị "đói" gradient, không phải vì kiến trúc không nhìn thấy ảnh. Tài liệu mô tả đúng hiện tượng này, kể cả trên dữ liệu in-distribution. Vì vậy hướng khớp nhất là **thay đổi thủ tục học** để mọi gradient còn lại buộc phải giải thích phần phụ thuộc ảnh. Xếp hạng: (1) học phần dư sau nhánh chỉ-câu-hỏi, giữ cả hai nhánh lúc suy luận; (2) đường giám sát riêng cho ảnh (đầu phụ đơn phương thức); (3) bắt đường ra đi qua ảnh bằng cấu trúc (điều biến nhân kiểu FiLM); (4) chính quy hoá chống nhớ frame, chỉ là hỗ trợ. Attention tầng 17 khả thi về kỹ thuật nhưng chưa có bằng chứng sẽ ép được dùng ảnh. Lưu ý: **không nguồn nào thử đúng bối cảnh của ta** (hồi quy, ~2M tham số, joint-attention, test in-distribution). Phần lớn bài báo là phân loại. Thứ hạng dưới đây là xếp theo độ khớp cơ chế, tức là giả thuyết. Quy ước: **[Đo]** số đo của ta, **[Nguồn]** sự thật từ bài báo (số là số của bài báo), **[GT]** giả thuyết/suy luận của báo cáo này.

## 1. Đề bài và cơ chế

**[Đo]** Hoán ảnh giữa các hàng không đổi deg (2.908 so với 2.909%). Hoán câu hỏi làm deg lên 4.04%, tệ hơn K64 cố định (3.24%). EMAP cho câu hỏi 97–99% phương sai logit, ảnh 0.1–1.3%. IG gán cho ảnh 6–12% dù có 384 token ảnh so với ~23 token câu hỏi. [CLS] ở lớp cuối chú ý ảnh 45–62% nhưng đầu ra gần như không đổi theo ảnh. Trong khi đó, với cùng một câu hỏi, 51–77% phương sai nhãn nằm giữa các ảnh, nhưng R² của router chỉ ~0.02 (K≤16) và ~0 (K≥64). Router overfit từ epoch 4. MSE và soft-BCE cho kết quả như nhau.

Từ đó rút ra ba điều. Một: thông tin ảnh có trong nhãn, nên lỗi nằm ở việc học. Hai: lý do không phải do mất cân bằng số token. Trong MLLM, text át ảnh vì token ảnh loãng làm loãng attention ([When Language Overrules, 2025](https://arxiv.org/html/2508.10552v1)), còn ở ta token ảnh nhiều hơn mà vẫn bị bỏ qua. Ba: attention vào ảnh không có nghĩa là dùng ảnh. Hướng chẩn đoán này khớp với VisiPruner, nơi che 10% token được chú ý nhiều nhất hầu như không đổi kết quả, nhưng đó là lớp 1–2 của LLM, không phải router ([VisiPruner, 2025](https://arxiv.org/html/2510.17205v1)).

**[Nguồn]** Tài liệu giải thích hiện tượng bằng tối ưu hoá, không phải bằng dung lượng. SGD dựa hoàn toàn vào đặc trưng đơn giản nhất và bỏ qua đặc trưng khó hơn nhưng vẫn có tính dự đoán, kể cả trên cùng phân phối ([Shah et al., The Pitfalls of Simplicity Bias in Neural Networks, 2020](https://arxiv.org/abs/2006.07710)). Đặc trưng dễ nhưng yếu có thể chặn đặc trưng khó nhưng mạnh hơn ([Hermann & Lampinen, 2020](https://arxiv.org/abs/2006.12433)). Gradient starvation: loss giảm nhờ một tập con đặc trưng nên phần còn lại không được học ([Pezeshki et al., 2020](https://arxiv.org/abs/2011.09468)). Mạng đa phương thức dựa vào một modality ([Wu et al., Characterizing and overcoming the greedy nature of learning in multi-modal DNNs, 2022](https://arxiv.org/abs/2202.05306)) và overfit nhanh hơn mạng đơn phương thức, mỗi modality overfit một tốc độ ([Wang, Tran, Feiszli, What Makes Training Multi-Modal Classification Networks Hard?, CVPR 2020](https://arxiv.org/abs/1905.12681)). Với fusion bằng self-attention đơn, modality được ưu ái nhận attention cao hơn và encoder còn lại nhận ít gradient hơn, thành một vòng tự củng cố ([RollingQ, 2025](https://arxiv.org/html/2506.11465v1)). Kiến trúc đơn thuần cũng không phải cứu cánh: single-stream và dual-stream cho kết quả tương đương khi kiểm soát chặt ([Bugliarello et al., Multimodal Pretraining Unmasked, 2021](https://arxiv.org/html/2011.15124)).

**[GT]** Overfit từ epoch 4 khớp với việc router chuyển sang nhớ frame (3,055 frame × ~9 hàng) thay vì học tương tác ảnh×câu hỏi. Không có nguồn cho việc này; cần chẩn đoán riêng. Mục tiêu cũng không phải "cân bằng cho bằng nhau": câu hỏi hợp lệ dự đoán phần lớn nhãn, và bài về cân bằng cho thấy ép cân bằng tuyệt đối có thể thấp hơn baseline ([BalanceBenchmark, 2025](https://arxiv.org/html/2502.10816v4)). Mục tiêu là lấy lại phần phương sai phụ thuộc ảnh.

## 2. Các hướng, xếp theo độ khớp

### Hướng 1. Học phần dư sau nhánh chỉ-câu-hỏi (dạng RUBi / PoE / GGE cho hồi quy)

**Ý tưởng.** Huấn luyện nhánh f_q chỉ từ câu hỏi. Nhánh ảnh+câu hỏi g học phần f_q chưa giải thích: với MSE là ŷ = f_q + g và g khớp y − f_q; với soft-BCE là cộng logit. **Giữ cả hai nhánh khi suy luận** vì test in-distribution.

**Chuỗi lập luận.** [Đo] Câu hỏi chiếm 97–99% và 51–77% phương sai nhãn trong cùng câu hỏi nằm giữa các ảnh, nên phần dư sau f_q chính là phần phụ thuộc ảnh. → [Nguồn] Họ phương pháp này làm giảm gradient trên phần mà nhánh chỉ-câu-hỏi đã giải thích, để mô hình chính trả giá cho phần còn lại. Clark et al. huấn luyện nhánh thiên lệch trước rồi đặt mô hình chính vào ensemble ([Don't Take the Easy Way Out, EMNLP 2019](https://arxiv.org/abs/1909.03683)). RUBi gắn nhánh chỉ-câu-hỏi làm mask sigmoid ([RUBi, 2019](https://arxiv.org/abs/1906.10169)). GGE fit mô hình chính vào gradient âm của loss tại ensemble thiên lệch, giống gradient boosting ([Greedy Gradient Ensemble, ICCV 2021](https://arxiv.org/abs/2107.12651)). Clark xử lý đầu ra đa nhãn như từng sigmoid độc lập, về toán tương đương soft-BCE. → [GT] Dạng hồi quy (fit phần dư của MSE) là suy luận; không bài nào kiểm tra hồi quy. Ta chọn hướng này vì nó đánh thẳng vào cơ chế "shortcut hút gradient" ở mục 1.

**Giữ độ chính xác in-distribution.** [Nguồn] Các phương pháp trừ shortcut đều mất điểm in-distribution: RUBi trên VQA v2 val 63.10 → 61.16; Learned-Mixin+H giảm ~7 điểm (CF-VQA báo cáo); GGE thấp hơn UpDn ~4.5 điểm. Các cách giữ độ chính xác có trong tài liệu: confidence regularisation ([Utama et al., Mind the Trade-off, ACL 2020](https://arxiv.org/abs/2005.00315)) và PoE+CE với weak learner ([Sanh et al., ICLR 2021](https://arxiv.org/abs/2012.01300)). Giữ cả hai nhánh lúc suy luận là suy luận của ta; chưa bài nào kiểm chứng.

**Rủi ro.** (a) Nếu f_q fit in-sample thì phần dư co về 0 và g mất tín hiệu, giống "empty error set" của JTT. Có thể phải dùng dự đoán out-of-fold theo frame; **không có nguồn nào thử** (GT). (b) g có thể học g(x)=0 và nuốt shortcut vào mô hình chính; Clark báo cáo điều này "sometimes occurs". (c) Phần dư có thể là nhiễu không học nổi từ token pool=2 với 3,055 frame; R²≈0 hiện tại không phân biệt được hai khả năng.

**Chẩn đoán cho thấy hiệu quả.** Within-question R² (phải tăng khỏi ~0), perceptual score ảnh (khỏi ~0.05), EMAP image share, rồi deg.

### Hướng 2. Đường giám sát riêng cho ảnh (đầu phụ đơn phương thức + modality dropout)

**Ý tưởng.** Thêm đầu hồi quy phụ từ token ảnh (và, nếu cần, một đầu chỉ từ câu hỏi), có loss riêng, bỏ khi suy luận. Che modality kia bằng cách zero biểu diễn (cách xây của ta, không phải của DGL). Đầu phụ học chính nhãn d của từng hàng; **không** gom hàng theo frame hay theo câu hỏi (sẽ không tổng quát nên bị loại).

**Chuỗi lập luận.** [Đo] Ảnh chỉ 0.1–1.3% và overfit từ epoch 4. → [Nguồn] Wang et al. cho thấy mạng đa phương thức overfit nhanh hơn, dropout/early stopping/pretraining không tự giải quyết, và Gradient Blending gán trọng số loss đơn phương thức theo tỉ lệ overfit; số của bài trên Kinetics: naive 71.7, G-Blend 74.7. DGL (Disentangled Gradient Learning, ICCV 2025) cắt gradient của loss đa phương thức về encoder rồi thay bằng gradient của loss đơn phương thức (theo trang tóm tắt; chi tiết cơ chế chưa kiểm chứng) ([Wei, Luo, Luo, 2025](https://arxiv.org/abs/2507.10213)). CGGM là phương pháp duy nhất trong ghi chú có kiểm chứng hồi quy: CMU-MOSI MAE 0.952 → 0.915 (chưa kiểm chứng qua tóm tắt), nhưng là late fusion ([Guo et al., 2024](https://arxiv.org/html/2411.01409)). → Vì sao đúng: đường ảnh nhận tín hiệu sửa lỗi riêng, không bị gradient của câu hỏi lấn át.

**Rủi ro.** Đầu chỉ nhìn ảnh chỉ học được phần phụ thuộc ảnh không cần câu hỏi, chứ chưa chắc học tương tác ảnh×câu hỏi. Ta chưa biết trong 51–77% kia bao nhiêu là hiệu ứng frame và bao nhiêu là tương tác (xem mục 5). Dropout một modality có thể làm lệch sang modality còn lại và giảm độ chính xác khi đủ input ([Dai et al., CVPR 2024](https://arxiv.org/abs/2403.04245)). Các phương pháp scale gradient (OGM-GE, AGM) có báo cáo về việc Adam triệt tiêu hệ số scale và bộ lọc tham số trở thành no-op với transformer (giai thoại từ GitHub issues, không kiểm soát); nên dùng loss phụ thay vì scale gradient. Với backbone transformer, mức tăng của các phương pháp cân bằng chỉ ~0.5–3 điểm trong các bảng đã đọc (suy luận từ bảng của [Re-learning, ECCV 2024](https://arxiv.org/abs/2407.09705)).

**Chẩn đoán.** Perceptual score ảnh, EMAP image share, IG share; within-question R² nếu đường ảnh có học tương tác.

### Hướng 3. Bắt đường ra đi qua ảnh bằng cấu trúc (điều biến nhân kiểu FiLM / Hadamard, hoặc đọc ra từ token ảnh)

**Ý tưởng.** Cho câu hỏi tạo γ, β điều biến đặc trưng ảnh rồi mới pool; hoặc đọc đầu ra bằng attention-pooling trên token ảnh với query từ câu hỏi, để đường đi thẳng từ câu hỏi ra đầu ra chỉ còn là offset nhỏ. Rẻ tham số, nằm trong ngân sách <4M.

**Chuỗi lập luận.** [Đo] [CLS] chú ý ảnh 45–62% nhưng đầu ra không phụ thuộc ảnh, nghĩa là có đường đi mà ảnh không đi qua. → [Nguồn] Ở FiLM, thay γ bằng trung bình huấn luyện làm độ chính xác giảm 65.4% (số của bài trên CLEVR), tức điều biến nhân thực sự gánh tải ([Perez et al., FiLM, AAAI 2018](https://ar5iv.labs.arxiv.org/html/1709.07871)). Ở MCB, attention đặt trên concat+FC không hơn không dùng attention, còn trên đặc trưng nhân thì +2.67 điểm (số của bài) ([Fukui et al., 2016](https://arxiv.org/html/1606.01847v3)). → [GT] Cấu trúc làm cho "dùng ảnh" trở thành điều kiện cần, thay vì tuỳ chọn.

**Vì sao xếp thứ 3.** Chuỗi trên chỉ chứng minh điều biến nhân là "load-bearing" khi đã được dùng, chứ không chứng minh nó chữa được hiện tượng bỏ qua ảnh. Tài liệu quy lỗi cho cạnh tranh trong tối ưu, nên đổi kiến trúc đơn lẻ là cược yếu: single/dual-stream tương đương (Bugliarello), early fusion vẫn có thiên lệch text ở MLLM. Dữ liệu cũng cách xa: CLEVR ~700K bộ so với 27k hàng của ta. Một biến thể có cơ sở khớp hơn là sửa vòng phản hồi attention–gradient của self-attention fusion (RollingQ, ICML 2025; số CREMA-D 48.8 → 51.9 chưa kiểm chứng qua tóm tắt; là phân loại).

**Rủi ro.** Thêm dung lượng phía ảnh có thể nhớ nhãn theo frame (GT). Chênh lệch dưới ~1 điểm là nhiễu: độ lệch chuẩn theo seed ~0.3 trong Bugliarello, và nên báo cáo nhiều seed. Jabri et al. cho thấy concat+MLP đơn giản vẫn cạnh tranh trên Visual7W ([2016](https://ar5iv.labs.arxiv.org/html/1606.08390)).

**Chẩn đoán.** Perceptual score ảnh (hoán ảnh) và EMAP; ở FiLM chính phép thử "thay γ bằng trung bình" là mẫu cho việc kiểm tra router có dùng ảnh.

### Hướng 4. Chống nhớ frame bằng chính quy hoá và đánh trọng số theo phần dư (độ tin thấp, chỉ hỗ trợ)

**Ý tưởng.** L2 mạnh hoặc dừng sớm; nhất quán kiểu R-Drop (MSE giữa hai lần dropout); che nhẹ một phần token ảnh nhưng giữ nhãn; spectral decoupling (phạt chuẩn đầu ra); tăng trọng số hàng có phần dư lớn so với f_q (tương tự JTT/LfF).

**Chuỗi lập luận.** [Đo] Overfit từ epoch 4, mỗi frame ~9 hàng. → [Nguồn] Group DRO ở mạng quá tham số hoá chỉ hiệu quả khi có L2 lớn hơn hoặc early stopping, tăng 10–40 điểm worst-group (số của bài) ([Sagawa et al., 2019](https://arxiv.org/abs/1911.08731)). JTT tăng trọng số mẫu mô hình ERM huấn luyện ngắn đã dự đoán sai ([Liu et al., 2021](https://arxiv.org/abs/2107.09044)). Spectral decoupling phạt chuẩn logit đầu ra; số của bài: Colored MNIST 23.7% → 68.4%; λ lớn có thể hại hiệu năng IID ([Gradient Starvation](https://ar5iv.labs.arxiv.org/html/2011.09468)).

**Rủi ro.** Chỉ giải quyết nửa "nhớ frame", không bảo đảm dùng ảnh. Mọi bài đều là phân loại, và bài về hồi quy giả tương quan nói rằng các nghiên cứu hiện có chủ yếu tập trung vào phân loại (theo tóm tắt; ý "JTT/LfF/GroupDRO không tổng quát hoá trực tiếp" chưa kiểm chứng) ([Shortcut to Nowhere, 2026](https://arxiv.org/abs/2606.01723)). Cả frame-level dropout lẫn việc nhóm batch theo frame đều không có nguồn (chưa kiểm chứng). Hướng này nên coi là điều kiện đi kèm cho hướng 1–3, không phải lời giải riêng.

**Chẩn đoán.** Epoch tại điểm tối ưu và khoảng cách train–val của deg; within-question R².

## 3. Attention tầng 17 làm mục tiêu phụ: khả thi nhưng chưa hứa hẹn

**Kết luận.** Khả thi về kỹ thuật; **chưa có bằng chứng** nó ép router dùng ảnh. Đây là hướng điều kiện, thứ yếu.

**Tiền lệ [Nguồn].** Hai bài huấn luyện mạng nhỏ bắt chước attention/giải thích của LLM offline (dạng loss như KL chưa kiểm chứng qua tóm tắt), và cả hai báo cáo cắt tỉa token cạnh tranh. Bài 2026 dự đoán attention tầng giữa từ embedding ảnh và câu hỏi trước LLM; theo trang tóm tắt: LLaVA-NeXT-7B giữ 97.5% hiệu năng với 5.56% token thị giác (con số 98.1% ở 64 token trên LLaVA-1.5 chưa kiểm chứng) ([Learning to Predict Middle-Layer Attention in MLLMs for Visual Token Pruning, arXiv 2608.06411](https://arxiv.org/html/2608.06411); chỉ đọc trang tóm tắt). Bài khác (ICLR 2026) dùng mạng tích chập nhỏ học ánh xạ từ attention lớp đầu của LLM sang kết quả giải thích (explainability); con số 97.4% ở 50% token chưa kiểm chứng ([Task-Related Token Compression, arXiv 2506.01097](https://arxiv.org/html/2506.01097v2)). Cả hai **không có ablation** "có/không có distillation" và không kiểm tra liệu mạng học thật sự có dùng ảnh hay chỉ dùng prior vị trí/câu hỏi. Vậy tiền lệ chỉ chứng minh mục tiêu fit được.

**Lý do hợp lý [GT].** Theo mô tả dữ liệu trong ghi chú, nhãn d_k đo chất lượng mất khi giữ top-K token theo chính xếp hạng attention đó, nên attention là nguyên nhân của biến thiên nhãn. Vector dày cũng chứa nhiều thông tin hơn 7 giá trị; đầu phụ đặt trên token ảnh đã pool (384 = 6 camera × 64 ô) buộc từng token có biểu diễn riêng theo ảnh.

**Rủi ro chính [Nguồn].** Attention thô chứa phần lớn không phụ thuộc ảnh: bias vị trí không phụ thuộc nội dung ([Attention Debiasing for Token Pruning, 2025](https://arxiv.org/html/2508.17807v2)); bản đồ trung bình của InternVL tập trung ở rìa (chưa kiểm chứng; tóm tắt D2Pruner chỉ nói importance có thiên lệch vị trí mạnh) ([D2Pruner, 2025](https://arxiv.org/html/2512.19443v2)); các sink token hút attention nhưng bỏ đi gần như không đổi đầu ra ([Visual Attention Sink, ICLR 2025](https://arxiv.org/abs/2503.03321), mức tóm tắt). Mạng có thể giảm KL chỉ bằng prior vị trí×loại câu hỏi, đúng thất bại hiện tại. Trong VQA, giám sát attention thuần tuý cho lợi ích nhỏ (+0.15% trên VQA v2, chỉ thấy snippet, chưa kiểm chứng) ([Qiao et al., 2017](https://arxiv.org/abs/1709.06308)); hiệu quả lớn hơn đến từ giám sát gắn với quyết định ([HINT, ICCV 2019](https://arxiv.org/abs/1902.03751)). Ngoài ra, pool 2×2 từ 256 xuống 64 ô có thể làm lệch xếp hạng top-K quyết định nhãn; không nguồn nào bàn việc pool mục tiêu (GT).

**Điều kiện để đáng làm [GT].** (1) Phần dư của attention sau khi trừ trung bình vị trí và trung bình theo loại câu hỏi còn phương sai đáng kể và có cấu trúc không gian. (2) Pool 256→64 giữ được cấu trúc top-K. (3) Loss đặt trên mục tiêu đã khử prior (kiểu A/A_bias của D2Pruner) hoặc có trọng số trên phần dư. (4) Thành công được đo bằng perceptual score/EMAP, không bằng KL.

## 4. Hướng bị loại và lý do

| Hướng | Lý do loại |
|---|---|
| CSS, HINT, SCR, Mutant | Cần chú thích đối tượng, human attention hoặc mask từ/đối tượng; phá ràng buộc "router tổng quát, không đặc trưng dataset". CSS còn mất 1.74 điểm VQA v2 ([CSS, CVPR 2020](https://arxiv.org/abs/2003.06576)). |
| Hoán ảnh giữ nhãn; mixup khác câu hỏi; cặp bổ sung kiểu VQA v2; Self-supervised VQA | Nhãn phụ thuộc cả ảnh lẫn câu hỏi nên hoán ảnh làm sai nhãn; mixup khác câu hỏi không có nhãn xác định (suy luận); hai hướng cặp cùng câu hỏi/khác ảnh vi phạm ràng buộc pair loss ([Goyal et al., 2016](https://arxiv.org/abs/1612.00837); [Zhu et al., IJCAI 2020](https://arxiv.org/abs/2012.11528)). |
| OGM-GE, PMR, Re-learning, G2D | Dựa trên softmax/prototype lớp hoặc teacher đơn phương thức, không có dạng hồi quy; scale gradient bị Adam triệt tiêu theo báo cáo giai thoại; ở nhiễu/modality yếu thấp hơn baseline trong nhiều bảng. |
| LfF, JTT dạng gốc | Khái niệm "dự đoán sai/GCE" gắn với phân loại; JTT cần tập val có nhãn nhóm. |
| Loại bỏ nhánh câu hỏi lúc suy luận; Q-Adv với λ lớn | Test in-distribution: câu hỏi là dự đoán hợp lệ (hoán câu hỏi làm deg lên 4.04%). Adversary tước thông tin loại câu hỏi ([Ramakrishnan et al., NeurIPS 2018](https://arxiv.org/abs/1810.03649)). |
| Contrastive decoding (ảnh thật vs ảnh thay) | Ở thời điểm suy luận, dùng cặp ảnh; chỉ thấy snippet, chưa kiểm chứng. |
| Remix, ReBias (HSIC) | Remix lắp lại batch (đụng ràng buộc dữ liệu cặp) và thử với ResNet fusion muộn; ReBias cần mô hình thiên lệch thiết kế sẵn, chưa đọc đủ. |
| Đầu ordinal/CORAL, đơn điệu, ranking theo ngân sách | Không có bằng chứng cải thiện việc dùng ảnh; AVG-LLaVA dùng ranking nhưng không có ablation về dùng ảnh ([AVG-LLaVA, 2024](https://arxiv.org/html/2410.02745)). |
| Chỉ đổi single-stream ↔ dual-stream | Bugliarello: hai loại ngang nhau khi kiểm soát. |
| Lọc nhãn kiểu Q-Zoom | Nhãn đã được người dùng coi là đúng. |

## 5. Điểm chưa chắc và câu hỏi cho người dùng

1. **Hiệu ứng frame hay tương tác?** Trong 51–77% phương sai nhãn giữa các ảnh (cùng câu hỏi), bao nhiêu là trung bình frame (dùng chung cho cả ~9 câu hỏi của frame) và bao nhiêu là tương tác ảnh×câu hỏi? Điều này quyết định đầu ảnh ở hướng 2 có đủ không. Chưa đo.
2. **Phần dư có học được không?** Nếu thông tin ảnh trong token pool=2 với 3,055 frame vốn ít, mọi hướng đều sẽ có trần thấp. Không nguồn nào đo trần này trong bối cảnh của ta.
3. **Tính tổng quát:** mọi mục tiêu gom hàng theo frame hoặc theo câu hỏi đã bị loại. Với hướng 1, nếu dự đoán của f_q cần out-of-fold thì cách chia fold (ngẫu nhiên theo hàng hay theo frame) phải được bạn chọn; không có nguồn.
4. **Giữ cả hai nhánh lúc suy luận** (hướng 1) là suy luận của chúng tôi; mọi nguồn đều bỏ nhánh thiên lệch, do test lệch phân phối. Điều này chưa được kiểm chứng.
5. **Mức tin của nguồn.** Đã mở lại trang tóm tắt của các bài chính (Shah, Hermann & Lampinen, Pezeshki, Clark, RUBi, GGE, Wang et al., Wu et al., FiLM, Sagawa, JTT, Utama và các bài 2024–2026): tên bài, tác giả, năm đều đúng. Số liệu và chi tiết cơ chế nào ghi "chưa kiểm chứng" là do trang tóm tắt không nêu. Số trong các bài 2026 (ví dụ arXiv 2608.06411, 2606.01723) được đọc qua công cụ tóm tắt, và mã arXiv dải 2605–2610 do công cụ tìm kiếm trả về, chưa xác minh tác giả/venue. Các mục đánh dấu "chưa kiểm chứng" (ví dụ Qiao +0.15%, Visual Attention Sink, contrastive decoding, kết quả "early fusion không thiên lệch" của Zhang et al.) chỉ thấy snippet hoặc tóm tắt. Giá trị dropout rate và trọng số loss không có số thực hành được kiểm chứng. Không tìm được OpenReview review hay Reddit.
6. **Gain nhỏ so với nhiễu.** Mọi cải thiện dưới ~1 điểm nên được lặp qua nhiều seed.
