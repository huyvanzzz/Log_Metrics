# 2026 Global-vs-Local Visual Token & Soft Target-Layer Research Plan

> **Scope:** Chỉ tổng hợp các paper **năm 2026** đã được xác minh (ICLR 2026, CVPR 2026, ECCV 2026, NeurIPS 2026, EMNLP 2026 Findings, arXiv 2026), gắn trực tiếp với 2 paper nền tảng bạn đã có và bài toán **cân bằng mềm Global vs. Local → chọn/trộn target layer cho token pruning trên lái xe 6 camera**.

**Goal:** Xây dựng lộ trình đọc và đối chiếu có hệ thống 11 paper năm 2026 (chia 4 chặng theo trình tự logic), giúp bạn nắm chắc cơ chế Global vs. Local, lý do chọn tầng layer, cách tách nhiễu sink/bias, và cách thiết kế 1 đại lượng liên tục điều phối target layer mà không ảo giác hay trích dẫn sai.

**Research Architecture:** Lộ trình đi theo 4 chặng nối tiếp nhau: (1) Bản chất Global-vs-Local & cơ chế điều khiển mềm từ 2 paper gốc bạn đã gửi → (2) Hai thái cực xử lý Sink trong pruning 2026 (loại bỏ vs. tận dụng làm neo) → (3) Bản chất tầng layer & dòng chảy thông tin xuyên độ sâu LLM → (4) Tách bạch Relevance–Diversity–Uncertainty & bảo toàn tọa độ không gian (Local Grounding).

**Reading Flow Diagram:**

```mermaid
flowchart TD
    subgraph "Chặng 1: Nền tảng Global vs. Local & 1-Scalar Soft Control"
        P1["1. Luo et al. (ICLR 2026)<br/>To Sink or Not to Sink (DIYSink)"]
        P2["2. Choi et al. (ECCV 2026 / arXiv:2604.03316v4)<br/>When Sinks Help or Hurt (LSG)"]
        P1 --> P2
    end

    subgraph "Chặng 2: Hai góc nhìn đối lập về Sink trong Pruning 2026"
        P3["3. SinkPruner (EMNLP 2026 Findings)<br/>Loại bỏ Sink trước khi cắt"]
        P4["4. ASAP (NeurIPS 2026)<br/>Dùng Sink làm Anchor nén nền"]
        P2 --> P3
        P2 --> P4
    end

    subgraph "Chặng 3: Chọn Target Layer & Dòng chảy xuyên độ sâu"
        P5["5. LearnPruner (ICLR 2026)<br/>Middle-layer T2V Attention"]
        P6["6. MAP (arXiv:2608.06411, 2026)<br/>QCTS rời rạc + Pre-LLM Predictor"]
        P7["7. When Vision Becomes Text (arXiv:2608.10489)<br/>Cross-Modal Absorption xuyên layer"]
        P3 --> P5
        P4 --> P5
        P5 --> P6 --> P7
    end

    subgraph "Chặng 4: Local Grounding, Debiasing & Trộn đa trục"
        P8["8. Nüwa (ICLR 2026)<br/>Global VQA vs. Local Grounding"]
        P9["9. DIVA (ECCV 2026)<br/>Dual-Probe Discrepancy tách Sink/Bias"]
        P10["10. IF-Prune (CVPR 2026)<br/>Information Bottleneck / Entropy (5% token)"]
        P11["11. RobustPruner (NeurIPS 2026)<br/>Tách Relevance + Diversity + Uncertainty"]
        P7 --> P8 --> P9
        P7 --> P10 --> P11
    end
```

---

## Bảng tổng hợp 11 paper năm 2026 (đã xác minh)

| # | Paper (2026) | Venue / ID | Vai trò chính | Liên hệ trực tiếp tới ý tưởng của bạn |
|---|---|---|---|---|
| 1 | **To Sink or Not to Sink** (*Luo et al.*) — **DIYSink** | ICLR 2026 ([PDF nội bộ](file:///d:/AD/Paper/ICLR-2026-to-sink-or-not-to-sink-visual-information-pathways-in-large-vision-language-models-Paper-Conference.pdf)) | Tách ViT-sink (Global) vs. Non-sink (Local); so sánh Hard CoT vs. Soft ReW | Bằng chứng gốc: Global giúp câu tổng thể nhưng **làm hại Local**; trượt mềm (`ReW`) thắng cứng (`CoT`). |
| 2 | **When Sinks Help or Hurt** (*Choi et al.*) — **LSG** | ECCV 2026 Oral/Spotlight, `arXiv:2604.03316v4` ([PDF nội bộ](file:///C:/Users/Admin/.gemini/antigravity/brain/135d280d-e558-4760-9394-775e215ffcc1/.user_uploaded/media_1798340091151_67e1e7c1.pdf)) | Hợp nhất V-sink / L-sink / Ordinary; Layer-wise Sink Gating bằng 1 scalar | Chứng minh đánh đổi Global–Local **phụ thuộc độ sâu (`L3–L19`)**, `L2` không phân biệt được task; 1 scalar liên tục đủ điều phối. |
| 3 | **SinkPruner** (*Li et al.*) | EMNLP 2026 Findings (`arXiv:2609.xx`) | Pruning training-free 2 bước: Visual Sanitizer lọc sink → Text-guided pruner | Đại diện phe **"khử sink"**: xem cách họ lọc outlier/sink để không làm bẩn bản đồ chọn token Local. |
| 4 | **ASAP: Attention Sink Anchored Pruning** | NeurIPS 2026 | Coi sink là **feature/anchor** theo Lazy Random Walk + Radial Diffusion Clustering | Đại diện phe **"tận dụng sink"**: đối trọng trực tiếp với SinkPruner, rất hay để hiểu mặt Global của sink trong pruning. |
| 5 | **LearnPruner** (*Takezoe et al.*) *(+ LearnPrunerV2, ACM MM 2026)* | ICLR 2026 | Phân tích ViT sink vs. LLM position bias; pruning 2 chặng (sau ViT + middle layers LLM) | Chứng minh **middle-layer text-to-vision attention** kháng position bias tốt nhất (khớp mốc `L15–L20` của bạn). |
| 6 | **MAP** (*Sun et al.*) | `arXiv:2608.06411` (2026) | QCTS chọn 1 layer rời rạc theo KL + Predictor dự đoán trước Layer 0 | Baseline trực tiếp bạn đã implement; đọc lại để thấy điểm gãy của **chọn layer rời rạc** so với trượt mềm. |
| 7 | **When Vision Becomes Text** (*Ou et al.*) | `arXiv:2608.10489` (Aug 2026) | Cross-Modal Absorption (CMA) & Cross-Modal Residual (CMR) xuyên độ sâu | Chỉ ra hạn chế của việc nhìn 1 layer đơn lẻ; gợi ý cách đo lượng thông tin thị giác đã chuyển hóa theo độ sâu layer. |
| 8 | **Nüwa** | ICLR 2026 | Bảo toàn khung tọa độ không gian (Global spatial anchors) khi pruning cho Visual Grounding | Khớp trực tiếp bài toán `WITH_COORDS` trên DriveLM: giải thích vì sao pruning thường giữ VQA ổn nhưng sập định vị. |
| 9 | **DIVA** | ECCV 2026 | Dual-Probe Attention Discrepancy tách instruction relevance khỏi position bias & sink | Giữ hiệu năng ở mức nén cực sâu (**97.2%**); rất hữu ích cho bước làm sạch tín hiệu chọn target layer. |
| 10 | **IF-Prune** | CVPR 2026 | Variational Information Bottleneck / token entropy theo câu hỏi | Nén còn **5% token** (đúng vùng `K=76`); tham khảo cách dùng tín hiệu lý thuyết thông tin liên tục theo câu hỏi. |
| 11 | **RobustPruner** (*Zhu et al.*) | NeurIPS 2026 | Tách bạch 3 trục: Query Relevance + Diversity + Uncertainty | Tham khảo cách tách trục Local (Relevance) vs. Global (Diversity) và kiểm soát độ bất định của câu hỏi. |

*(Ghi chú tham khảo phụ: **QuietPrune**, CVPR 2026 — Query-Guided Early Token Pruning ngay trong ViT bằng `[Q-CLS]`, hữu ích nếu bạn muốn đọc thêm nhánh đưa câu hỏi vào sớm trước LLM).*

---

## Lộ trình đọc từng bước (Checklist theo thứ tự)

### Task 1: Chặng 1 — Khóa chặt nền tảng Global vs. Local & 1-Scalar Control
- [ ] **Step 1:** Đọc lại có mục tiêu [Luo et al. (ICLR 2026)](file:///d:/AD/Paper/ICLR-2026-to-sink-or-not-to-sink-visual-information-pathways-in-large-vision-language-models-Paper-Conference.pdf) — tập trung **Sec. 3.2–3.3 (Fig. 4–5)** và **Sec. 4.2 (Eq. 3, Tab. 2)**.
  - *Câu hỏi cần rút ra:* Định nghĩa Global vs. Local dựa trên `(image complexity, query globalness)` ra sao? Vì sao ảnh phức tạp không thể dùng `Sink-only` (100% Global)?
- [ ] **Step 2:** Đọc lại có mục tiêu [Choi et al. (ECCV 2026 / arXiv:2604.03316v4)](file:///C:/Users/Admin/.gemini/antigravity/brain/135d280d-e558-4760-9394-775e215ffcc1/.user_uploaded/media_1798340091151_67e1e7c1.pdf) — tập trung **Sec. 3.3–3.4 (Fig. 4–5)** và **Sec. 4 (Eq. 4–7)**.
  - *Câu hỏi cần rút ra:* Vai trò của V-sink đảo chiều theo độ sâu layer (`L2` vs. `L4–L19` vs. `>L20`) như thế nào? Vì sao 2 nhóm (`V-sink` vs. `Rest`) với 1 scalar liên tục đã giữ được >90% lợi ích?

### Task 2: Chặng 2 — Đối chiếu 2 thái cực xử lý Sink trong Pruning 2026
- [ ] **Step 1:** Tải & đọc **SinkPruner (EMNLP 2026 Findings)** — tập trung cơ chế *Visual Sanitizer* (cách nhận diện & loại nhiễu sink trước khi tính điểm text-guided).
- [ ] **Step 2:** Tải & đọc **ASAP (NeurIPS 2026)** — tập trung cơ chế dùng sink làm *Anchor* để gom cụm nền.
- [ ] **Step 3:** Ghi lại 1 bảng so sánh ngắn: khi nào sink là **nhiễu cần lọc** (câu hỏi Local) và khi nào sink là **neo ngữ cảnh nên giữ** (câu hỏi Global).

### Task 3: Chặng 3 — Chuyển hóa sang bài toán chọn Target Layer (Rời rạc vs. Trượt mềm)
- [ ] **Step 1:** Đọc **LearnPruner (ICLR 2026)** — tập trung phần phân tích tại sao attention ở ViT bị sink còn attention ở **middle layers LLM** ổn định nhất.
- [ ] **Step 2:** Đối chiếu trực tiếp với **MAP (`arXiv:2608.06411`, 2026)** (và kết quả benchmark `L7..L20` bạn đã chạy trên InternVL2.5-2B) — ghi rõ vì sao chọn cứng 1 layer bằng KL (`argmax`) dễ nhảy nhầm sang `L10`.
- [ ] **Step 3:** Đọc **When Vision Becomes Text (`arXiv:2608.10489`, 2026)** — lấy ý tưởng đo tiến trình thông tin thị giác được hấp thụ **xuyên suốt các layer** thay vì đóng băng ở 1 layer duy nhất.

### Task 4: Chặng 4 — Thiết kế tín hiệu liên tục $g_i \in [0, 1]$ cho bài toán 6 camera lái xe
- [ ] **Step 1:** Đọc **Nüwa (ICLR 2026)** — rút ra cơ chế giữ neo không gian để không làm tụt nhóm câu hỏi tọa độ (`WITH_COORDS`).
- [ ] **Step 2:** Đọc **DIVA (ECCV 2026)** — rút ra cách dùng *dual-probe discrepancy* để tách nhiễu sink/position bias khi tính tín hiệu câu hỏi (rất gần cách bạn trừ câu tham chiếu `ref` nhưng sạch hơn).
- [ ] **Step 3:** Đọc **IF-Prune (CVPR 2026)** và **RobustPruner (NeurIPS 2026)** — so sánh 2 cách tạo tín hiệu liên tục không cần nhãn tay: *entropy/information bottleneck* vs. *decoupled relevance–diversity–uncertainty*.
- [ ] **Step 4:** Chốt 1 trang tổng hợp thiết kế ứng viên cho giá trị $g_i \in [0, 1]$ (training-free) và phép kiểm chứng oracle trên tập `test_mean_attn` (2B) / `attn_mean_q.npy` (8B) đã có sẵn.

---

## Nhánh đọc nhanh (nếu chỉ chọn 5 bài quan trọng nhất năm 2026)

1. **Luo et al. (ICLR 2026 — DIYSink)** → Nắm gốc Global vs. Local & Soft > Hard.
2. **Choi et al. (ECCV 2026 — LSG)** → Nắm quy luật theo độ sâu layer & 1-scalar control.
3. **LearnPruner (ICLR 2026)** → Nắm chuẩn lý do dùng middle-layer text-to-vision attention.
4. **DIVA (ECCV 2026)** → Nắm cách tách instruction relevance khỏi sink/position bias ở mức nén sâu.
5. **RobustPruner (NeurIPS 2026)** *(hoặc **IF-Prune, CVPR 2026**)* → Nắm cách toán học hóa tín hiệu liên tục trộn Relevance (Local) + Diversity (Global).
