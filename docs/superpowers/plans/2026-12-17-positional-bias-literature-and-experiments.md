# Positional Bias, Visual Attention Sinks & Registers in VLM Token Pruning — Literature & Research Plan (2024–2026)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to execute the verification tasks in Part 3 step-by-step. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tổng hợp có chọn lọc các paper 2024–2026 phân tích trực tiếp cơ chế và tác dụng (tích cực lẫn tiêu cực) của *positional bias / attention sink / register tokens* trong LLM & VLM token pruning, từ đó xây dựng kế hoạch thực nghiệm chuẩn mực để kiểm chứng dứt khoát vai trò của chúng trên `InternVL2.5-2B` (6-cam DriveLM, $K=64/1536$ trước block 0).

**Architecture:** Kế hoạch chia 3 phần: (1) Bảng tổng hợp có lọc chặt **11 paper 2024–2026** (chỉ giữ paper đáp ứng trực tiếp 4 tiêu chí nghiên cứu, loại bỏ toàn bộ paper không liên quan), (2) Phân tích đối chiếu mâu thuẫn lý thuyết & khoảng trống nghiên cứu so với hiện tượng thực nghiệm `L17 > L16 / L15_priortr_s`, và (3) Lộ trình thực nghiệm kiểm chứng theo đúng phương pháp luận của các paper top (từ phân tích CPU 0-GPU đến ablation kiểm soát trên Kaggle T4×2).

**Tech Stack:** `InternVL2.5-2B` (24-layer InternLM2, 6 cam × 256 = 1,536 visual tokens), `attention.npy`, `prior_q.npy`, `projected.npy`, `predictions.jsonl`, Python (`numpy`, `scipy`, `matplotlib`, `pytest`).

## Global Constraints

- **Strict Paper Filtering:** Chỉ giữ lại các paper **2024–2026** trả lời trực tiếp ít nhất 1 trong 4 tiêu chí: (C1) cơ chế chức năng của sink/register/massive activations, (C2) khi nào giữ vs khử positional bias/sink trong VLM token pruning, (C3) khác biệt pre-LLM vs middle-layer pruning, (C4) phương pháp thực nghiệm chứng minh nhân quả.
- **Zero Legacy Edits:** Không sửa bất kỳ package hay file cũ nào trong repo (`internvl_benchmark/`, `internvl_lora/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_sum24/`, `internvl_router/`, `json/`, `router/`).
- **No Auto-Commit:** Không tự commit/push trừ khi người dùng yêu cầu.
- **Dialectical Rigor:** Mọi kết luận phải gắn với bằng chứng thực nghiệm cụ thể; không khẳng định suy đoán chưa đo.

---

## Part 1: Curated Literature Matrix (2024–2026 — 11 Verified Papers)

### Nhóm A — Chứng minh vai trò **TÍCH CỰC / CHỨC NĂNG CẦN THIẾT** của Sink, Massive Activations & Registers (5 papers)

| # | Paper (Authors, Venue, Year) | Tiêu chí đáp ứng | Phát hiện cốt lõi về tác dụng | Phương pháp chứng minh chuẩn mực (Methodology) |
| :--- | :--- | :---: | :--- | :--- |
| **A1** | **Vision Transformers Need Registers** — Darcet et al., *ICLR 2024 (Oral)* | C1, C3, C4 | Các patch norm cực cao ở nền/viền ViT tự phát làm **global information aggregator** (tái tạo tốt toàn ảnh, mất thông tin cục bộ). | Đo phân bố $L_2$ norm theo vị trí 2D + linear probing tái tạo thông tin toàn ảnh vs cục bộ từ outlier tokens. |
| **A2** | **Massive Activations in Large Language Models** — Sun et al., *COLM 2024* | C1, C4 | Massive activations (tại `<bos>` / delimiter) hoạt động như **implicit bias terms** cố định điều hướng self-attention; xóa chúng gây sập năng lực mô hình. | Causal intervention: thay/zero các chiều massive activations hoặc thêm explicit attention bias token để kiểm chứng tương đương. |
| **A3** | **When Attention Sink Emerges in Language Models: An Empirical View** — Gu et al., *ICLR 2025 (Spotlight)* | C1, C4 | Attention sink sinh ra trực tiếp từ ràng buộc chuẩn hóa softmax + tối ưu hóa; đổi sang unnormalized sigmoid attention thì sink biến mất. | Perturbation kiến trúc (softmax vs sigmoid/unnormalized attention) & theo dõi sự hình thành sink trong quá trình pre-training. |
| **A4** | **Why do LLMs attend to the first token?** — Barbero et al., *COLM 2025* | C1, C4 | Chứng minh cả lý thuyết lẫn thực nghiệm rằng attention sink là **van xả chống over-mixing / rank collapse** trong Transformer sâu khi xử lý chuỗi dài. | Đo tốc độ hội tụ biểu diễn / rank collapse khi có vs không có sink token qua chiều sâu layer và độ dài ngữ cảnh. |
| **A5** | **Not Errors but Guardians: Understanding Sink Tokens in Multimodal LLMs** — Liang & Cai, *ICLR 2026 (OpenReview)* | C1, C2, C4 | Khác với text LLM (nơi value vector của sink gần như rỗng), trong **MLLM**, **value vector của system/prompt sink mang ngữ nghĩa thật và bảo vệ suy luận đa bước**; đề xuất *SPEAR* giữ nguyên sink nhưng tái phân bổ attention thừa sang visual tokens. | **Value-Vector Zeroing / Knock-out** trên sink tokens để đo mức sụp đổ reasoning đa bước + so sánh MLLM vs text-only LLM. |

### Nhóm B — Phân tích **TÁC HẠI / XUNG ĐỘT** của Positional Bias & Visual Sink trong VLM Token Pruning (6 papers)

| # | Paper (Authors, Venue, Year) | Tiêu chí đáp ứng | Phát hiện cốt lõi trong VLM Token Pruning | Giải pháp & Phương pháp kiểm chứng |
| :--- | :--- | :---: | :--- | :--- |
| **B1** | **See What You Are Told: Visual Attention Sink in Large Multimodal Models** — Kang et al., *ICLR 2025* | C1, C2, C4 | Phát hiện **Visual Attention Sink** trong MLLM (tương đồng massive activations): một số visual token nhận attention cực cao dù không liên quan câu hỏi; **loại bỏ chúng không làm giảm chất lượng**. | Ablation loại bỏ visual sink + **Visual Attention Redistribution (VAR)** chuyển attention budget từ sink về các head tập trung vào ảnh để giảm hallucination. |
| **B2** | **Feather the Throttle: Revisiting Visual Token Pruning for VLM Acceleration (FEATHER)** — Endo, Wang & Yeung-Levy, *ICCV 2025* | C2, C3, C4 | **RoPE gây recency bias dồn về đáy ảnh** khiến pruning tầng sớm cắt sạch nửa trên ảnh (sập các bài grounding như RefCOCO). | Bóc RoPE khỏi tiêu chí pruning để đo độ lệch vị trí + kết hợp **early uniform spatial sampling** bảo toàn độ phủ toàn ảnh. |
| **B3** | **Attention Debiasing for Token Pruning in Vision Language Models** *(tiền thân: PoRe — Position-Reweighted Visual Token Pruning)* — Zhao et al., *arXiv 2025 / 2026* | C2, C4 | Tách rõ **2 nguồn sai lệch** phá hỏng text-to-vision pruning: (1) **Recency bias** (ưu tiên hàng dưới/cuối chuỗi) và (2) **Attention sink** (padding/artifact). | Plug-and-play **Positional Reweighting** (bù xu hướng theo tọa độ 2D) + **Sink Suppression** trên FastV, PyramidDrop, SparseVLM, InternVL. |
| **B4** | **VScan: Rethinking Visual Token Reduction for Efficient Large Vision-Language Models** — Zhang et al. (CMU & Tencent), *arXiv 2025 / TMLR* | C2, C3, C4 | Phân tích theo từng layer LLM: các **layer nông bị positional bias nặng về đáy ảnh** và chưa hội tụ ngữ nghĩa câu hỏi; cắt ở đó sẽ mất vùng ảnh quan trọng. | **Two-stage:** Global + Local visual scan (kèm token merging) trước LLM + text-guided pruning ở layer giữa. |
| **B5** | **PosPrune** — *AAAI 2026* | C2, C3, C4 | Khẳng định tiêu chí attention thô phá vỡ khung tham chiếu không gian toàn cục; tách xử lý lệch vị trí ở cả vision encoder lẫn LLM decoder. | **Asymmetric Region-aware Pruning (ARP)** ở vision encoder + **Positional Bias Correction (PBC)** ở LLM layers. |
| **B6** | **SinkPruner** — *arXiv 2026* | C1, C2, C3 | High-norm outlier tokens của vision encoder (vốn gom thông tin toàn cục) gây attention sink & phân tán attention, đánh lừa pruner giữ token thừa. | **Visual Sanitizer** lọc/làm sạch high-norm outlier redundancies trước khi chạy text-guided token pruning. |

---

## Part 2: Tổng hợp mâu thuẫn & Khoảng trống nghiên cứu (Research Gap) trên DriveLM 6-Cam

Đối chiếu 11 paper trên với kết quả thực nghiệm bạn đã có trên `InternVL2.5-2B` (6-cam DriveLM, $K=64/1536 = 4.17\%$ cắt trước block 0):

1. **Sự phân cực rõ rệt trong literature 2024–2026:**
   - **Nhóm A (A1–A5):** Khẳng định sink / register / massive activations là **cơ chế chức năng thật** (tổng hợp toàn ảnh ở ViT [A1], implicit bias [A2], chống over-mixing [A4], bảo vệ suy luận đa bước ở MLLM [A5]).
   - **Nhóm B (B1–B6):** Khẳng định trên VLM 1 ảnh, khi dùng text-to-vision attention để prune, **recency bias (RoPE) và visual sink là nhiễu có hại** cần khử [B1–B3, B5–B6], và khi cắt sâu cần bù bằng **độ phủ không gian toàn cục (uniform / global-local coverage)** [B2, B4].
2. **Khoảng trống nghiên cứu (chính là bài toán của bạn):**
   - Toàn bộ Nhóm B chỉ xét **VLM 1 ảnh đơn** (chủ yếu LLaVA) và thường giữ 10%–25% token ở **layer giữa** (sau block 2).
   - Chưa có nghiên cứu nào kiểm chứng trực diện **mâu thuẫn giữa Nhóm A và Nhóm B** trong bối cảnh **Multi-Camera VLM (6 ảnh nối tiếp = 1,536 token) cắt cực sâu (4.17% = 64 token) ngay TRƯỚC block 0**:
     - Liệu lợi thế của `L17` so với `L16` / `L15_priortr_s` đến từ **(H1) Global Register / Positional Bias có ích** (ủng hộ Nhóm A), hay đến từ **(H2) Độ phủ 6 camera / Spatial Coverage tốt hơn** (ủng hộ FEATHER [B2] & VScan [B4]), hay **(H3) Mức độ debiasing tối ưu là bán phần $\alpha \in (0, 1)$** (khử 100% như `PriorTR S` là quá tay)?

---

## Part 3: Kế hoạch kiểm chứng thực nghiệm (Bite-Sized Research Tasks)

> Các task được xếp từ **0 tốn GPU (CPU vài giây)** đến **Kaggle T4×2**, đảm bảo mỗi task trả lời dứt khoát 1 giả thuyết trước khi tiêu tốn thời gian GPU cho task sau.

### Task 1: Chẩn đoán CPU 0-GPU — Phân tách lỗi `WITH_COORDS` vs `NO_CAM_TAG` & Độ phủ 6 Camera

**Files:**
- Create (khi được duyệt thực thi): `scripts/analyze_positional_bias_diagnostics.py`
- Read-only inputs (the `json/` folder was removed from branch `drivemm-7b`; see git history at commit `ef02528`): `json/predictions_last17.jsonl`, `json/predictions_last16.jsonl`, các file `predictions.jsonl` của `L15_priortr_s` (gốc, `+102`, `+30`, `+self102`) và `attention.npy` / `prior_q.npy` (nếu có cục bộ hoặc chạy 1 cell CPU trên Kaggle).

**Mục tiêu kiểm chứng (theo phương pháp của FEATHER [B2] & VScan [B4]):**
- [ ] **Step 1:** Tách toàn bộ metric (`BLEU-1..4`, `METEOR`, `ROUGE-L`, `CIDEr`, `EM`) của `L15_priortr_s` gốc vs các bản thêm bias theo 2 nhóm: `WITH_COORDS` (~10,013 mẫu) và `NO_CAM_TAG` (~6,804 mẫu).
- [ ] **Step 2:** Đo thống kê **Inter-Camera Coverage** trên `16,817` mẫu cho `L15_priortr_s`, `L16`, `L17`:
  - Số camera có $\ge 1$ token trong Top-64 (trung bình và % mẫu bị bỏ trắng $\ge 1$ camera).
  - Tỉ lệ token dồn vào camera cuối `Back-Right` (đo trực tiếp *Inter-Camera Recency Bias* của RoPE).
- [ ] **Step 3:** Đo tương quan & độ trùng Top-64 giữa `prior_q[:, 15, :]` và `prior_q[:, 17, :]` để biết positional prior thay đổi thế nào từ tầng 15 sang tầng 17.
- [ ] **Step 4 (Gate quyết định):**
  - Nếu `L15 + bias` **tăng rõ trên `NO_CAM_TAG` nhưng tụt trên `WITH_COORDS`** → xác nhận bản chất *Task-Dependent Positional Anchor* và chuyển sang Task 2.
  - Nếu `L15_priortr_s` bị **bỏ trắng nhiều camera hơn hẳn `L17`** → ưu tiên kiểm chứng *Per-Camera Coverage* ở Task 3.

### Task 2: Kiểm chứng tự thân không rò rỉ `L17` — **Tempered Prior $\hat{Q}_\alpha$ trên chính `L15`**

**Files (khi được duyệt thực thi):**
- Create: `internvl_bias_sweep/` (package mới hoàn toàn, không sửa package cũ) + `notebooks/kaggle_internvl_l15_tempered_prior.ipynb` + `tests/test_tempered_prior.py`.

**Công thức chuẩn hóa xác suất (tránh lỗi đảo dấu $\log$):**
$$\hat{Q}_\alpha(j) = \frac{\hat{Q}(j)^\alpha}{\sum_{m=1}^{1536} \hat{Q}(m)^\alpha}, \qquad S_\alpha = \hat{P} \cdot \log\frac{\hat{P} + \epsilon}{\hat{Q}_\alpha + \epsilon}$$
- $\alpha = 1.0$: trùng 100% `L15_priortr_s` gốc (bỏ sạch positional bias).
- $\alpha = 0.0$: Top-64 trùng 100% `L15_last` raw (giữ toàn bộ positional bias).

**Các bước thực thi:**
- [ ] **Step 1:** Viết unit test CPU xác minh 2 đầu mút: Top-64 của $S_{\alpha=1.0}$ khớp 100% `L15_priortr_s`, và Top-64 của $S_{\alpha=0.0}$ khớp 100% `L15_last`.
- [ ] **Step 2:** Chạy song song 2 GPU trên Kaggle (`16,817` mẫu, $K=64$, bật `numerical_preflight`):
  - GPU 0: `L15_tempered_a05` ($\alpha = 0.5$)
  - GPU 1: `L15_tempered_a075` ($\alpha = 0.75$)
  *(Tùy kết quả vòng 1, nếu đỉnh nằm về phía $\alpha < 0.5$ thì chạy thêm $\alpha = 0.25$.)*
- [ ] **Step 3 (Gate quyết định):**
  - Nếu tồn tại $\alpha \in (0, 1)$ cho điểm **cao hơn cả $\alpha = 1.0$ (`L15_priortr_s`) lẫn $\alpha = 0.0$ (`L15_last`)** → chứng minh sạch 100% (không rò rỉ `L17`) rằng **giữ một lượng positional bias vừa phải là tối ưu**!

### Task 3: Phép thử đối chứng với FEATHER [B2] & Not Errors but Guardians [A5] (Chỉ chạy sau khi có kết quả Task 1–2)

**Mục tiêu:** Phân biệt dứt khoát giữa **Positional Bias / Register** vs **Độ phủ không gian 6 camera (Spatial Coverage)**:
- [ ] **Step 1 (Control A — Per-Camera Coverage, theo FEATHER [B2]):** Trên `L15_priortr_s`, đảm bảo mỗi camera có tối thiểu $c = 4$ token (24 token phủ đều 6 cam + 40 token tự do theo `L15_priortr_s`).
- [ ] **Step 2 (Control B — Value/Content Knock-out, theo Liang & Cai [A5]):** Với `L17` gốc, kiểm chứng `L17_no_bias` (bỏ toàn bộ bias) vs giữ nguyên `L17` để khóa chặt chiều *necessity* (nếu bạn chưa chạy xong kết quả `L17_no_bias`).
- [ ] **Step 3:** Lập bảng so sánh 4 cơ chế trên cùng `16,817` mẫu (`BLEU-1..4`, `METEOR`, `ROUGE-L`, `CIDEr`, tách `WITH_COORDS` / `NO_CAM_TAG`):
  1. `L15_priortr_s` ($\alpha = 1.0$, bỏ sạch bias)
  2. `L15_tempered` ($\alpha^* \in (0, 1)$, thêm lại positional bias mềm)
  3. `L15_per_cam_floor` (chỉ ép độ phủ 6 camera, không thêm positional bias)
  4. `L17_last` (baseline mạnh nhất) và `L17_no_bias`.

---

## Self-Review Checklist
1. **Strict Filtering:** Toàn bộ 11 paper trong Part 1 đều thuộc giai đoạn **2024–2026** (ICLR 2024, COLM 2024, ICLR 2025, COLM 2025, ICCV 2025, arXiv/TMLR 2025, AAAI 2026, ICLR/arXiv 2026) và đáp ứng trực tiếp 4 tiêu chí đã chốt; không đưa paper cũ hoặc không liên quan vào danh sách.
2. **No Hallucinations:** Công thức Tempered Prior $\hat{Q}_\alpha$ đã được kiểm tra chặt tính đơn điệu ở cả hai đầu mút $\alpha=0$ và $\alpha=1$.
3. **Zero Legacy Touch:** Mọi task chỉ đọc file cũ hoặc tạo script/package mới độc lập.
