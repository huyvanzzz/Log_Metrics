# Khảo Sát & Phản Biện Các Trường Phái Chọn Đại Diện Text-to-Vision Attention Trong VLM Token Pruning (2024–2026)

> **Quy ước kiểm chứng (Zero-Hallucination):**
> - `[PDF-verified]`: Đọc trực tiếp từ PDF gốc đã tải trong phiên (`MAP`, `MVPruner`, `SGPrune`) kèm số trang/công thức.
> - `[Web-snippet]`: Tổng hợp từ tóm tắt/abstract qua `search_web` (không suy diễn con số bảng chưa đọc trực tiếp).

---

## 1. Bảng Phân Loại 4 Trường Phái (Taxonomy Table)

| Paper (Venue, Year) | Provenance | Đại diện Query (`Text → Vision`) | Head Aggregation | Layer | Khử Bias (Debiasing) | Backbone / Task chính |
|---|---|---|---|---|---|---|
| **FastV** (ECCV 2024) | `[Web-snippet]` | **Last-token query** (hoặc average attention nhận vào tại layer nông) | Mean all heads | Early (`L=2`) | Không | LLaVA, Qwen-VL / Short VQA |
| **PyramidDrop** (CVPR 2025) | `[Web-snippet]` | **Last-token / Instruction tokens** (cắt nhiều tầng kiểu kim tự tháp) | Mean all heads | Multi-stage | Không (giảm sốc bằng cắt từng nấc) | LLaVA-1.5, LLaVA-NeXT / VQA |
| **SparseVLM** (ICML 2025) | `[Web-snippet]` | **Filtered text raters** ($r$: chỉ giữ text token có tương đồng ảnh $> \text{Mean}(R)$) | Mean all heads | Early–Mid | Lọc bỏ stopwords/system tokens | LLaVA, Video-LLaVA / VQA, Video |
| **VisPruner** (*Beyond Text-Visual Attention*, ICCV 2025) | `[Web-snippet]` | **Bác bỏ text-visual attention** → dùng **`[CLS]` / visual encoder cues** + similarity | ViT `[CLS]` | Pre-LLM | Tránh hoàn toàn attention shift & dispersion của LLM | LLaVA-1.5, LLaVA-NeXT / VQA |
| **LearnPruner** (ICLR 2026 / arXiv:2604.23950) | `[Web-snippet]` | Stage 1: learnable visual pruning; Stage 2: **middle-layer text-to-vision attention** | Middle-layer LLM | Post-ViT + Mid LLM | Tránh attention sink của ViT và vị trí bias của tầng nông | MLLMs / General VQA |
| **HAWK** (CVPR 2026 / arXiv:2604.07812) | `[Web-snippet]` | **Instruction tokens** ($H_t \to H_v$) | **Weighted by offline Head Importance** | Layer 0 (`Q, K` trước RoPE) | **Pre-RoPE** (bỏ hẳn RoPE khi tính score) | Qwen2.5-VL, LLaVA / General VQA |
| **MVPruner** (arXiv:2606.27660v2, 2026) | `[PDF-verified]` | **Mean over instruction tokens** ($S^r_{p,i} = \frac{1}{\tilde{N}}\sum_{j=1}^{\tilde{N}} A^p_{i,j}$, p. 8 Eq. 5) | Mean all heads | Stage 1: `L0` (visual diversity + cos); Stage 2: `L16/32` | Tách 2 giai đoạn (diversity trước, instruction sau) | DriveMM, DriveLMM-o1 / AD (DriveLM, DriveLMM-o1, MAPLM, STSnu) |
| **MAP** (AAAI 2027 / arXiv:2608.06411v2) | `[PDF-verified]` | **Mean over all $M$ question tokens** ($a_n^l = \frac{1}{HM}\sum_{h,m} A^l_{h,m,n}$, p. 4 Eq. 1) | Mean all heads | **Dynamic $l^\star$** chọn bằng $\arg\max_l D_{\text{JS}}(p^l \| p^l_{\text{ref}})$ (p. 4 Eq. 2) | **Question Contrastive** (chỉ dùng để chọn $l^\star$, giữ nguyên $p^{l^\star}$) | LLaVA-1.5, LLaVA-NeXT, Qwen2.5-VL / 10 VQA benchmarks |
| **SGPrune** (ICLR 2027 under review) | `[PDF-verified]` | **Filtered text tokens $R$** ($a_j > \bar{a}$, p. 4 Eq. 1–2) | **Top-$H_s$ heads** ($16/32$, p. 4 Eq. 4) | Mid (`ℓ=15`, offline tạo PCA subspace) | **Chia bỏ RoPE positional bias** $\tilde{A} = A / \Pi_{p,p'}$ (p. 4 Eq. 3) | DriveLMM-o1 (`InternVL2.5-8B`), DriveMM, InternVL3-8B / AD + 7 VQA |

---

## 2. Bản Đồ Phản Biện Giữa Các Trường Phái (Debate Matrix)

### Trục 1: `Last-Token Query` vs. `Mean over Question Tokens`
- **Phái `Last-Token` lập luận (`FastV`, `LAST`, nhiều biến thể causal VLM)** `[Web-snippet]`:
  - Nhờ causal mask trong LLM decoder, token cuối cùng của prompt (ngay trước token sinh đầu tiên) **tích lũy ngữ cảnh của cả câu hỏi lẫn chuỗi ảnh**, nên phản ánh trực tiếp thông tin cần cho bước sinh đáp án đầu tiên.
  - Cực nhanh (chỉ lấy 1 vector query thay vì $M$ vector).
- **Phái `Mean` / `Debias` phản biện ngược lại** `[Web-snippet]`, `[PDF-verified]`:
  - **Positional / Recency Bias & Attention Sink:** `VisPruner` (ICCV'25) và các nghiên cứu 2025–2026 chỉ ra token cuối prompt (thường là `\n` hoặc delimiter) chịu **recency bias rất nặng** (ưu tiên các visual token nằm gần cuối chuỗi) và dễ dính **attention sink** ở rìa/padding.
  - **Attention Dispersion:** Ngay cả khi khử positional bias, `VisPruner` thấy `last-token attention` vẫn bị **phân tán (entropy cao, đỉnh thấp)** ở tầng nông.
  - **Hụt thông tin trên câu trả lời dài / CoT:** Trên tác vụ suy luận nhiều bước (Chain-of-Thought), token cuối prompt chủ yếu chuẩn bị cho **vài từ mở đầu** (như `"Step 1:..."`), không gom đủ các thực thể cần cho 100–200 token sinh tiếp theo.

### Trục 2: `Mean All Question Tokens` vs. `Filtered Visually-Relevant Text Tokens`
- **Phái `Mean All Question` (`MAP`, `MVPruner`)** `[PDF-verified]`:
  - Đơn giản, ổn định, không cần thêm ngưỡng lọc hay bước tính tương đồng embedding bổ sung (`MAP` Eq. 1 lấy trung bình đều toàn bộ $M$ token câu hỏi).
- **Phái `Filtered Text Raters` (`SparseVLM`, `SGPrune`) phản biện** `[Web-snippet]`, `[PDF-verified]`:
  - Trong một câu hỏi lái xe hay VQA, **phần lớn từ là từ chức năng / khung câu** (`"What"`, `"is"`, `"the"`, `"of"`, `"ego"`, dấu câu) không mang thông tin thị giác.
  - Lấy trung bình đều qua tất cả text token sẽ làm **loãng bản đồ attention** bởi nhiễu của các từ không liên quan. Do đó `SparseVLM` và `SGPrune` (Eq. 1–2) đều lọc chỉ giữ tập text token $R$ có điểm tương đồng với ảnh vượt trung bình ($a_j > \bar{a}$).

### Trục 3: `Mean All Heads` vs. `Head-Selected`
- **Phái `Head-Selected` (`HAWK`, `SGPrune`) phản biện `Mean All Heads`** `[Web-snippet]`, `[PDF-verified]`:
  - `HAWK` (CVPR'26) chỉ ra không phải head nào cũng xử lý thị giác: nhiều head chỉ làm nhiệm vụ cú pháp hoặc attention sink. Lấy trung bình đều tất cả head làm loãng tín hiệu từ các **visual heads**.
  - `SGPrune` (p. 4 Eq. 4, p. 6) chỉ lấy **top $H_s = 16 / 32$ head** có tổng corrected attention lớn nhất từ $R$ tới ảnh.

### Trục 4: `Raw Attention` vs. `Debiased Attention`
- **Cả 3 nhóm hiện đại (`HAWK`, `SGPrune`, `MAP`) đều đồng thuận rằng raw attention ở tầng nông bị hỏng vì RoPE/positional bias**, nhưng chia làm **3 cách giải quyết khác nhau**:
  1. **Bỏ/chia RoPE (`HAWK` pre-RoPE, `SGPrune` Eq. 3 chia $\Pi_{p,p'}$):** khử trực tiếp thành phần không phụ thuộc nội dung.
  2. **Chuyển lên tầng giữa (`LearnPruner`, `MAP`, `MVPruner`):** chấp nhận tầng nông bị bias, dời việc lấy attention sang **middle layers** (`L12–L19`) nơi semantic alignment đủ mạnh để lấn át positional bias.
  3. **Đối chiếu câu hỏi tham chiếu (`MAP` QCTS Eq. 2 / `PriorTR`):** dùng câu hỏi trung tính để tách phần đặc trưng theo câu hỏi khỏi nền bias cố định.

---

## 3. Kết Nối Trực Tiếp Với Hiện Tượng Đảo Chiều `2B (DriveLM)` vs. `8B (DriveLMM-o1)` Của Bạn

Tổng hợp từ 4 trục phản biện trên, hiện tượng bạn quan sát (**`last query` thắng mạnh trên `InternVL2.5-2B + DriveLM`, nhưng `mean` lại thắng trên `8B + DriveLMM-o1`**) **khớp hoàn toàn với lý thuyết**:

| Yếu tố | `InternVL2.5-2B` + `DriveLM` | `InternVL2.5-8B` / `DriveLMM-o1` |
|---|---|---|
| **Độ dài câu trả lời** | Rất ngắn (**~12.4 token**), đi thẳng đáp án (`Yes.`, `Stationary.`, 1 câu ngắn) | Dài (**~192 token**, theo `SGPrune` Table 5 `[PDF-verified]`), suy luận nhiều bước (CoT) |
| **Vai trò của `last query`** | Nén toàn bộ ý định câu trả lời vào 1 bước prefill → **cực sắc** | Chỉ chuẩn bị cho câu mở đầu CoT → **thiếu các vật thể cho bước 2, 3, 4** |
| **Nhược điểm của `mean` thô** | Câu hỏi DriveLM có nhiều từ khung lặp (`"What is the ... of the ego vehicle?"`) → `mean` bị loãng nếu không lọc từ | Câu hỏi + đáp án reasoning đa thực thể → `mean` (nhất là lọc từ khóa $R$) giữ đủ ngữ cảnh hơn `last` |

---

## 4. Khuyến Nghị Thực Chiến Cho Bài Của Bạn

1. **Không nên kết luận cứng "`last` luôn hơn `mean`" hay "`mean` luôn hơn `last`"** — mà nên biến chính phát hiện này thành **nhận xét có điều kiện rõ ràng** (*short direct-answer VQA vs. long multi-step CoT reasoning*).
2. **Nếu muốn một đại diện thống nhất chạy tốt cả `2B (DriveLM)` lẫn `8B (DriveLMM-o1)`**, hướng sạch và có cơ sở lý thuyết vững nhất theo 2025–2026 là:
   - **Lọc text token liên quan thị giác ($R$ kiểu `SparseVLM` / `SGPrune` Eq. 1–2) + chọn top heads (hoặc middle layer)**, thay vì lấy `mean` mù trên toàn bộ prompt (kể cả system prompt & stopwords).
   - **Kiểm tra nhanh 1 phép thử rẻ (nếu muốn xác minh trên dữ liệu của bạn):** trên `2B + DriveLM`, so sánh `last query` vs `mean(all prompt)` vs `mean(only question tokens)` vs `mean(filtered R)` — thường khoảng cách lớn nhất nằm ở việc `mean` cũ đang bị **lẫn system prompt / stopwords**, chứ không hẳn do bản thân phép trung bình.
