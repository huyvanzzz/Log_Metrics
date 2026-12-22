# Danh sách Phương pháp So sánh & Ablation Chuẩn cho Paper

> **Phạm vi:** Tổng hợp từ các PDF gốc trong `D:\AD\Paper\` (`Prune2Drive`, `LearnPruner`, ...) và đối chiếu web. **Quy tắc lọc:** chỉ nhận `training-free` hoặc `train module nhẹ` (scorer/router), **loại hoàn toàn** baseline phải train/fine-tune LLM. Bám đúng protocol 3 bộ **`DriveLM`**, **`DriveLMM-o1`**, **`MAPLM`** (mức cắt chuẩn `↓75%` và `↓90%` như `Prune2Drive` / `MVPruner`; riêng `DriveLM` có thể dùng `↓90%` và `↓95.8% / Mean K=64`).

---

## 1. Kết quả chính (Main Results)

### 1.1. Bài prune trước LLM có cần so với prune trong/sau LLM không?
**Có — bắt buộc phải so, nhưng chỉ cần 1–2 đại diện mạnh nhất và phải tách cột hiệu năng.**
* **Bằng chứng từ thông lệ các paper 2025–2026:**
  * `LearnPruner` *(ICLR 2026, train nhẹ 0.53M MLP)* và `Prune2Drive` *(CVPR 2026)* đều đặt chung `Pre-LLM` (`VisionZip`, `DivPrune`, `VisPruner`) và `In-LLM` (`FastV`, `SparseVLM`, `DART`, `PACT`) trong cùng Main Table ở cùng **average retained tokens** `[PDF: ICLR-2026-learnpruner, Table 1; Xiong_Prune2Drive, Table 1–2]`.
* **Cách so công bằng:**
  1. Khóa cùng tỷ lệ giảm token trung bình (`↓75%`, `↓90%`, hoặc `↓95.8%` trên `DriveLM`).
  2. Đánh dấu rõ phương pháp In-LLM (`†: selection inside decoder`) và báo bảng hiệu năng gồm: **`Sel. (ms)`**, **`Prefill (ms)`**, **`TTFT (ms)`**, **`FLOPs (%)`**, **`KV Cache (MB)`** — để chứng minh lợi thế thực của Pre-LLM trước In-LLM (không phải gánh full sequence ở các tầng đầu).

### 1.2. Chốt **5 baseline chính** (đủ phủ cả Pre-LLM, Learned nhẹ, và AD Multi-view In-LLM)

| # | Phương pháp | Loại / Vị trí | Train? | Lý do bắt buộc chọn | Nguồn |
|---|---|---|---|---|---|
| 1 | **MAP** *(arXiv:2608.06411)* | **Pre-LLM** (MLP predictor distill từ tầng giữa QCTS) | Train nhẹ (MLP) | **Đối thủ sát nhất về kiến trúc** với hướng `Target l* + MLP Scorer` của bạn | `[Web: arXiv:2608.06411]` |
| 2 | **HAWK** *(CVPR 2026)* | **Pre-LLM** (layer-0 pre-RoPE QK attention × head importance) | Training-free | Baseline **Pre-LLM text-guided** chuẩn, cắt trước full LLM forward | `[Web: HAWK CVPR26]` |
| 3 | **PruneSID** *(ICLR 2026)* **hoặc** **DivPrune** *(CVPR 2025)* | **Pre-LLM** (Importance–Diversity / Max-Min Diversity) | Training-free | Đại diện nhánh **Pre-LLM diversity** (riêng `PruneSID` có thêm cơ chế dynamic budget theo `1 - sim_mean` ở Section 3.4, Eq. 7) | `[Web: PruneSID ICLR26]` |
| 4 | **Prune2Drive** *(CVPR 2026)* | **In-LLM / Decoder** (T-FPS + view-adaptive ratios) | Training-free (search tỷ lệ view) | **Đối thủ AD multi-view bắt buộc** trên `DriveLM` và `DriveLMM-o1` | `[PDF: Xiong_Prune2Drive]` |
| 5 | **MVPruner** *(ECCV 2026)* | **Two-stage (L0 + L16 In-LLM)** | Training-free | **Đối thủ AD multi-view In-LLM mạnh nhất** trên cả `DriveLM`, `DriveLMM-o1`, `MAPLM` *(lưu ý kiểm tra `eager` vs `flash-attn` ở Stage 2)* | `[Web: MVPruner ECCV26]` |

*(Cộng thêm 2 mốc biên chuẩn: `Vanilla / Full 100%` và `Random Top-K`. Nếu muốn thêm 1 dòng In-LLM generic kinh điển trong phụ lục: `SparseVLM (ICML 2025)` hoặc `FastV (ECCV 2024)`.)*

---

## 2. Ablation 1 — Router (Dynamic Token Budget)

### 2.1. Baseline cục bộ (Bắt buộc)
* **`Fixed-K`:** Cố định `K` tại đúng `Mean K` của router (vd. `K = 64`, kèm đường cong `K ∈ {8, 16, 32, 64, 128, 256, 512}`).
* **`Random-K` (matched histogram):** Rút ngẫu nhiên `K` theo đúng phân bố `K` mà router chọn — chứng minh lời đến từ *gán đúng mẫu khó/dễ*, không phải từ phân bố `K`.
* **`Question-only` (`f_q` / lookup):** Chỉ nhìn câu hỏi, không nhìn ảnh — **bắt buộc trên `DriveLM`** để chứng minh router không bị shortcut câu hỏi.
* **`Oracle K*`:** Cận trên lý tưởng ở cùng `Mean K`.

### 2.2. Router / Adaptive Budget bên ngoài (Chỉ giữ cái cùng setup Pre-LLM)
* **So trực tiếp được (cắm thẳng lên cùng Scorer, không sửa LLM):**
  * **E-AdaPrune** *(2026)* — chọn `K` động theo phổ giá trị riêng (singular value energy) của feature ảnh `[Web: E-AdaPrune]`.
  * **PruneSID (info-aware budget)** *(ICLR 2026)* — điều chỉnh tỷ lệ nén động theo độ phức tạp ảnh `[Web: PruneSID ICLR26]`.
* **Không phù hợp → Loại (chỉ nêu ở Related Work):**
  * `VIP-Router` *(2026)* (chọn *chiến lược* pruning, không chọn ngân sách `K`), `AVG-LLaVA` (chọn *granularity/pooling*), `ATP-LLaVA` *(CVPR 2025)* (chèn module vào *giữa các tầng* LLM).

### 2.3. Độ phân giải đầu vào Router (Resolution / Pooling)
* **`POOL=2` (64 tokens/cam) vs `POOL=1` (256 tokens/cam)** — so chất lượng (`deg_pct`, `CVaR@95`, `within-question R²`) và overhead (`Router FLOPs / ms`).

---

## 3. Ablation 2 — Target (`l*` cho MLP Scorer)

*(Đo trên ma trận: **`InternVL2.5-2B`**, **`DriveMM-8B`**, **`DriveLMM-o1-8B`** × **2 phương pháp** ở cùng mức `K`)*

### 3.1. So với các phương pháp chọn Target bên ngoài
| Phương pháp target | Cách chọn tầng / điểm | Nguồn |
|---|---|---|
| **Fixed Layer** (`Early L2`, `Middle L12/L15/L17`, `Late L23`) | Cố định 1 tầng (kiểu `FastV` / `LearnPruner` `k=12`) | `[PDF: ICLR-2026-learnpruner, Fig. 2c & Table 7a]` |
| **Sum24** (`mean_nonvisual` / `last_query`) | Tổng attention toàn bộ các tầng | Repo `internvl_sum24/` |
| **PriorTR** *(ECCV 2026)* | Debias attention bằng `prior_q` (`S = P·log(P/Q)`) | `[Web: PriorTR ECCV26]` + repo `internvl_priortr_*` |
| **QCTS (của MAP)** *(arXiv:2608.06411)* | Chọn `l*` động bằng `argmax_l JS(P_l \|\| P_ref_l)` | `[Web: arXiv:2608.06411]` + repo `internvl_map_qcts/` |

### 3.2. Các biến thể chọn Target trong chính phương pháp của mình
* **Local-only:** `KL(P||Q)` vs `JS(P||Q)` vs `JS(P||P_ref)`.
* **Global-only:** `G1a` (V-sink L2 norm `||v_i||`) vs `G1b` (outlier `> μ + 2σ`) vs `G2` (1st-PCA).
* **Local × Global (Ours):** Chứng minh kết hợp thắng từng nhánh lẻ.
* **Dynamic `l*` (per-sample) vs Fixed modal `l*`:** Chứng minh chọn `l*` động theo từng mẫu tốt hơn cố định tầng mode.
* **Positional bias & Diversity:** Bản gốc vs `no_bias` / `bias_quota`, và `Top-K thuần` vs `Top-K + MAP Eq. (4) orthogonal residual (k0=48/56)`.
* **Oracle Target vs Learned MLP Scorer:** Đo khoảng cách giữa target gốc và scorer đã học (Top-K overlap + điểm benchmark cuối).

---

## 4. Nguồn đối chiếu
* `[PDF]` `D:\AD\Paper\Xiong_Prune2Drive_A_Plug-and-Play_Framework_for_Accelerating_Vision-Language_Models_in_Autonomous_CVPR_2026_paper.pdf` — *Prune2Drive* (CVPR 2026, Tables 1, 2, 4).
* `[PDF]` `D:\AD\Paper\ICLR-2026-learnpruner-rethinking-attention-based-token-pruning-in-vision-language-models-Paper-Conference.pdf` — *LearnPruner* (ICLR 2026, Fig. 2c, Tables 1, 5, 6, 7).
* `[Web]` *MAP* (`arXiv:2608.06411`), *MVPruner* (ECCV 2026), *HAWK* (`arXiv:2604.07812`, CVPR 2026), *PruneSID* (`arXiv:2603.09480`, ICLR 2026), *PriorTR* (ECCV 2026), *E-AdaPrune* (`arXiv:2603.05950`, 2026).

---

## 5. Chỉ số đo Hiệu suất & Code công khai của từng Baseline

| Phương pháp | Chỉ số đo trong paper | GPU / Cách đo | Code công khai? | Có sẵn script đo hiệu suất? |
|---|---|---|---|---|
| **MAP** (`arXiv:2608.06411`) | `Prefill (ms)`, `End-to-End (ms)`, `KV Cache (MB)` *(Table 7)* | Trung bình trên 10 benchmarks (`LLaVA-1.5/NeXT`) | **Chưa có link** trên trang arXiv abs | Không |
| **HAWK** (`arXiv:2604.07812`, CVPR 2026) | `E2E latency (tổng phút trên MME)`, `KV Cache (MB)`, `GPU Memory (GB)` *(Table 5)* | Đo full benchmark `MME` trên `Qwen2.5-VL-7B` | **Có:** `peppery77/HAWK` | Không có script `FLOPs/KV` riêng (chỉ có `evaluate.py` / `infer.py`) |
| **PruneSID** (`arXiv:2603.09480`, ICLR 2026) | `Prefilling Time (ms)`, `Inference Time (ms)` *(Table 8)* | 1× `NVIDIA A800-80GB` trên `POPE` (`LLaVA-NeXT-7B`) | **Có:** `ZhengyaoFang/PruneSID` | Không có script `FLOPs/KV` riêng (dùng `lmms-eval`) |
| **Prune2Drive** (CVPR 2026) | `#Tokens`, `Speedup (Pre.)`, `Speedup (Dec.)`, `FLOPs (%)`, `KV Cache (MB)`, `Avg` *(Table 4, ↓90%)* | 1× `NVIDIA A100-80GB`, `torch.cuda.Event` trong `llava_llama.py` | **Có (clone local):** `D:\AD\Repo_code\Prune2Drive` *(chỉ DriveMM/LLaVA)* | **Có hook `cuda.Event`** (`prefill_latency`, `max_memory_allocated`) trong `llava_llama.py`; **không có script FLOPs** |
| **MVPruner** (`arXiv:2606.27660v2`, ECCV 2026) | `Prefilling (ms & ×)`, `Decoding (ms & ×)`, `FLOPs (%)`, `GPU Peak Memory (GB)`, `Throughput (samples/s)`, `Performance` *(Table 5, ↓90%)* + breakdown module `DRA/CCTS/IRA/ITS/Total (ms)` *(Table 6)* | `torch.cuda.Event` trong `modeling_internlm2_mvpruner.py` & `llava_llama.py` | **Có (clone local):** `D:\AD\Repo_code\MVPruner` | **Có hook `cuda.Event`** (`self.measure_latency`, `prefill_latency`, `decode_latency`; dòng `max_mem` đang comment); **không có script FLOPs** |
| **E-AdaPrune** (`arXiv:2603.05950`) | `Tổng runtime (s)` toàn `MMBench` & overhead rSVD (`~8 ms/ảnh`) | 1× `NVIDIA A6000` (`LLaVA-1.5-7B`, matched `Mean K`) | **Chưa có link** trên trang arXiv abs | Không |

> **Kết luận thực tế:** **Không repo nào có sẵn công cụ đo `FLOPs` / `KV Cache` chuẩn hóa.** Mọi bảng hiệu năng trong paper của bạn nên **dùng 1 harness đo thống nhất duy nhất** (cùng GPU, cùng batch size, cùng FP16/BF16, `torch.cuda.Event` có warmup + synchronize cho `Sel./Router ms`, `Prefill ms`, `TTFT`, `Decode ms`, `Peak VRAM`, và công thức giải tích cho `FLOPs` / `KV Cache MB` như `internvl_router/flops.py`).
