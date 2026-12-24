# MVPruner: thuật toán và cách setup

> **Chưa chạy trên Kaggle.** Thuật toán viết theo code hiện có; cần xác nhận khi chạy lần đầu.

- **Paper:** MVPruner, ECCV 2026, [arXiv 2606.27660](https://arxiv.org/abs/2606.27660) (v2). Không tìm thấy code chính thức.
- **Code ở đây:** `internvl_driving_pruners/mvpruner.py` (chỗ paper bỏ ngỏ đánh dấu `# CHOICE`), `common.allocate`,
  `engine.py`.
- Phần chung (input Kaggle, smoke, nhiều version, lỗi): [README.md](README.md).

---

## 1. Thuật toán

Ký hiệu (theo paper): `P = 6` camera, `M = 256` token mỗi camera, `N = P·M = 1536`, `X^t_I` = token câu hỏi
(`common.question_positions`), 24 tầng LLM.

### 1.1 Ngân sách (Sec. 4.1)
Paper: hai stage trước layer 0 và layer 16, tỉ lệ trung bình `r` và `r²`; mức cắt báo cáo là **số token trung bình
qua mọi tầng LLM**. Code `mvpruner.budget_from_average`:
- Tầng `< s1` thấy `N` token, tầng `s1..s2−1` thấy `K1 = r·N`, tầng `≥ s2` thấy `K2 = r²·N`.
- Giải phương trình bậc hai sao cho trung bình qua 24 tầng bằng `total_tokens`; làm tròn `K1` trước, rồi chọn `K2`
  để trung bình gần nhất.
- Với `s1 = 0`, `s2 = 12`: 153 → `K1 = 261`, `K2 = 45`; 76 → `K1 = 139`, `K2 = 13`.

### 1.2 Stage 1, trước layer `s1` (paper: 0, tức trên embedding đầu vào)
**DRA (Eq. 1–3)**, chia `K1` cho các camera theo độ đa dạng:
1. Trong camera `p`: `d(x_i, x_j) = 1 − cos(x_i, x_j)` (FP32, đường chéo ∞) (Eq. 1).
2. `S^u_{p,i} = min_{j≠i} d(x_i, x_j)` (Eq. 2); `S^u_p = mean_i S^u_{p,i}`.
3. `k_{1,p} ∝ S^u_p`, tức `k_{1,p} = r·P·Ŝ^u_p·M` với `Ŝ^u_p = S^u_p / Σ_q S^u_q` (Eq. 3). Code làm tròn để
   `Σ k_{1,p} = K1` đúng, mỗi camera trong `[1, 256]` (`stage1_counts` → `allocate`).

**CCTS (Algorithm 1, Eq. 4)**, chọn `k_{1,p}` token trong camera `p`:
1. Độ liên quan `R_i = mean_j cos(x_i, t_j)` trên các token câu hỏi `t_j` (Fig. 3: cos rồi mean).
   `relevance_norm='raw'` dùng thẳng giá trị này (paper); `'minmax'` là biến thể tùy chọn.
2. `S = {argmax_i R_i}`.
3. Lặp: `U_j = min_{i∈S} d(x_i, x_j)`; chọn `j* = argmax_{j∉S} U_j · R_j` (bằng nhau thì chỉ số nhỏ nhất).

### 1.3 Stage 2, trước layer `s2` (paper: 16; ở đây mặc định 12 trên 24 tầng)
**IRA (Eq. 5–6)**, chia `K2` theo độ liên quan với câu hỏi:
1. `S^r_{p,i}` = attention của các token câu hỏi tới token `i`, **trung bình mọi head** của tầng đó, trung bình theo
   token câu hỏi (Eq. 5; dùng `engine.PruneContext.attention`). `S^r_p = mean_i S^r_{p,i}`.
2. `k_{2,p} ∝ k_{1,p} · (1 + Ŝ^r_p − Ŝ^u_p)` với `Ŝ` chuẩn hóa tổng bằng 1 qua các camera ("compensatory
   normalization", Eq. 6). Code làm tròn để `Σ k_{2,p} = K2` đúng, mỗi camera trong `[1, k_{1,p}]`
   (`stage2_counts`).

**ITS:** trong camera `p`, giữ `k_{2,p}` token có `S^r_{p,i}` cao nhất (sắp xếp ổn định).

### 1.4 Cắt và sinh
Mỗi stage bỏ hẳn token khỏi chuỗi cho các tầng sau; token giữ thứ tự và vị trí RoPE gốc; tầng trước stage giữ KV
đầy đủ khi decode (như Prune2Drive). Greedy, EOS, tối đa 512 token.

---

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Stage 1 | trước layer 0 | Paper |
| Stage 2 | trước layer 12 (của 24) | **Team**; paper dùng 16 với LLM của họ |
| Ngân sách | trung bình qua mọi tầng, `K1 = r·N`, `K2 = r²·N` | Paper Sec. 4.1 |
| DRA, CCTS, IRA, ITS | Eq. 1–6, Algorithm 1 | Paper |
| `R` = mean cosine tới token câu hỏi | | Paper Fig. 3 |
| `relevance_norm` | `raw` | Paper (`minmax` là biến thể) |
| Attention ở stage 2 | trung bình mọi head | **Lựa chọn** (paper không nói) |
| Làm tròn ngân sách | phần dư lớn nhất, có trần | **Lựa chọn** |

## 3. Khác với paper / điểm cần lưu ý
- Tầng stage 2 là 12 (một nửa của 24 tầng InternLM2) thay vì 16.
- `R` cosine thô có thể âm; khi đó `U·R` ưu tiên token gần trùng. Log ghi `relevance_negative_fraction` để theo dõi;
  `'minmax'` là cách sửa tùy chọn, không có trong paper.
- **So sánh ngân sách:** "153 token" của MVPruner là trung bình qua các tầng, khác Prune2Drive (số token giữ từ
  layer 1) và MAP direct (số token giữ từ layer 0). Khi đặt cạnh nhau phải ghi rõ cách tính.

## 4. Kiểm chứng (test trong `tests/`)
| Kiểm tra | Test |
|---|---|
| Ngân sách K1, K2 từ trung bình | `test_driving_pruners_methods.py::test_mvpruner_budgets` |
| `R` là mean cosine tới token câu hỏi | `test_mvpruner_relevance_is_mean_cosine_to_text_tokens` |
| CCTS khớp bản tham lam tính thô | `test_ccts_matches_bruteforce_greedy` |
| Hai stage trên context nhỏ | `test_mvpruner_plan_two_stages_on_tiny_context` |
| Cắt ở hai tầng giữa LLM rồi decode có cache khớp tính lại từ đầu | `test_driving_pruners_engine.py::test_mid_layer_cached_decode_matches_recompute` |
| Attention tự tính khớp attention eager gốc | `test_context_attention_matches_native_eager` |

---

## 5. Setup và chạy (notebook `notebooks/kaggle_internvl_driving_pruners_benchmark.ipynb`)
**Input:** cache và model. Không cần train hay tìm kiếm.

**Cell 2**, `CONFIGS`:
```python
CONFIGS = [
    dict(method='mvpruner', stage1_layer=0, stage2_layer=12, total_tokens=153, relevance_norm='raw'),
    dict(method='mvpruner', stage1_layer=0, stage2_layer=12, total_tokens=76,  relevance_norm='raw'),
]
```
- Có thể cho `r1`, `r2` thay cho `total_tokens`.
- Tên config: `mvpruner_t0153_s00-12_raw`, `mvpruner_t0076_s00-12_raw`.

Chạy smoke (`LIMIT = 200`) rồi chạy đủ như [README.md](README.md). Bảng kết quả có `avg_visual_retention_over_layers`
(xấp xỉ `total_tokens / 1536`, lệch do làm tròn K1, K2) và mỗi câu lưu `mvpruner_budget` (S^u, k1, k2, S^r từng camera) để kiểm tra.
