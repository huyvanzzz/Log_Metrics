# Continuous Rate–Distortion Router & Marginal Utility Supervision
## Implementation and experiment specification for coding agent

**Ngày:** 2027-01-02  
**Phạm vi:** Mở rộng Pre-LLM visual token budget router hiện tại trong repo `Visualize-InternVL2_5-2B`.  
**Tài liệu gốc:** `2026-12-31-continuous-rd-router-design.md`. Tài liệu này là đặc tả triển khai độc lập, bổ sung ablation và Utility Loss vào thiết kế gốc. Không yêu cầu thay thế file gốc.

---

## 0. Mục tiêu và nguyên tắc bất biến

Triển khai, kiểm thử và chuẩn bị thực nghiệm so sánh giữa **router dự đoán 7 degradation values độc lập**, **router 7 điểm đơn điệu**, **router dự đoán tham số của hàm Log-Logistic**, cùng ảnh hưởng của **marginal utility supervision** và **không gian budget nguyên dày**.

Cần trả lời bốn câu hỏi:

1. Ràng buộc monotonicity có cải thiện khả năng dự đoán và allocation không?
2. Parametric modeling bằng hai tham số có tốt hơn cách dự đoán 7 điểm đơn điệu không?
3. Mở rộng candidate budget từ 7 mốc sang mọi số nguyên 8–512 có thực sự cải thiện allocation không?
4. Supervising marginal utility có cải thiện quyết định allocation trên kiến trúc cũ và mới không?

**Không thay đổi các yếu tố sau trong nhóm thực nghiệm chính:**

- Giữ frozen VLM, visual/text features, pooling, token selection/ranking, train/val/test split, dataset manifest và evaluation pipeline hiện có.
- Giữ backbone của CurveRouter E1: theo tài liệu gốc là Transformer 2 layers, 4 heads, hidden width 256, CLS readout, bottleneck 64. Xác minh lại config và checkpoint thật trước khi sửa; nếu khác thì giữ giá trị E1 thật và báo cáo khác biệt.
- Dùng nguyên label generation tại 7 mốc, không chạy lại VLM để tạo training labels mới.
- Giữ optimizer, learning rate, weight decay, batch size, epochs, early stopping, seed và preprocessing của baseline, trừ các thay đổi tối thiểu được nêu rõ. Không âm thầm sửa E1.
- Tất cả variants dùng cùng importance ranking và vị trí pruning như E1; chỉ thay output head, loss hoặc candidate search.
- Không calibrate bằng nhãn test. Không chọn hyperparameter, checkpoint hoặc variant bằng test results.
- Không cần train lại khi chỉ đổi tập candidate budget trong inference.
- Không mặc định thiết kế này sẽ giải quyết modality shortcut; đây là giả thuyết riêng, cần text-only controls.

### 0.1. Audit repo trước khi implement

Đọc và truy vết triển khai thực tế tại các đường dẫn theo tài liệu gốc:

| File/module (xác minh tên thật) | Nội dung cần kiểm tra |
|---|---|
| `internvl_router/config.py` | Budget, dataset, split, seed và cost config. |
| `internvl_router/labels.py` | `delta_matrix`, `degradation`, cách xử lý missing/invalid labels. |
| `internvl_router_reg/model.py` | CurveRouter, readout, head, kiểu output, checkpoint metadata. |
| `internvl_router_reg/losses.py` | Soft BCE, MSE, reductions/masks/weights. |
| `internvl_router_reg/policy.py` | `calibrate_lambda`, `cost_matrix`, tie-breaking, budget selection. |
| Train/eval scripts hiện có | Config parser, dataloader, checkpoint selection, metric aggregation. |
| Generation/pruning pipeline | Mapping K sang visual tokens, global/per-view constraints, batch padding, physical sequence length. |
| `router/router_nll.json` | Schema, QA ID, 7 cột, NLL reference, ordering, split integrity. |

Trước tiên chạy smoke test hoặc đối chiếu prediction/evaluation của E1 có sẵn. Ghi đường dẫn, class/function, config thật và những chỗ cần sửa vào implementation report. Không suy diễn CLI hoặc schema từ tài liệu nếu repo khác. Nếu K bất kỳ không được hỗ trợ (ví dụ quota bắt buộc theo camera), dừng dense-policy integration ở đó, ghi rõ constraint và đề xuất mapping hợp lệ; không tự ý thay token selector.

---

## 1. Ground truth và ký hiệu

Tập candidate budget được supervise:

$$
\mathcal K_7=[8,16,32,64,128,256,512].
$$

Tại mỗi QA $i$, với cùng câu hỏi, cùng đáp án chuẩn, cùng frozen VLM:

$$
\Delta\mathrm{NLL}_i(K)=\mathrm{NLL}_i(K)-\mathrm{NLL}_{i,\mathrm{ref}},
\qquad
d_i(K)=1-\min(\exp(-\Delta\mathrm{NLL}_i(K)),1).
$$

Giữ transformation hiện tại. Nếu cần implementation tương đương ổn định số học:

```python
d = -torch.expm1(-delta_nll.clamp_min(0.0))
```

Label matrix `[N, 7]` theo đúng thứ tự K tăng dần. Mỗi minibatch: `target_d: [B, 7]`, cùng mapping QA ID. Mục tiêu là clipped likelihood degradation, không phải trực tiếp accuracy hay xác suất trả lời đúng. Không ép $d(512)=0$ trừ khi dữ liệu thực tế đã như vậy; 512 không mặc định là full visual tokens.

Mọi phép tính log, sigmoid, utility division, loss và candidate scoring ưu tiên FP32 để tránh underflow/overflow; có thể giữ AMP cho backbone.

### 1.1. Kết quả nguồn làm động lực (không phải acceptance metrics bắt buộc)

Tài liệu gốc báo cáo trên 34,138 QA của `router_nll.json`:

- Mean degradation tại K=8/64/512: 0.08085 / 0.03194 / 0.00596.
- 36.46% mẫu đơn điệu tuyệt đối; 69.99% gần đơn điệu với dung sai 0.01; 10.91% được phân loại step-like.
- Per-instance fit Log-Logistic 2p: global R² 0.90743 (MSE), 0.89552 (Soft BCE).
- Oracle gốc 7 điểm tại mean K=64: degradation 0.8705%, CVaR95 6.79%; oracle allocation dùng đường cong log-logistic fit BCE trên cùng 7 điểm: 1.5440%, 12.06%.
- E1 thực tế được báo cáo có test MSE 0.00419, degradation 2.91%, CVaR95 24.00% tại mean K=64.

Số liệu trên được trích từ bản thiết kế ngày 31/12, chưa được kiểm tra lại bằng repo hoặc raw JSON trong phiên soạn spec này. Fitting trực tiếp từng mẫu dùng các nhãn thật chỉ là phép đo biểu diễn/oracle diagnostic, **không phải test performance của trained router**. Không kết luận các vi phạm monotonicity đều là nhiễu.

---

## 2. Ma trận thực nghiệm

Các ID dưới đây cố định trong spec. Nếu ID trong repo đã được dùng cho thí nghiệm khác, dùng tên prefix riêng như `rd_e1`, `rd_e2` thay vì ghi đè.

| ID | Head | Train supervision | Candidate budgets khi inference | Checkpoint |
|---|---|---|---|---|
| E1 | Independent 7-head | Soft BCE | 7 mốc | E1 |
| E2 | Monotonic 7-head | Soft BCE | 7 mốc | E2 |
| E3 | Log-Logistic 2p | Soft BCE | 7 mốc | E3 |
| E4 | Log-Logistic 2p | Soft BCE | 505 mốc | **E3** |
| E5 | Independent 7-head | Soft BCE + Utility | 7 mốc | E5 |
| E6 | Log-Logistic 2p | Soft BCE + Utility | 7 mốc | E6 |
| E7 | Log-Logistic 2p | Soft BCE + Utility | 505 mốc | **E6** |

**Tổng 5 checkpoint types cho 7 experiment variants**, không tính seed/hyperparameter sweep. Reuse E1 checkpoint nếu metadata, split, loss và evaluation protocol trùng khớp; nếu không thì retrain. E3/E4 và E6/E7 chỉ khác search policy; calibrate lambda riêng cho mỗi candidate set.

| So sánh | Yếu tố được kiểm chứng |
|---|---|
| E1 vs E2 | Monotonicity. |
| E2 vs E3 | Họ hàm Log-Logistic và giảm bậc tự do, cùng monotonicity và cùng 7 budgets. |
| E3 vs E4 | Dense allocation, cùng checkpoint. |
| E1 vs E5 | Utility Loss với independent head. |
| E3 vs E6 | Utility Loss với Log-Logistic tại 7 điểm. |
| E4 vs E7 | Utility Loss với Log-Logistic ở dense search. |
| E6 vs E7 | Dense allocation khi đã học utility. |

**Controls bổ sung nên chạy nếu đủ tài nguyên:**

| ID | Head / loss / policy | Mục tiêu |
|---|---|---|
| C1 | E1 checkpoint + piecewise-linear interpolation trên log K, dense | Liệu chỉ mở rộng budget search mà không cần parametric modeling đã đủ? |
| C2 | Monotonic 7-head + BCE + Utility, 7 mốc | Tách utility × monotonicity × parametric modeling đầy đủ hơn (E2 vs C2, C2 vs E6). |
| C3 | Text-only 7-head + BCE, 7 mốc | Tái sử dụng E0 text-only nếu phù hợp. |
| C4 | Text-only Log-Logistic + BCE, 7 và 505 mốc | Đối chứng modality shortcut với E3/E4. |
| C5 | Text-only Log-Logistic + BCE + Utility, 7 và 505 mốc | Kiểm tra utility có tăng giá trị thông tin vision hay chỉ cải thiện text prior. |
| C6 | Bounded Power-Law 2p + BCE, 7 và 505 mốc | So sánh họ hàm với thiết kế gốc; optional, không nằm trong 5 checkpoint chính. |

C1 không cần train. C3/C4/C5 giữ text-only pipeline E0 hiện tại, chỉ thay head/loss theo config. Có thể thêm paired original-vs-shuffled-image diagnostic trên held-out split; shuffle cố định theo QA hoặc frame, giữ text và các yếu tố khác, không dùng test để chọn model.

---

## 3. Model implementation

### 3.1. E1/E5 — Independent 7-head

Giữ nguyên `Linear(bottleneck, 7)`.

$$
\hat d_{i,j}=\sigma(z_{i,j}).
$$

Không thêm monotonic penalty hoặc projection. E5 chỉ khác training objective.

### 3.2. E2 — Monotonic 7-head

Vẫn `Linear(bottleneck, 7)`. Cho raw output $z\in\mathbb R^7$:

$$
\ell_0=z_0,\quad
\ell_j=z_0-\sum_{m=1}^{j}\operatorname{softplus}(z_m),
\quad \hat d_j=\sigma(\ell_j).
$$

```python
def monotonic_logits(raw):
    raw = raw.float()                  # [B, 7]
    first = raw[:, :1]                  # [B, 1]
    drops = F.softplus(raw[:, 1:])      # [B, 6]
    return torch.cat(
        [first, first - drops.cumsum(dim=-1)], dim=-1
    )                                  # [B, 7]
```

Đảm bảo $\hat d_0\ge\hat d_1\ge\ldots\ge\hat d_6$. Khác Log-Logistic, 6 khoảng giảm logit được học riêng. Không yêu cầu diminishing returns, không ép theo một họ hàm, và không isotonic-smooth ground truth mặc định.

### 3.3. E3/E4/E6/E7 — Log-Logistic 2p

Đổi lớp output cuối thành `Linear(bottleneck, 2)`, không thay backbone.

$$
\alpha_i=z_{i,0},\quad\beta_i=\operatorname{softplus}(z_{i,1})>0,
\quad u(K)=\ln(K/8),
$$
$$
\ell_i(K)=\alpha_i-\beta_i u(K),\quad
\hat d_i(K)=\sigma(\ell_i(K)).
$$

```python
def log_logistic_logits(raw, budgets):
    raw = raw.float()                        # [B, 2]
    budgets = torch.as_tensor(budgets, device=raw.device,
                              dtype=torch.float32) # [M]
    u = torch.log(budgets / 8.0)
    alpha = raw[:, 0:1]
    beta = F.softplus(raw[:, 1:2])
    return alpha - beta * u[None, :]         # [B, M]
```

- Training: luôn `budgets = K7`, output decoded `[B, 7]`, loss dùng trực tiếp logits.
- Inference: `K7` hoặc `arange(8, 513)`; output `[B, 7]` hoặc `[B, 505]`.
- Cần lưu raw alpha/beta (hoặc đủ tham số tái tạo curve) trong prediction cache cho cả policy; không lưu 7 điểm rồi fit lại mỗi sample.
- Không tạo independent linear head cho 505 budgets, không thêm nhãn giả/interpolation label trong training.
- Alpha là logit degradation tại K=8. Beta là tốc độ giảm theo log-budget trên logit scale; không trực tiếp bằng độ phức tạp ảnh.
- Đây là hàm liên tục của K thực, **nhưng số token được cấp vẫn nguyên**.
- Không ép $d(512)=0$. Log-Logistic có giới hạn 0 khi K tiến tới vô cực, không nhất thiết bằng 0 trong miền hữu hạn.

Marginal utility theo token có dạng:

$$
-\frac{\partial \hat d_i}{\partial K}
=\frac{\beta_i}{K}\hat d_i(K)(1-\hat d_i(K)).
$$

Hàm giảm đơn điệu không đảm bảo convex toàn miền. Không dùng Newton hoặc nghiệm stationary làm policy chính vì có thể tìm nhầm cực trị; dùng exhaustive integer grid ở mục 5.

### 3.4. Optional C6 — Bounded Power-Law

$$
a_i=\sigma(z_{i,0}),\quad b_i=\operatorname{softplus}(z_{i,1}),
\quad\hat d_i(K)=a_i\exp(-b_i\ln(K/8)).
$$

Để dùng logits BCE ổn định, tính $\log p=\operatorname{logsigmoid}(z_0)-b\ln(K/8)$ và $\operatorname{logit}(p)=\log p-\log(-\operatorname{expm1}(\log p))$, với clamp epsilon phù hợp khi log p quá sát 0; hoặc dùng probability BCE với clamp được ghi rõ. Không truyền probabilities vào BCEWithLogits. Giữ `cost_i(K)` và exhaustive search giống E4. Shifted Power-Law 3p chưa cần implement ở phase chính; nếu bổ sung, floor c là asymptote chứ không phải degradation tại K=512.

### 3.5. API/checkpoint contract

Gợi ý interface (điều chỉnh vào API repo thật, không phá compatibility):

```python
raw = router.encode_and_predict(batch)          # [B, 7] or [B, 2]
logits = router.decode_logits(raw, budgets=K7)  # [B, 7]
pred_d = logits.float().sigmoid()
```

Giữ `forward(batch)` trả logits tại 7 mốc nếu caller hiện tại kỳ vọng vậy; expose raw parameters/decoder riêng cho dense policy. Nếu API gốc khác, dùng adapter tương thích. Lưu `head_type`, `base_budgets`, `loss_type`, utility config/statistics, backbone config, split/seed, checkpoint schema version. Existing checkpoints không có metadata phải mặc định independent head khi khớp shape E1, không tự diễn giải 7 logits thành hai tham số.

Khởi tạo head dùng init hiện tại của E1; lưu head initialization. Nếu monotonic/power-law init gây saturation, chỉ thử cải tiến init ở validation như một variant riêng và replay cùng seed. Không bí mật tuning riêng một head.

---

## 4. Marginal Utility Loss

### 4.1. Động lực

Allocation tối ưu $\hat d_i(K)+\lambda C_i(K)$, nên sự khác biệt degradation giữa các budget và chi phí tương ứng quyết định liệu cấp thêm tokens có đáng không. Fitting value bằng BCE không trực tiếp nhấn mạnh các sai số về slope. Utility Loss tái trọng số supervision sẵn có; không mang thêm thông tin độc lập.

Không supervise analytic derivative trực tiếp vì nhãn thật chỉ có 7 mốc; dùng average utility trên 6 khoảng giữa hai mốc liền kề.

### 4.2. Định nghĩa

Với $j=0,\dots,5$:

$$
g_{i,j}=\frac{d_i(K_j)-d_i(K_{j+1})}
{C_i(K_{j+1})-C_i(K_j)},\qquad
\hat g_{i,j}=\frac{\hat d_i(K_j)-\hat d_i(K_{j+1})}
{C_i(K_{j+1})-C_i(K_j)}.
$$

$C_i(K)$ là **chính hàm cost của allocation** (TFLOPs prefill theo physical tokens), không lẫn với K hoặc dùng log K làm mẫu số. Nếu cost phụ thuộc prompt length, từng QA có cost vector riêng `[B,7]`. Reuse helper cost hiện có; nếu pipeline chưa truyền prompt metadata lúc train thì bổ sung cost cache theo QA ID, không thay features/split.

$g>0$: tăng budget làm giảm degradation; $g<0$: degradation tăng; $g=0$: không thay đổi. Nếu cost không tăng nghiêm ngặt do physical token rounding thì báo cáo chi tiết, mask khoảng có $\Delta C\le0$ nếu đúng là cost bằng nhau, fail nếu cost giảm bất hợp lý; không thay delta cost bằng một số epsilon để tạo utility cực lớn. Kiểm tra finite trước loss.

### 4.3. Normalization và Huber

Mỗi khoảng budget có độ lớn utility khác nhau. Để tránh early intervals áp đảo, dùng scale riêng từng khoảng tính **chỉ trên training split**, cố định trong validation/test.

Default được đề xuất (không phải hyperparameter đã được xác minh): RMS utility theo cột, không trừ mean vì zero mang ý nghĩa no benefit.

$$
s_j=\max\left(\sqrt{\frac{1}{N_j}\sum_i g_{i,j}^2},\ s_{\mathrm{floor}}\right),
\qquad
s_{\mathrm{floor}}=\max(10^{-12},10^{-3}\operatorname{median}_{j:s_j^{raw}>0} s_j^{raw}).
$$

Nếu tất cả raw RMS bằng 0 thì lấy floor 1e-12 và ghi log. Excludes invalid intervals from RMS, log support counts và mask; nếu một cột hoàn toàn thiếu valid observations, bỏ cột đó khỏi utility training và báo cáo. Tránh amplification ở near-constant intervals. Nếu thay RMS bằng robust scale, thực hiện như ablation riêng.

$$
\mathcal L_{\mathrm{utility}}=
\operatorname{mean}_{i,j\text{ valid}}
\operatorname{Huber}_{\delta=1}
\left(\frac{\hat g_{i,j}}{s_j},\frac{g_{i,j}}{s_j}\right).
$$

$$
\boxed{\mathcal L=\mathcal L_{\mathrm{SoftBCE}}+\gamma\mathcal L_{\mathrm{utility}}.}
$$

BCE giữ nguyên implementation baseline, weights và mask nếu có. Utility được tính từ sigmoid probabilities, **không lấy hiệu logits**. Utility normalization làm các khoảng có trọng số khác nhau so với raw cost-aware error; vì vậy phải báo cáo cả raw utility metrics và allocation performance.

Pseudo-code (adapt input mask semantics của repo):

```python
def utility_loss(logits, target_d, costs, scale, label_valid=None):
    pred = logits.float().sigmoid()          # [B, 7]
    gt = target_d.float()
    cost = costs.float()
    dc = cost[:, 1:] - cost[:, :-1]         # [B, 6]
    valid = torch.isfinite(dc) & (dc > 0)
    valid &= torch.isfinite(gt[:, :-1]) & torch.isfinite(gt[:, 1:])
    if label_valid is not None:
        valid &= label_valid[:, :-1] & label_valid[:, 1:]
    valid &= torch.isfinite(scale)[None, :] & (scale[None, :] > 0)
    if not torch.isfinite(pred).all():
        raise ValueError("Non-finite predicted degradation")
    if not valid.any():
        return pred.sum() * 0.0  # count and warn; do not silently skip forever
    row, col = valid.nonzero(as_tuple=True)
    g_hat = (pred[row, col] - pred[row, col + 1]) / dc[row, col]
    g = (gt[row, col] - gt[row, col + 1]) / dc[row, col]
    return F.huber_loss(g_hat / scale[col], g / scale[col],
                        delta=1.0, reduction="mean")

logits = router.decode_logits(raw, K7)
loss_reg = existing_soft_bce(logits, target_d)  # preserve existing mask handling
loss_u = utility_loss(logits, target_d, costs, train_utility_scale)
loss = loss_reg + gamma * loss_u
```

Log từng loss riêng, weighted loss, gradient norms (ít nhất diagnostic tại một vài batch), distribution g theo khoảng, sign accuracy (có tolerance cho g gần zero), và ratio \(\gamma L_u / L_{reg}\). Khi gamma=0 thì không cần cost/scale trong train path; loss và gradient phải tương đương BCE baseline.

### 4.4. Hyperparameter selection

- **Phase smoke:** gamma=0 và gamma=0.1 để kiểm tra pipeline.
- **Phase validation sweep:** gamma ∈ {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}; có thể rút gọn {0.05, 0.1, 0.5} nếu compute hạn chế. Huber delta=1 mặc định.
- Tune E5 và E6 trên validation với cùng sweep budget, cùng seeds; không đảm bảo gamma tối ưu giống nhau. Báo cáo cả common-gamma comparison nếu muốn tách ảnh hưởng architecture.
- Chọn gamma/checkpoint ưu tiên validation allocation mean degradation tại K targets 64/76 (mean của hai giá trị hoặc metric cố định từ trước), report CVaR95 và MSE như diagnostics. Để fairness, mọi variant dùng cùng selection criterion; nếu E1 cũ dùng val MSE thì report thêm kết quả theo legacy criterion hoặc rerun E1 theo tiêu chí chung.
- Với dense model, tuning utility ban đầu tại 7 mốc vì val labels có 7 điểm. Không dùng interpolated degradation như ground truth để chọn gamma.
- Sau chọn hyperparameter, test với ít nhất 3 seed nếu khả thi; một seed pilot chấp nhận nhưng phải ghi rõ.

### 4.5. Utility target variants (sau core experiments)

Log-Logistic và monotonic head không thể dự đoán $g<0$. Đây là misspecification có chủ ý, không phải lỗi autograd. Trước tiên dùng U1 để không sửa nhãn ngầm.

| ID | Utility target | BCE target | Ghi chú |
|---|---|---|---|
| U1 (default) | Raw signed g | Original d | Giữ cả negative utility. |
| U2 | max(g, 0) | Original d | Giảm xung đột với monotonicity nhưng có thể bias slope lên. |
| U3 | finite difference của isotonic decreasing fit trên d | Original d | Projection từng mẫu 7 điểm, equal weights mặc định. |

U2/U3 chỉ đổi utility target; BCE target giữ nguyên để tách các yếu tố. Nếu muốn smooth cả BCE target thì tạo variant riêng. Recompute RMS scales từ training targets tương ứng mỗi U. Báo cáo rate/magnitude negative utilities, fit residual, raw-ground-truth eval; không đánh giá bằng nhãn đã smooth thay cho nhãn gốc. Không mặc định U2/U3 tốt hơn U1.

---

## 5. Allocation và calibration

### 5.1. Candidate grids và cost

$$
\mathcal K_{dense}=\{8,9,\ldots,512\},\qquad |\mathcal K_{dense}|=505.
$$

Với cả hai grids:

$$
K_i^*(\lambda)=\arg\min_{K\in\mathcal K}
[\hat d_i(K)+\lambda C_i(K)].
$$

Theo design gốc:

$$
C_i(K)=\frac{\texttt{llm\_prefill\_flops}(\texttt{physical\_tokens}(\text{prompt}_i,K))}{10^{12}}.
$$

Xác minh units thật trong repo; không gọi lần nữa /1e12 nếu helper đã trả TFLOPs. Không tự thay bằng chi phí tuyến tính K. Giữ K tăng dần, tie-break ưu tiên K nhỏ nhất một cách deterministic. Không round K sau allocation. Nếu candidate không khả thi với input cụ thể (available tokens nhỏ hơn hoặc selector constraint), mask candidate trước argmin và report constraint; không clip ngầm sau khi calibrate.

```python
# Pseudocode; select_valid must reject samples without any feasible budget.
objective = pred_d.float() + lambda_ * cost.float()  # [B,M]
objective = objective.masked_fill(~feasible, float("inf"))
idx = objective.argmin(dim=-1)
selected_k = grid[idx]
```

Cache pred/cost matrices hoặc raw params + batched cost computation. Với 34k × 505 FP32 mỗi matrix ~66 MiB, cân nhắc CPU chunking nếu memory giới hạn. Không chạy lại backbone cho mỗi candidate hoặc mỗi lambda. Cấm backprop qua hard argmin trong nhóm này.

C1 interpolation: với K nằm giữa K_j và K_{j+1}, $t=(\ln K-\ln K_j)/(\ln K_{j+1}-\ln K_j)$, $\hat d(K)=(1-t)\hat d(K_j)+t\hat d(K_{j+1})$. Tại endpoints phải khớp chính xác E1 predicted probabilities. Không ép monotonic C1.

### 5.2. Calibration protocol

Primary target mean K ∈ {64,76,153}; ưu tiên 64/76. Với từng checkpoint, candidate grid, target và seed, calibrate lambda riêng trên **validation predictions** và validation costs, không dùng labels trong phép bisection. Freeze lambda trên test và downstream inference.

Nếu actual cost tăng theo K, selected cost và K không tăng theo lambda (cùng tie-break). Mean K là hàm bậc thang; bisection không đảm bảo khớp chính xác target. Bisection trên log lambda, xử lý lambda=0 riêng, bracket từ policy hiện tại hoặc mở rộng đến khi target nằm giữa hai endpoints. Dừng theo tolerance/iteration limit (ví dụ 80 iterations), lưu hai lambda kẹp và realized means/costs.

- Với constrained budget, chọn nghiệm khả thi có mean K lớn nhất trong các nghiệm tìm được mà không vượt target; không ép làm tròn average K hoặc gán ngẫu nhiên để khớp số. Nếu không feasible, báo cáo thay vì impute.
- Report validation target, realized validation budget, actual test mean K và deviation. Test có thể khác val dù lambda được cố định.
- Nếu repo trước đây calibrate trực tiếp trên toàn bộ unlabeled test inputs, giữ chế độ tương thích riêng `transductive_unlabeled` cho cả baselines/variants để so sánh matched-budget; ghi nhãn rõ, không trộn với held-out-val calibration. Primary kết quả dùng validation calibration; không dùng GT để điều chỉnh lambda.
- Để kiểm tra fairness khi prompt lengths thay đổi, thêm calibration mode theo mean TFLOPs (dùng cùng Lagrangian policy, thay chỉ statistic mục tiêu trong bisection). Match budget cost với E1 trên validation; báo cáo actual test cost. Equal mean K không đảm bảo equal compute.
- Không tuyên bố unique lambda hoặc exact budget nếu có tie/step. Không coi bisection Lagrangian trên integer grid là exact global constrained multi-choice optimum trong mọi trường hợp.

### 5.3. Generation

Truyền K_i đúng tới selector giữ top-K của scoring method hiện có. Verify số retained visual tokens, số text/special tokens, quota trên cameras, position IDs, attention masks và padding. Không đổi pruning stage, ranking hoặc answer-generation config. Với dense budgets, test batch=1 và batch size benchmark hiện có (tài liệu gốc đề cập batch=8, phải kiểm tra config thực). Report mean logical K và padded/physical cost riêng. Đừng mặc định dense padding luôn cao hơn.

---

## 6. Evaluation và reporting

### 6.1. Prediction metrics tại 7 điểm (mọi checkpoint)

Dùng raw GT d, cùng held-out QA. Report MSE, RMSE, MAE, Soft BCE, global R², per-budget RMSE/MAE; nếu R² denominator zero thì báo NA. Mọi predicted curve metric ở 7 mốc phải giống nhau giữa E3/E4 và E6/E7 khi dùng cùng checkpoint. Report monotonic violation rate cho E1/E5, beta distribution cho LL, và utility MAE/RMSE raw + normalized, sign agreement, Spearman theo từng khoảng (NA nếu hằng). Stratify theo flat/non-flat và step-like nếu reuse được định nghĩa chính xác từ analysis gốc; không tạo subgroup hậu kiểm để cherry-pick.

### 6.2. Offline allocation metrics (7-point policies)

Đọc degradation thật tại selected K, không dùng predicted d làm metric chất lượng:

$$
\mathrm{deg\%}=100\,\frac1N\sum_i d_i(K_i^*),
\qquad
\mathrm{CVaR}_{95}\%=100\,\operatorname{mean}(\text{largest }\lceil0.05N\rceil\text{ values of }d_i(K_i^*)).
$$

Giữ CVaR convention baseline nếu khác, ghi rõ. Report P50/P95/P99 degradation, budget histogram, mean/std/min/max K, mean cost, padded mean K (nếu có runtime). Thêm fixed-K baselines tại supported budgets và oracle 7-point với raw labels tại matched budget làm retrospective upper-quality reference; oracle không phải deployable và không được dùng chọn test hyperparameter.

Nếu dùng regret, ưu tiên per-sample fixed-lambda regret trên 7 mốc:
$$
r_i=d_i(K_i^*)+\lambda C_i(K_i^*)-
\min_{K\in\mathcal K_7}[d_i(K)+\lambda C_i(K)].
$$
Đây là diagnostic cho cùng lambda và candidate set, không thay thế matched-budget metrics.

### 6.3. Dense allocation — cực kỳ quan trọng

**Không thể đánh giá chính xác true degradation tại K=43 từ file chỉ có labels 32 và 64.** Tuyệt đối không báo predicted curves hoặc interpolated GT như measured ground truth.

Với E4/E7/C1/C6-dense:
- Metric prediction vẫn tính đúng tại 7 labels.
- Policy có thể report chosen K, mean cost, fraction off-grid, budget distribution và predicted objective — đánh dấu predicted, không phải observed quality.
- Nếu muốn diagnostic interpolation của GT, đưa vào cột riêng tên `proxy_interpolated_deg_pct`, không so ngang như true deg%, không dùng chọn checkpoint.
- Để có true policy degradation: chạy teacher-forcing tại **selected integer K** trên cùng held-out QA (dùng lại nll_ref thật chỉ khi protocol khớp), và/hoặc official downstream generation. Trước tiên pilot cùng QA IDs, rồi full eval nếu có lợi.
- Để kiểm chứng interpolation độc lập với policy, thêm 6 mốc held-out K={12,24,48,96,192,384} trên pilot 500–1000 held-out QA stratified theo task/scene và cố định seed. Các labels này chỉ phục vụ evaluation, không dùng train; nếu muốn tuning dense policy thì tạo tập intermediate validation riêng và khóa test. Dùng cùng ranking/top-K và teacher-forcing protocol như label gốc. Có thể cache để so E4/E7/C1. Mốc phụ chỉ đánh giá interpolation tại mốc đó, không chứng minh chất lượng trên toàn bộ 505 candidate budgets.

### 6.4. Official downstream và efficiency

Theo benchmark gốc, official generation set được báo cáo 16,817 mẫu (cần verify actual manifest); tập này có thể khác router held-out split. Chạy E1–E7 trên cùng QA set, decoding settings, evaluator, ranking, same frozen VLM và actual compute budgets; ưu tiên E1/E3/E4/E5/E6/E7 ở mean K 64/76, sau đó E2 và controls nếu compute hạn chế. Nếu chưa thể chạy toàn bộ, dùng pilot subset chung trước, không dùng test pilot để chọn hyperparameter. Report absolute official metrics và relative retention so với unpruned baseline nếu đã có baseline, kèm definition. Đừng diễn giải reference 98.53% trong tài liệu gốc là accuracy nếu evaluator dùng relative score.

Report:
- official overall/task-wise metrics theo repo (không tự thay evaluator);
- actual logical/padded K, prefill FLOPs, latency end-to-end, prefill latency, TPS, VRAM nếu infrastructure đã hỗ trợ;
- router forward overhead, dense policy search overhead; warm-up, device, dtype, batch size, repeat count;
- mean/std across seeds, paired bootstrap confidence intervals nếu khả thi (bootstrap theo frame/scene nếu QA trong frame/scene phụ thuộc nhau), report difference vs baseline, không chỉ relative improvements.

### 6.5. Modality shortcut diagnostics (secondary)

So text-only vs multimodal với **cùng head/loss/grid**, same split và matched budgets. Delta utility MAE, delta allocation quality, delta downstream, paired shuffle-image diagnostic. Không kết luận utility supervision buộc vision được sử dụng chỉ vì E7 tốt hơn E1. Nếu utility loss chỉ cải thiện text-only và multimodal tương đương, đó là evidence chống giả thuyết visual benefit. Có thể báo cáo alpha/beta theo question template và within-template variation; không gán mặc định alpha cho text, beta cho vision.

---

## 7. Config, cache và outputs

Tên config dưới đây là schema đề xuất, không phải CLI đã tồn tại. Mapping sang parser thực tế; thêm validation cho incompatible combinations.

```yaml
experiment_id: rd_e7
head_type: log_logistic_2p  # independent_7 | monotonic_7 | log_logistic_2p | power_law_2p
loss_type: soft_bce_utility # soft_bce | soft_bce_utility
train_budgets: [8, 16, 32, 64, 128, 256, 512]
utility:
  gamma: 0.1               # pilot; select on validation
  target: raw_signed       # raw_signed | clipped | isotonic
  cost_unit: tflops        # reuse actual baseline cost helper
  normalization: per_interval_train_rms
  huber_delta: 1.0
policy:
  candidate_grid: dense_integer  # discrete_7 | dense_integer
  interpolation: none            # log_k_linear only for C1 independent 7-head
  k_min: 8
  k_max: 512
  calibration_split: val
  calibration_target: mean_k     # or mean_prefill_tflops
  mean_k_targets: [64, 76, 153]
  tie_break: smallest_k
```

Reject dense inference for independent/monotonic 7-head unless explicit interpolation policy is implemented. Ensure utility cost entries keyed by exact QA ID and candidate sequence; fail on mismatched IDs/hash. Cache keys include dataset version, split, model, checkpoint hash, head type, seed, candidate set, importance-ranking config and cost config where relevant. No mixing E1 logits and LL raw params.

Recommended artifacts per run (adapt existing output layout):
- `config_resolved.json`: actual hyperparams, git commit, dataset/split IDs and seeds.
- `checkpoint.pt`: head metadata and state dict.
- `utility_stats.json`: train-only RMS scales, counts, target type, invalid intervals.
- `training_history.csv`: epoch, split, BCE, utility, weighted utility, MSE, allocation diagnostics.
- `predictions_7.pt` or current cache format, including IDs and true 7-point labels if already conventional; save raw params for LL.
- `calibration.json`: lambda, calibration split, target/actual K/compute, bracket, convergence, checkpoint and policy IDs.
- `allocation.csv`: QA ID, selected K, predicted degradation, true degradation if measured (else null), evaluation_source, cost, padding info.
- `summary.csv`: one row per experiment/seed/target with realized budget, metrics, source/protocol, runtime.
- Curves: allocation quality vs realized budget/cost; CVaR vs realized budget; utility error per interval; alpha/beta histograms; observed-vs-predicted examples for smooth/step/non-monotone cases.

Never serialize interpolated truth in a field called true degradation. Use separate `evaluation_source` values e.g. `measured_7`, `measured_selected_k`, `proxy_interpolation`, `generation`, `prediction_only`.

---

## 8. Tests và acceptance checklist

### Unit tests

- E1: default config và legacy checkpoint loading reproduces baseline predictions/loss/policy within reasonable floating-point tolerance; no architecture change.
- Head shapes: independent/monotonic raw [B,7], LL/power raw [B,2]; outputs [B,7] và [B,505] đúng dtype/device.
- E2/LL: decoded probabilities bounded [0,1], non-increasing over increasing K; gradients finite. Test random and extreme logits. LL $K=8$ logit equals alpha; predictions at K7 equal indexed columns from dense grid.
- Utility: exact target prediction → zero loss; hand-check signed differences for a two-budget toy example; positive/negative/zero utility; varying prompt costs; invalid-interval masks; finite-grad test with mixed precision and all flat labels.
- Utility gamma=0: total loss/gradients match BCE, no additional state required.
- Train-derived scales fixed across val/test; no leakage. U2/U3 produce documented targets, and evaluation uses raw labels.
- Policy: compare vectorized argmin with reference loop; deterministic ties; endpoint budgets; single QA; infeasible candidates; K grid length exactly 505; no missing valid selections.
- Calibration: test mean K non-increasing with lambda, target between plateaus, target at min/max, cost mode, bracket expansion, val-to-test lambda freeze, no label access.
- C1: interpolation endpoints exact and works for non-monotonic curves without accidental smoothing.

### Integration tests

- One forward/backward and one short train run per 5 checkpoint types; ensure checkpoint save/reload and config routing.
- E3/E4 use same checkpoint/hash and 7-point predictions; E6/E7 likewise.
- Legacy script still runs without new flags. Verify seeds and split fingerprints identical across variants.
- Run selection/generation smoke on at least 1 QA with non-doubling K (e.g. 43, if feasible), compare actual retained token count, masks, GPU batch with unequal Ks vs batch=1 and padding.
- Validate offline evaluation refuses to treat unknown dense K labels as measured; no accidental interpolation.
- Verify logs contain actual K, lambda, cost units, metric provenance and variant metadata.

### Definition of done

1. Code/config/tests implemented without modifying VLM or data labels in core experiments.
2. Core experiment configurations reproducible; provide exact verified commands using actual repo CLI. Do not invent command syntax; if executing full training is out of scope, list commands and clarify only smoke tests ran.
3. Summary of files changed and migration/compatibility notes.
4. Report tests run, pass/fail, unresolved constraints and any differences from this spec.
5. Provide initial pilot results if resources permit; explicitly distinguish measured, model-predicted, hypothetical and source-reported values.

---

## 9. Recommended implementation / execution order

1. Audit repo and reproduce E1 existing path. Freeze split, eval protocol and target configs.
2. Implement head abstraction, E2 and E3. Validate shapes, gradients, monotonic behavior and backward compatibility.
3. Implement Utility Loss plus train-only cost/statistics cache. Configure E5/E6, perform gamma=0.1 smoke run, then validation sweep using same fairness protocol.
4. Implement dense policy, shared cost helper, calibration on validation, and C1 interpolation. Evaluate E4/E7 using E3/E6 checkpoints respectively.
5. Run 7-point offline comparisons for E1/E2/E3/E5/E6; evaluate utility error and matched-budget allocation diagnostics. Do not skip E5 because it isolates utility independent of parametric modeling.
6. Run dense selected-K teacher-forcing pilots and intermediate-budget validation before full claims about continuous predictive quality.
7. Run official generation/effectiveness and efficiency comparisons at matched actual budgets/cost, then report results for multiple seeds.
8. Optional controls C2–C6, U2/U3, additional models/datasets only after core pipelines and hypotheses are established.

### GO / NO-GO principles

- **GO for monotonicity:** E2 improves validated allocation/tail risk or downstream quality at matched compute relative to E1.
- **GO for parametric modeling:** E3 improves beyond E2; if worse, fixed curve may be too restrictive despite good per-instance fit.
- **GO for dense allocation:** E4 better than E3 and/or E7 better than E6 on truly measured quality vs cost; C1 helps establish whether parametric modeling is necessary.
- **GO for utility:** E5 vs E1 and/or E6 vs E3, E7 vs E4 show better allocation or quality–compute trade-off. Lower utility loss by itself is insufficient. If utility improves independent head but not LL, inspect structural bias and negative target conflict.
- **GO for main contribution:** Held-out downstream or true selected-K evaluation shows consistent quality–compute improvement over strong baselines, with tail risk, runtime and reproducibility reported. Prediction MSE alone need not improve if allocation is measurably better. Conversely a favorable oracle fit alone is not sufficient.
- **NO-GO:** No meaningful gain at comparable realized compute, unstable seed behavior, or dense gains only on interpolated proxy targets. Keep negative results as ablation; avoid adding complexity unsupported by evidence.

**Bản ưu tiên thử trước:** E7 = Log-Logistic 2p + Soft BCE + finite-difference marginal Utility Loss + dense integer budget search. Tuy nhiên không mặc định E7 sẽ thắng; E1–E6 là controls cần có để giải thích kết quả. Các hyperparameters và optional controls trong spec là đề xuất mới, cần xác nhận bằng validation chứ không phải kết quả đã chạy.

