# Thiết kế Quy trình Tạo Nhãn & Huấn luyện Dynamic Token-Budget Router (`K = 8 → 512`)

Tài liệu này mô tả **bản chất, tư duy thiết kế và luồng xử lý từ đầu đến cuối** để tạo bộ nhãn huấn luyện cho mạng **Router chọn số lượng visual token động theo từng mẫu** trong VLM đa góc nhìn (ví dụ 6 camera = 1,536 visual tokens), với 7 mức ngân sách:
$$K = \{8,\; 16,\; 32,\; 64,\; 128,\; 256,\; 512\}$$

---

## 1. Bản chất bài toán & Tổng quan luồng thiết kế

Trong bài toán VLM (đặc biệt là ảnh multiview xe tự hành), độ khó giữa các mẫu rất chênh lệch:
- **Mẫu dễ** (vật thể rõ ràng, câu hỏi chỉ hỏi 1 chi tiết cục bộ): chỉ cần giữ **8–16 visual tokens** sắc nét đúng chỗ là model đã trả lời chính xác như nhìn đủ ảnh.
- **Mẫu khó** (cần tổng hợp nhiều góc camera, đọc chữ nhỏ, suy luận chuỗi CoT dài): cần giữ **256–512 tokens** để không mất bằng chứng thị giác.

Thay vì cắt cố định một tỷ lệ cho mọi mẫu, ta tách hệ thống chọn token thành **2 nhiệm vụ độc lập**:
1. **MLP Scorer** *(chọn token nào)*: Chấm điểm độ quan trọng của từng visual token để xếp hạng từ cao xuống thấp.
2. **Dynamic Budget Router** *(chọn bao nhiêu token)*: Nhìn vào cặp `(ảnh, câu hỏi)` để dự đoán **mức ngân sách $k^* \in \{8, 16, 32, 64, 128, 256, 512\}$ nhỏ nhất** mà model vẫn bảo toàn được chất lượng câu trả lời.

### Sơ đồ tổng thể từ tạo nhãn đến suy luận

```mermaid
flowchart TD
    subgraph S1["Giai đoạn 1: Thu thập NLL gốc (Chạy 1 lần duy nhất trên GPU)"]
        A["Mẫu Train: (Câu hỏi Q, Đáp án GT)<br/>+ Cache visual_embeds sau Connector (1,536 tokens)<br/>+ File Target điểm 1,536 tokens có sẵn"] --> B["Load trực tiếp visual_embeds từ Cache (0 chạy ViT/Connector)<br/>+ Tra bảng embed_tokens cho Q và GT"]
        B --> C1["Nhánh chuẩn (chạy 1 lần):<br/>Forward song song LLM bản Full (1,536 tokens)<br/>-> NLL_ref"]
        B --> C2["Nhánh cắt (dùng File Target có sẵn):<br/>Tạo 7 bản Top-k (8, 16, 32, 64, 128, 256, 512)<br/>giữ đúng thứ tự vị trí gốc -> Forward song song LLM<br/>-> NLL_8 ... NLL_512"]
        C1 --> D["Lưu file gốc trên đĩa:<br/>(id, NLL_ref, NLL_8 ... NLL_512)"]
        C2 --> D
    end

    subgraph S2["Giai đoạn 2: Gán nhãn Ordinal (CPU) & Train Router"]
        D --> E["Tính Confidence Ratio(k) = exp(-(NLL_k - NLL_ref))<br/>Chọn k* nhỏ nhất thỏa Ratio(k) >= tau (max 512)"]
        E --> F["Đổi k* -> 6 nhãn nhị phân Ordinal<br/>(>=16, >=32, >=64, >=128, >=256, >=512)"]
        X1["Input Train: Cache visual_embeds + text_embeds<br/>(Sau Connector — không chạy lại ViT/Connector)"] --> H["Train Router MLP<br/>bằng Ordinal BCE Loss (~5 phút)"]
        F -- "Nhãn giám sát" --> H
    end

    subgraph S3["Giai đoạn 3: Inference (Lúc Test — 0 model phụ)"]
        T["Mẫu Test mới: (Ảnh I, Câu hỏi Q)"] --> T1["ViT + Connector của model lớn<br/>-> visual_embeds + text_embeds"]
        T1 --> T2["MLP Scorer<br/>(Xếp hạng token)"]
        T1 --> T3["Router đã train<br/>(Dự đoán mức k*)"]
        H -. "Trọng số Router" .-> T3
        T2 --> T4["Cắt giữ đúng Top-k* visual tokens<br/>(theo thứ tự vị trí gốc)"]
        T3 --> T4
        T4 --> T5["LLM lớn generate() bình thường<br/>(Giữ nguyên FlashAttention-2)"]
    end
```

---

## 2. Đầu vào cần chuẩn bị trước

Với mỗi mẫu $i$ trong tập train, cần sẵn 4 thành phần:
1. **Dữ liệu văn bản:** Câu hỏi $Q$ và đáp án chuẩn $y_{\text{GT}}$ *(nếu là bài toán có chuỗi suy luận như DriveLMM-o1 thì $y_{\text{GT}}$ bao gồm cả phần `Reasoning + Final Answer`)*.
2. **Cache `visual_embeds` sau Connector có sẵn:** Tensor 1,536 visual tokens đã đi qua Vision Encoder và Connector, lưu sẵn trên đĩa. Nhờ có cache này, cả Giai đoạn 1 (tạo nhãn) lẫn Giai đoạn 2 (train Router) đều **không cần chạy lại ViT hay Connector**.
3. **File Target điểm quan trọng visual tokens có sẵn (từ input):** Vector 1,536 điểm quan trọng đã được trích và lưu sẵn trước đó.
   - *Thiết kế hiện tại:* Dùng **trực tiếp file Target có sẵn** này để sắp xếp và cắt `top-k` khi tạo nhãn cho Router (không cần chờ hay chạy qua MLP Scorer trong bước tạo nhãn). Nhờ vậy luồng tạo nhãn Router hoàn toàn độc lập, sạch và chạy song song với bước train MLP Scorer được.
4. **Phần LLM của model nhỏ đóng băng (Proxy LLM):** Ví dụ LLM của `InternVL2.5-2B`, chỉ dùng ở chế độ suy luận (`no_grad`) để đo độ suy giảm chất lượng — không cần load Vision Encoder hay Connector, không cập nhật trọng số.

---

## 3. Giai đoạn 1: Thu thập dữ liệu gốc $\text{NLL}_k$ (Chạy 1 lần duy nhất offline)

### 3.1. Tại sao dùng `forward()` song song (Teacher Forcing) thay vì `generate()`?
- Trên tập train đã có sẵn đáp án chuẩn $y_{\text{GT}}$.
- Nhờ cơ chế **causal mask** của LLM, khi nối chuỗi `[System + Visual_k + Question + GT]` và chạy **1 lượt `forward()` song song**, xác suất dự đoán từng token $w_t$ trong $y_{\text{GT}}$ **tương đương toán học 100%** với việc sinh tuần tự từng token.
- **Lợi ích:** Nhanh hơn `generate()` hàng chục lần, không cần LLM-as-a-Judge để chấm đúng/sai cho câu trả lời dài, và hoạt động thống nhất cho cả câu trắc nghiệm lẫn câu hỏi mở/reasoning.

### 3.2. Cách tạo 7 phiên bản ảnh cắt `top-k`
Với mỗi mức $k \in \{8, 16, 32, 64, 128, 256, 512\}$:
1. Từ **file Target điểm quan trọng có sẵn**, chọn ra $k$ visual tokens có điểm cao nhất.
2. **Nguyên tắc bắt buộc — Giữ nguyên thứ tự vị trí gốc:** Sau khi chọn xong $k$ chỉ số token, phải **sắp xếp lại các chỉ số theo thứ tự tăng dần ban đầu** trước khi đưa vào LLM. Điều này đảm bảo cấu trúc không gian của ảnh và thứ tự 6 góc camera không bị xáo trộn.

### 3.3. Định nghĩa thước đo $\text{NLL}_k$
Giả sử đáp án chuẩn $y_{\text{GT}}$ gồm $T$ token $(w_1, w_2, \dots, w_T)$. Tại mức cắt $k$, ta đo **Negative Log-Likelihood (NLL)** trung bình riêng trên phần đáp án:
$$\text{NLL}_k = -\frac{1}{T}\sum_{t=1}^{T} \log P_k\!\left(w_t \mid \text{Visual}_k,\; Q,\; w_{<t}\right)$$
- **Bỏ qua phần input khi tính loss:** Chỉ tính trên các token thuộc $y_{\text{GT}}$ (phần system, visual tokens và câu hỏi được che/bỏ qua).
- **Phải chia trung bình cho $T$:** Không lấy tổng theo $T$ để tránh thiên vị theo độ dài câu trả lời (câu 200 từ không bị giá trị lớn gấp 20 lần câu 10 từ).
- **Bản chất:** $\text{NLL}_k$ chính là `CrossEntropyLoss` tiêu chuẩn của LLM. $\text{NLL}_k$ càng nhỏ nghĩa là với $k$ visual tokens đó, model càng tự tin và chính xác khi sinh ra đáp án chuẩn.

### 3.4. Mốc chuẩn $\text{NLL}_{\text{ref}}$ *(chỉ chạy đúng 1 lần duy nhất cho mỗi mẫu)*
Vì `visual_embeds` đã được load thẳng từ **cache sau Connector** (không tốn thời gian chạy ViT/Connector), với mỗi mẫu ta chạy thêm **đúng 1 lượt forward LLM với đủ 1,536 visual tokens (`full`)** để lấy $\text{NLL}_{\text{full}}$ làm mốc chuẩn $\text{NLL}_{\text{ref}}$ (tổng cộng **8 lượt forward LLM/mẫu**: 1 lượt full + 7 mức cắt). Cách này đo chính xác độ suy giảm thực tế so với ảnh gốc 100%.

### 3.5. Dữ liệu lưu ra đĩa
Với mỗi mẫu, **chỉ lưu bộ số gốc** gồm: `id`, `nll_ref`, và 7 giá trị `nll_8, nll_16, nll_32, nll_64, nll_128, nll_256, nll_512`.
- Không gắn cứng ngưỡng $\epsilon$ hay $\tau$ vào bước chạy GPU này. Nhờ vậy, bước nặng nhất chỉ chạy **1 lần duy nhất**; sau này muốn thử bất kỳ ngưỡng nào chỉ mất <1 giây trên CPU để gán lại nhãn.

---

## 4. Giai đoạn 2: Quy đổi Confidence tương đối & Gán nhãn mức $k^*$

### 4.1. Công thức quy đổi sang Tỷ lệ Confidence tương đối
Từ độ chênh lệch loss $\Delta\text{NLL}_k = \text{NLL}_k - \text{NLL}_{\text{ref}}$, ta quy đổi sang **Tỷ lệ Confidence giữ lại so với bản chuẩn**:
$$\text{Confidence Ratio}(k) = \frac{S_{\text{conf}}(k)}{S_{\text{conf}}(\text{ref})} = \frac{\exp(-\text{NLL}_k)}{\exp(-\text{NLL}_{\text{ref}})} = \exp\!\big(-(\text{NLL}_k - \text{NLL}_{\text{ref}})\big)$$

> **Bản chất toán học:** Điều kiện $\text{Confidence Ratio}(k) \ge \tau$ tương đương 100% với điều kiện $\Delta\text{NLL}_k \le -\ln(\tau)$:
> - $\tau = 0.98 \iff \Delta\text{NLL}_k \le 0.020$ *(rất chặt — ưu tiên tối đa độ chính xác)*
> - $\tau = 0.95 \iff \Delta\text{NLL}_k \le 0.051$ *(cân bằng — khuyến nghị làm mốc chính)*
> - $\tau = 0.90 \iff \Delta\text{NLL}_k \le 0.105$ *(cắt mạnh — ưu tiên tối đa tốc độ)*

### 4.2. Tại sao BẮT BUỘC so tương đối với bản chuẩn thay vì đặt ngưỡng tuyệt đối?
Xét 2 ví dụ thực tế trong cùng một bộ dữ liệu:
- **Mẫu A (câu trắc nghiệm ngắn):** Bản chuẩn có confidence trên GT = `0.92`. Nếu cắt xuống `k = 16` bị tụt còn `0.70`, tức chỉ giữ được $0.70 / 0.92 = \mathbf{76\%}$ $\to$ rõ ràng đã mất thông tin quan trọng, cần tăng `k`.
- **Mẫu B (câu hỏi mở / chuỗi reasoning dài 150 từ):** Do có nhiều cách diễn đạt đồng nghĩa khác từ ngữ GT, ngay cả khi nhìn đủ 100% ảnh, confidence trung bình bản chuẩn cũng chỉ là `0.45`. Nếu cắt xuống `k = 16` vẫn đạt `0.44`, tức giữ được $0.44 / 0.45 = \mathbf{97.8\%}$ $\to$ không hề mất thông tin thị giác!

Nếu đặt 1 ngưỡng tuyệt đối (ví dụ `confidence >= 0.75`), toàn bộ các câu hỏi mở kiểu Mẫu B sẽ **không bao giờ qua được ngưỡng** và bị dồn hết nhãn về mức cao nhất `512` một cách oan uổng. So **tương đối với bản chuẩn** loại bỏ hoàn toàn sự chênh lệch này.

### 4.3. Quy tắc chốt nhãn $k^*$ & Xử lý trường hợp biên (Edge Cases)
Duyệt lần lượt từ mức nhỏ nhất đến lớn nhất $k \in \{8, 16, 32, 64, 128, 256, 512\}$:
- **Quy tắc chính:** Chọn mức $k^*$ **đầu tiên (nhỏ nhất)** thỏa mãn $\text{Confidence Ratio}(k) \ge \tau$.
- **Trường hợp 1 — Mẫu quá khó:** Nếu cả 7 mức (kể cả `512`) đều không đạt $\tau$ $\to$ gán nhãn mức cao nhất `label = 6` (tức `k* = 512`).
- **Trường hợp 2 — Nhiễu nhẹ làm $\text{NLL}_k < \text{NLL}_{\text{ref}}$:** Đôi khi cắt bớt nền nhiễu giúp model tự tin hơn cả bản full ($\text{Confidence Ratio} > 1.0$) $\to$ coi là đã thỏa ngưỡng $\ge \tau$ (có thể kẹp trần về `1.0` khi log thống kê).
- **Trường hợp 3 — Lọc mẫu nhiễu (Pre-check, tùy chọn):** Nếu ở bản `full` mà model nhỏ có $\text{NLL}_{\text{ref}}$ quá lớn bất thường (model hoàn toàn không hiểu mẫu đó) thì có thể loại mẫu đó khỏi tập train Router để tránh nhãn nhiễu.
- **Trường hợp 4 — Nâng cấp miễn phí cho câu trắc nghiệm (MCQ)** *(áp dụng cho bộ dữ liệu có câu trắc nghiệm như DriveLMM-o1, không áp dụng cho DriveLM)*: Ngay trong cùng lượt `forward()` song song đó, có thể kiểm tra thêm tại vị trí token đáp án (`A–F`) xem `argmax` có trùng chữ cái GT không $\to$ yêu cầu thỏa cả 2 điều kiện (*giữ $\ge \tau$ confidence* **và** *chọn đúng chữ cái đáp án*).

---

## 5. Giai đoạn 3: Chuyển đổi sang Nhãn Ordinal & Bản chất Hàm Loss

### 5.1. Tại sao dùng **Ordinal Binary Cross-Entropy**?
Ta không dùng Regression đoán cả 7 con số $\Delta\text{NLL}$ và cũng không dùng Cross-Entropy phân loại 7 lớp thông thường:
- **Nhược điểm của Regression 7 số:** Ép mạng MLP nhỏ phải chia đều dung lượng để học phân biệt cả những vùng vô nghĩa (ví dụ loss `1.8` vs `3.5` ở `k = 8`, đều là "chưa đủ"), làm loãng độ sắc nét tại đúng **ranh giới quyết định** quanh $k^*$.
- **Nhược điểm của Cross-Entropy 7 lớp thường:** Coi 7 mức là độc lập không có thứ tự — đoán nhầm `k = 32` thành `k = 64` (sai nhẹ 1 bậc, an toàn) bị phạt nặng ngang đoán nhầm `k = 32` thành `k = 8` (sai nặng, hỏng câu trả lời).
- **Ưu điểm của Ordinal BCE:** Chuyển 1 nhãn có thứ tự thành **6 câu hỏi nhị phân tích lũy** (*"Mẫu này có cần $\ge k_m$ token không?"*). Toàn bộ gradient tập trung 100% vào đúng **ranh giới chuyển trạng thái "chưa đủ $\to$ đã đủ"**, bảo toàn thứ tự tự nhiên $8 < 16 < 32 < 64 < 128 < 256 < 512$ và chịu nhiễu nhãn rất tốt.

### 5.2. Bảng ánh xạ từ 7 mức $k^*$ sang 6 nhãn nhị phân Ordinal
Router có đầu ra gồm **6 logits** tương ứng với 6 ngưỡng tăng dần: $\ge 16,\; \ge 32,\; \ge 64,\; \ge 128,\; \ge 256,\; \ge 512$.

| Chỉ số mức (`label`) | Số token chọn ($k^*$) | $y_1$ ($\ge 16$) | $y_2$ ($\ge 32$) | $y_3$ ($\ge 64$) | $y_4$ ($\ge 128$) | $y_5$ ($\ge 256$) | $y_6$ ($\ge 512$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **8** | 0 | 0 | 0 | 0 | 0 | 0 |
| `1` | **16** | 1 | 0 | 0 | 0 | 0 | 0 |
| `2` | **32** | 1 | 1 | 0 | 0 | 0 | 0 |
| `3` | **64** | 1 | 1 | 1 | 0 | 0 | 0 |
| `4` | **128** | 1 | 1 | 1 | 1 | 0 | 0 |
| `5` | **256** | 1 | 1 | 1 | 1 | 1 | 0 |
| `6` | **512** | 1 | 1 | 1 | 1 | 1 | 1 |

### 5.3. Hàm Loss & Quy tắc suy luận (Inference)
- **Hàm Loss:** Tổng Binary Cross-Entropy trên cả 6 đầu ra (sau hàm Sigmoid $p_m = \sigma(z_m)$):
  $$\mathcal{L}^{\text{ord}} = -\sum_{m=1}^{6} \Big[y_m \log(p_m) + (1 - y_m)\log(1 - p_m)\Big]$$
  *(Ghi chú: Nếu muốn ưu tiên an toàn không cắt thiếu token cho xe tự hành, có thể gắn trọng số phạt nặng hơn nhẹ cho lỗi False Negative — tức đoán `0` khi nhãn thật là `1`.)*
- **Giải mã lúc Inference:** Đếm số ngưỡng có xác suất vượt $0.5$ (tức $\hat{\ell} = \sum_{m=1}^{6} \mathbf{1}[p_m \ge 0.5] \in \{0, 1, 2, 3, 4, 5, 6\}$) $\to$ ánh xạ ngược về mức token tương ứng trong $\{8, 16, 32, 64, 128, 256, 512\}$.
  - *Mẹo điều chỉnh tốc độ lúc test mà không cần train lại:* Thay đổi ngưỡng quyết định $0.5$ (ví dụ hạ xuống `0.4` để giữ nhiều token hơn / an toàn hơn, hoặc tăng lên `0.6` để cắt mạnh / chạy nhanh hơn).

---

## 6. Vị trí đặt Router & Chuyển giao sang Model lớn (Label Transfer)

- **Vị trí đặt:** Đặt **ngay sau Connector** (cùng không gian với MLP Scorer). Router nhận `visual_embeds` + `text_embeds` đã căn chỉnh sẵn của model đích, gom về vector đại diện (pooling / cross-attention) rồi đưa qua MLP nhỏ ra 6 logits.
- **Chuyển giao sang model lớn (`8B / 26B / 72B`):**
  - Toàn bộ khâu đắt nhất (tạo file `NLL_k` trên tập train) **chỉ chạy 1 lần duy nhất trên model nhỏ (`2B`)**.
  - Khi đưa sang model lớn, giữ nguyên bộ nhãn Ordinal từ `2B` và **train lại mạng Router nhỏ (~5 phút)** trên feature sau Connector của model lớn (đóng băng toàn bộ model lớn, không chạy LLM lúc train).
  - **Lúc inference trên model lớn:** Không cần model nhỏ, không cần tokenizer phụ, chạy <1 ms và giữ nguyên 100% **FlashAttention-2**.

---

## 7. Checklist kiểm tra chất lượng bộ nhãn trước khi Train Router

Trước khi bấm train Router, nên kiểm tra nhanh 3 chỉ số sau trên file nhãn vừa sinh:
1. **Phân bố nhãn (Label Distribution):** Vẽ biểu đồ số lượng mẫu rơi vào từng mức `8, 16, 32, 64, 128, 256, 512`.
   - Nếu **>80% mẫu dồn hết vào `8`** $\to$ ngưỡng $\tau$ đang quá lỏng, cần tăng $\tau$ (ví dụ từ `0.90` lên `0.95` hoặc `0.98`).
   - Nếu **>80% mẫu dồn hết vào `512`** $\to$ ngưỡng $\tau$ đang quá chặt (hoặc bảng điểm xếp hạng token chưa tốt), cần nới $\tau$ xuống `0.90–0.95` hoặc kiểm tra lại chất lượng bảng điểm token.
2. **Kiểm tra mẫu dễ vs mẫu khó bằng mắt:** Lấy ngẫu nhiên 5 mẫu được gán nhãn `8` và 5 mẫu được gán nhãn `512` xem có hợp lý trực quan không (ví dụ mẫu `8` thường là câu đơn giản/1 vật thể rõ; mẫu `512` là câu cần nhìn nhiều góc cam hoặc suy luận phức tạp).
3. **Ablation 3 mốc ngưỡng $\tau$:** Chạy thử nhanh 3 bộ nhãn với $\tau \in \{0.90,\; 0.95,\; 0.98\}$ (chỉ tốn ~5 phút train Router cho mỗi mốc trên cùng file `NLL` có sẵn) để chọn điểm cân bằng **Accuracy vs. Số token trung bình** đẹp nhất.
