# InternVL sau LoRA: benchmark Top-K bằng CDPruner (Conditional Diversity DPP)

Notebook: [kaggle_internvl_cdpruner_benchmark.ipynb](../notebooks/kaggle_internvl_cdpruner_benchmark.ipynb).

## Phương pháp CDPruner

Áp dụng từ paper *Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs* ([arXiv:2506.10967](https://arxiv.org/pdf/2506.10967), [Theia-4869/CDPruner](https://github.com/Theia-4869/CDPruner)):

- Tại mỗi cấu hình thực nghiệm (`'pre_llm'` trước decoder block 0, hoặc output của decoder layer `8`, `15`, `16`, `17`):
  - Trích xuất hidden states của 1536 visual tokens $\mathbf{H}_v$ và trung bình của từng instruction token đã chuẩn hóa L2 sau ảnh $\bar{\mathbf{H}}_q$.
  - Tính độ tương đồng cosine giữa visual tokens ($\mathbf{L}$) và độ liên quan với câu hỏi ($\mathbf{r}$), chuẩn hóa min-max thành $\tilde{\mathbf{r}} = \frac{\mathbf{r} - \min(\mathbf{r}) + 10^{-6}}{\max(\mathbf{r}) - \min(\mathbf{r}) + 10^{-6}}$.
  - Tạo conditional kernel $\tilde{\mathbf{L}} = \text{diag}(\tilde{\mathbf{r}}) \mathbf{L} \text{diag}(\tilde{\mathbf{r}})$.
  - Chọn Top-K token bằng Fast Greedy MAP Inference (Cholesky) trên $\tilde{\mathbf{L}}$, giữ nguyên thứ tự gốc.
- Đưa Top-K visual tokens đã chọn vào LLM **cắt trước decoder block 0** (`fuse_and_compact(..., topk=True)`), giữ nguyên RoPE positions gốc, sinh câu trả lời greedy natural-EOS (tối đa 512 tokens) và chấm điểm corpus metrics (BLEU1-4, METEOR, ROUGE-L, CIDEr) cho từng layer.

## Chạy trên Kaggle

1. Push code mới lên branch `internvl2-5-2b-benchmark`, upload notebook mới, bật Internet + T4 x2.
2. Attach projected cache (`PROJECTED_CACHE_INPUT`), và attach model FP16 đã merge (`MERGED_MODEL_INPUT`) hoặc điền `ADAPTER_REPO`.
3. Cell 2 mặc định `LAYER_IDS = ['pre_llm', 8, 15, 16, 17]`, `TOP_K = 64`, `BATCH_SIZE = 8`.
4. Run All. Kết quả từng layer lưu tại `/kaggle/working/internvl_cdpruner_outputs/configs/<config>/`, bảng tổng hợp tại `reports/<id>/summary.csv` và `summary.json`, cùng file ZIP kết quả.
