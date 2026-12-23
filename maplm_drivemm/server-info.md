## 2. Quy tắc an toàn TUYỆT ĐỐI cho Server RTX 4090 (`uet@workspace.duthu.net`)
- **Phần cứng & lệnh nộp job:** `NVIDIA GeForce RTX 4090` (24 GB VRAM, Driver `570.124.04`, **CUDA 12.8**), có Internet trực tiếp (HF, Kaggle, GitHub). Nộp job bằng:
  `submit <script.sh> --gpu-memory <MB>` (với model 8B BF16 ~16 GB weights, cần xin **`--gpu-memory 22000`** hoặc `20000`+; luôn chạy smoke test `--limit` nhỏ trước để kiểm VRAM không OOM).
- **CẤM LÀM ĐẦY `/home/uet`:**
  - `/home/uet` (`workspace`, shared giữa login node và GPU node) chỉ còn trống **~3.9 GB (98% Used)**.
  - **TUYỆT ĐỐI KHÔNG** lưu model, cache, `HF_HOME`, `shared_models`, hay `pip cache` vào `/home/uet`.
  - **TUYỆT ĐỐI KHÔNG** xóa hay sửa `~/.cache/huggingface` (48 GB của server/người khác).
- **BẮT BUỘC dùng `/tmp` trên chính GPU node:**
  - `submit` chạy trên container/GPU node riêng (không thấy `/tmp` của login node), ổ `/` (`/tmp`) trống **~55 GB**.
  - Mọi dữ liệu nặng (`git clone`, tải cache/data, `HF_HOME`, `pip --target`, `OUTPUT_DIR` tạm) phải đặt trong `WORK_TMP="/tmp/uet_run_$$"` ngay trong script chạy trên GPU node, kèm `trap 'rm -rf "$WORK_TMP"' EXIT` để **tự dọn sạch 100%** khi job kết thúc.
  - Chỉ lưu file `.sh` (vài KB) và copy **kết quả cuối cùng nhẹ** (`summary.*`, `predictions.jsonl`...) về `/home/uet/my_.../`.
- **Môi trường Python (KHÔNG SỬA ENV CHUNG):**
  - **KHÔNG dùng conda `(base)`** (`/home/uet/miniconda3`): cài Python 3.14 + PyTorch `cu130` → lỗi `driver too old (12080)`.
  - **Dùng chỉ-đọc env có sẵn:** `export PATH="/home/uet/miniconda3/envs/rg-lora/bin:$PATH"` (Python `3.10.21`, PyTorch `2.8.0+cu128` khớp 100% CUDA 12.8, có sẵn `sdpa_kernel`/FlashAttention, `peft`, `safetensors`, `huggingface_hub`, `filelock`, `tqdm`, `numpy`). **Cấm chạy `pip install` trực tiếp vào `rg-lora`.**
  - Khi cần cài gói tạm vào `$WORK_TMP/pycompat`, bắt buộc dùng:
    `PIP_USER=0 pip install -q --no-cache-dir --no-deps --target "$WORK_TMP/pycompat" ...`
    (server mặc định `PIP_USER=1`, cờ `--no-cache-dir` để ghi 0 byte vào `~/.cache/pip`).
  - **2 lỗi đã gặp với InternVL/InternLM2 trên `rg-lora`:**
    1. Python 3.10 thiếu `hashlib.file_digest` → thêm polyfill 5 dòng vào `$WORK_TMP/pycompat/sitecustomize.py` + `export PYTHONPATH="$WORK_TMP/pycompat:${PYTHONPATH:-}"`.
    2. `sentencepiece==0.2.2` trong `rg-lora` làm `AutoTokenizer.from_pretrained` của InternLM2 trả về `False` (`bool`) → cài tạm `transformers==4.46.3 tokenizers==0.20.4 sentencepiece==0.2.1` vào `$WORK_TMP/pycompat` là hết 100%.
- **Tải kết quả về máy Windows:** chạy từ CMD/PowerShell/WSL local (không chạy trong SSH server), dùng `-P <PORT>` (server không mở port 22):
`scp -P <PORT> -r uet@workspace.duthu.net:~/my_.../outputs D:\AD\...`

## 3. Việc cần làm đầu tiên
Hãy đọc đối chiếu các file sau ở cả 2 repo trước khi đề xuất lệnh/script:
1. Từ repo 2B (`D:\AD\Visualize-InternVL2_5-2B`): `scripts/rtx_4090/submit_efficiency.sh`, `scripts/rtx_4090/README.md`, `internvl_efficiency/`.
2. Từ repo hiện tại (`DriveLMM-o1`): `drivelmm_o1_prune/` và `scripts/run_prune_4090.sh`.

Sau khi đọc xong, hãy báo lại những điểm cần chú ý riêng cho model 8B trên RTX 4090 (VRAM, `batch_size`, cache/model path) và hỏi lại nếu có gì chưa rõ trước khi sửa hay chạy gì.