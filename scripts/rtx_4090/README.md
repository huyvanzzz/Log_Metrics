# Lệnh chạy trên Server RTX 4090

Thư mục này chứa các script tự chủ để nộp job qua lệnh `submit ... --gpu-memory 20000` trên server RTX 4090 (mọi dữ liệu nặng và gói tạm chạy hoàn toàn trong `/tmp` của GPU node và tự dọn sạch khi xong; chỉ lưu báo cáo nhẹ `< 5 MB` về `~/my_internvl/`).

## 1. Đo Efficiency 2.000 mẫu (`base`, `mvpruner_153`, `fastv_153`)

```bash
curl -fL -o ~/run_4090.sh https://raw.githubusercontent.com/huyvanzzz/Log_Metrics/internvl2-5-2b-benchmark/scripts/rtx_4090/submit_efficiency.sh && chmod +x ~/run_4090.sh && submit ~/run_4090.sh --gpu-memory 20000
```

- Kết quả lưu tại: `~/my_internvl/outputs_2000/` (`summary.md`, `summary.csv`, `summary.json`, `environment.json`, `run_info.txt`, `efficiency_sample_ids.json`).
- Chạy thêm/riêng cấu hình khác (ví dụ sau này thêm `prune2drive`, `map`, `ours`):
  ```bash
  CONFIGS="base mvpruner_153 fastv_153" submit ~/run_4090.sh --gpu-memory 20000
  ```

## 2. Tải kết quả về máy Windows (chạy trên CMD/PowerShell máy cá nhân, thay `<PORT>` bằng port SSH)

```powershell
scp -P <PORT> -r uet@workspace.duthu.net:~/my_internvl/outputs_2000 D:\AD\outputs_4090
```

## 3. Dọn sạch trên server (chỉ chạy sau khi đã tải về và mở xem `summary.md`)

```bash
rm -rf ~/run_4090.sh ~/my_internvl
```
