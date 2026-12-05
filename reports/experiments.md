# Thí nghiệm

Mỗi file trong `configs/` là một thí nghiệm. Trong file, khoá `methods` liệt kê các method so sánh trên cùng tập câu hỏi. Kết quả thô (`<run_tag>__<method>__shard<k>.jsonl`) nằm trên server, tại `results_dir` của từng config, và không được commit. Số liệu tổng hợp chỉ được đọc từ output của notebook tương ứng. File này không chép lại số liệu.

Tên method theo quy ước `omnizip_<giữ %>_<layer>_<biến thể>`:
- `istm`: bộ chọn video ISTM của bài báo OmniZip;
- `L<k>` hoặc `_<k>`: AV-Align mượn q/k của lớp decoder `k`;
- `tp<x>`: lọc theo pool thời gian với `pool_factor = x/10`;
- `tpc<x>_k<K>`: pool thời gian cộng hạn ngạch theo `K` cụm;
- `rand`: thay điểm AV bằng điểm ngẫu nhiên.

| Config | Câu hỏi nghiên cứu | Dữ liệu · số câu · frame tối đa | Method | Notebook |
|---|---|---|---|---|
| `svb_7b.json`, `svb_3b.json` | AV-Align so với ISTM và full ở mức giữ 45% / 35% | ShortVid-Bench · 150 (7B), 500 (3B) · 768 | full, ISTM, AV-Align | `06-ratio-summary-7b` |
| `vmme_7b.json` | Như trên trên Video-MME; thêm lọc thời gian; có dump để đo độ trùng token | Video-MME 20/loại · 10 · 600 | ISTM, AV-Align lớp 0/10, `tp15`–`tp3` | `05-ratio-summary`, `07-ratio-summary-vmme-7b` |
| `svb_7b_layers.json`, `vmme_7b_layers.json`, `salmonn2_7b_layers.json` | Lớp decoder nào cho q/k tốt nhất khi chấm điểm AV | ShortVid-Bench 100, Video-MME 20/loại, video-SALMONN 2 (caption, 100) | full, ISTM, `L0`–`L10` | `03-layers-summary`, `04-compare-layers`, `09-salmonn2-eval` |
| `salmonn2_7b_3b.json` | AV-Align trên tác vụ caption với hai cỡ model | video-SALMONN 2 · 100 · 600 | AV-Align 7B/3B ở 25% / 35% | `09-salmonn2-eval` |
| `ws_mmr.json` | AV-Align so với ISTM và full trên WorldSense | WorldSense 500 · toàn bộ · 128 | full, AV-Align 45%, ISTM | `08-analyze-labels` |
| `smoke.json` | Kiểm tra nhanh pipeline, gồm biến thể MMR | WorldSense · 4 · 128 | AV-Align, AV-Align + MMR | không có |
| `ws_7b_temporal.json` | Lọc thời gian, hạn ngạch cụm và vai trò của điểm audio (so với điểm ngẫu nhiên trong cùng pool) | WorldSense 500 · 200 · 360 | ISTM, AV-Align, `tp*`, `tpc*`, `*_rand`, `c5` | `01-vmme-summary`, `02-vmme-summary-2` |
| `ws_7b_f128.json` | Baseline chính thức: mức trần `full` và ba cách chọn token ở 36%, trên đủ bộ câu hỏi; 128 frame để `full` không OOM (ở 360 frame, 127/500 câu video dài của `full` bị OOM) | WorldSense 500 · toàn bộ · 128 | full, ISTM, AV-Align, `tpc15_k10_rand` | `01-vmme-summary` |
| `ws_7b_gcs.json` | Gated Complement Selection: gate audio có bật không và có giúp không | WorldSense 500 · 30 · 360 · có dump | ISTM, `tpc15_k10_rand`, `gcs_g0_grid`, `gcs_g1`, `gcs_auto` | `10-gcs-summary` |
| `experiments/omnivinci/` | OmniZip trên OmniVinci-9B (env và code riêng) | xem README trong thư mục | | log trong thư mục |

## Trạng thái

- Mọi config trên đã chạy trên server với code trước khi tái cấu trúc (commit `0a312d9`). Kết quả vẫn dùng được, vì code sau tái cấu trúc cho mask giống từng bit trên dữ liệu giả (xem `docs/design/token-compression.md`).
- Với config 30 câu, chênh lệch accuracy giữa các method nằm trong nhiễu. Ví dụ trong `ws_7b_gcs.json`, `gcs_auto` (gate gần như luôn bằng 0) và `tpc15_k10_rand` có mask gần như trùng nhau, nhưng vẫn trả lời khác nhau ở một số câu. Kết luận về accuracy cần chạy đủ bộ câu hỏi.
- `ws_7b_temporal.json` đã chạy đủ 500 câu cho `full`, ISTM, AV-Align và `tpc15_k10_rand` ở 360 frame; `full` lỗi OOM ở 127 câu.
- Đang chạy: `ws_7b_f128.json`.
