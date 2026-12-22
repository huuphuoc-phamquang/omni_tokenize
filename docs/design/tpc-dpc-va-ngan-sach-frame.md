# Chọn token video bằng mật độ (tpc-dpc) và đổi độ phân giải lấy số frame

Tài liệu ghi lại vì sao có cơ chế dpc, nó giải quyết điểm nghẽn nào, cách cài đặt, kết quả lần đầu trên Video-MME, và hướng thứ hai rút ra từ kết quả đó: chia lại ngân sách token giữa số frame và độ phân giải mỗi frame.

Mọi thí nghiệm dùng Qwen2.5-Omni-7B, nén **trước LLM** (hook 1, xem [token-compression.md](token-compression.md)), không huấn luyện lại. Mục tiêu là accuracy cao nhất ở một ngân sách token cố định; OmniZip chỉ là baseline.

## 0. Thiết lập chung

| Thành phần | Giá trị |
|---|---|
| Mô hình | Qwen2.5-Omni-7B, bf16, FlashAttention 2, sinh tham lam, tối đa 100 token |
| Prompt | system prompt mặc định, rồi video và audio, rồi câu hỏi và các lựa chọn |
| Video | 2 frame/giây, tối đa 300 frame, `video_max_pixels` 128·28² |
| Phần cứng | GPU 24 GB, mỗi method chạy trọn trên một card |
| Thống kê | McNemar chính xác và CI 95% bootstrap cho từng cặp; kiểm định siêu bội cho mức trùng lặp câu bị lật giữa hai mức nén; kiểm định dấu cho số câu mất và được |

Số frame tối đa được hạ từ 360 xuống 300. Ở 360 frame, `full` hết bộ nhớ ở 127/500 câu WorldSense: đều là video dài, với 30–34 nghìn token đầu vào, khi bộ nhớ chạm khoảng 22,8 GB. Các câu lỗi đó khiến phép so sánh chỉ còn trên video ngắn và trung bình.

OmniZip (arXiv 2511.14582) gồm ba bước:
- giữ token audio có điểm attention cao trong audio encoder;
- chia ngân sách video cho từng cửa sổ 2 giây theo tỷ lệ audio được giữ;
- chọn token video trong cửa sổ bằng ISTM: DPC-KNN ở frame chẵn, patch thay đổi nhiều so với frame trước ở frame lẻ.

## 1. Điểm nghẽn dẫn đến dpc

Các số liệu trong mục này lấy từ [báo cáo WorldSense](../../reports/worldsense-token-compression.md), trên 500 câu, config `ws_7b_temporal.json`.

### 1.1. Nén 25% chưa làm giảm accuracy, nhưng bộ chọn dựa vào audio thì có

Bộ chọn AV-Align của nhóm thay ISTM ở bước cuối: chấm điểm token hình bằng attention audio→ảnh qua q/k của lớp 0 trong LLM, rồi giữ top-k mỗi frame.

| Method | Token giữ lại | Token vào LLM | Thời gian sinh (trung vị) | Accuracy |
|---|---|---|---|---|
| `full` | 100% | 17.777 | 6,78 s | 44,6 |
| ISTM 36% | 36,4% | 6.646 | 3,83 s | 44,8 |
| AV-Align 36% | 36,4% | 6.646 | 3,92 s | 42,4 |
| ISTM 25% | 24,3% | 4.481 | 3,40 s | 44,8 |
| AV-Align 25% | 24,3% | 4.481 | 3,56 s | 41,4 |

Ở 25% token, ISTM vẫn ngang `full` (khoảng tin cậy khoảng ±3 điểm). AV-Align thấp nhất ở cả hai mức, và khoảng cách với ISTM tăng khi nén sâu hơn: 2,4 điểm ở 36%, 3,4 điểm ở 25%. Ba quan sát củng cố điều này:
- **Không có lợi thế ngay cả ở câu hỏi về âm thanh.** Trên 66 câu thuộc các loại Audio, AV-Align đạt 39,4% (36%) và 37,9% (25%), so với 40,9% của `full`.
- **Mất nhiều hơn được một cách ổn định.** Trên các câu bị lật ở cả hai mức nén, AV-Align mất 30 câu và chỉ được 16 câu so với `full` (kiểm định dấu p ≈ 0,054). ISTM mất 19 và được 18 (p = 1,0).
- **Lệch về một đáp án.** Ở 25%, AV-Align chọn D ở 30,0% số câu, so với 25,8% của `full`, trong khi đáp án đúng là D chỉ ở 22,2%.

Kết quả này cùng chiều với các preprint năm 2026:
- ContextGuard (arXiv 2605.11605), trên chính Qwen2.5-Omni-7B và WorldSense: giữ patch giống audio nhất cho 45,2, thấp hơn chọn ngẫu nhiên (47,4);
- OmniSIFT (arXiv 2602.04804): chọn video chỉ bằng hình tốt hơn dẫn hướng bằng audio kiểu OmniZip.

Một cổng tự động chỉ bật audio khi audio đồng bộ với hình (GCS, 30 câu) gần như không bao giờ mở: giá trị cổng ở phân vị 99 chỉ là 0,054.

### 1.2. Không có tín hiệu "token nào quan trọng" đủ tin cậy

Video đứng trước câu hỏi trong prompt, nên với attention nhân quả chỉ token câu hỏi đọc lại được video. Probe đo attention từ token câu hỏi tới từng cửa sổ video 2 giây, trên 100 câu, ở các lớp 10–18 (notebook 11, config `ws_7b_attn_probe*.json`):

| Lớp | Phần attention vào video | Entropy chuẩn hoá theo cửa sổ (1 = đều) | Spearman cùng video, sau khi khử thiên lệch vị trí |
|---|---|---|---|
| 10 | 3,0% | 0,941 | 0,936 |
| 12 | 5,4% | 0,947 | 0,847 |
| 14 | 8,3% | 0,944 | 0,655 |
| 16 | 8,1% | 0,965 | 0,612 |
| 18 | 3,7% | 0,972 | 0,768 |

- Attention gần như **chia đều** giữa các cửa sổ và dồn về **đầu video**: 10% đầu video nhận 2,97 lần mức chia đều ở lớp 10, 1,66 lần ở lớp 18.
- Hai câu hỏi khác nhau trên cùng một video cho bản đồ attention **rất giống nhau**, tức attention phản ánh video chứ không phản ánh câu hỏi.
- Token ngay trước khi sinh đáp án chỉ dành khoảng 1% attention cho video. Trong khoảng 140 head được xét, chỉ một head có Spearman thấp, và head đó cũng chỉ dành 1,2% attention cho video.

Ý tưởng chọn token theo câu hỏi (nén thô, đọc attention từ câu hỏi, rồi chọn lại) vì vậy đã được dừng.

### 1.3. Ngẫu nhiên trong cụm thắng điểm audio

Bộ chọn tpc (mục 2) chia mỗi frame thành cụm rồi chọn token trong từng cụm. Khi thay điểm AV-Align bằng **điểm ngẫu nhiên** (`scores: "random"`, ban đầu chỉ là ablation), accuracy còn **tăng**: tpc-rand đạt 45,0 ở cả 36% và 25%, hơn AV-Align 3,6 điểm ở 25% (McNemar p = 0,025), và mất 22 câu, được 21 câu so với `full` (cân bằng như ISTM).

Kết luận rút ra: ở bài toán này, **phủ đều các vùng của khung hình quan trọng hơn chọn đúng token "khớp audio"**. Bước chia cụm đã lo phần phủ đều. Bước chọn trong cụm thì đang là ngẫu nhiên, nên có hai nhược điểm:
- không phân biệt token đại diện cho vùng của nó với token nằm ở rìa hoặc token nhiễu;
- kết quả phụ thuộc seed, làm nhiễu phân tích theo từng câu.

dpc thay bước ngẫu nhiên đó bằng một tiêu chí có chủ đích nhưng vẫn giữ tinh thần phủ đều. Tiêu chí được chọn là DPC-KNN, vì ISTM, bộ chọn ngang tpc trên mô hình này, đã dùng nó cho frame chẵn.

### 1.4. Chênh lệch nhỏ giữa các bộ chọn đến từ một nhóm câu dễ lật

Trên WorldSense, tập câu bị lật so với `full` ở mức 36% và ở mức 25% trùng nhau nhiều hơn hẳn mức ngẫu nhiên. Với ISTM, 19 câu mất trùng nhau, trong khi ngẫu nhiên chỉ khoảng 3,3 (p ≈ 1,5·10⁻¹⁵). Các họ method khác nhau cũng lật cùng những câu: ISTM và tpc chung 28 câu, so với kỳ vọng 3,2.
- Tổng cộng có **72 câu (14%)** dễ lật ở ít nhất một họ, và trên nhóm này `full` chỉ đúng 52,8%.
- Với ISTM và tpc, số câu mất và được gần bằng nhau, nên accuracy tổng không đổi.

"Dễ lật" vì vậy là tính chất của câu hỏi (mô hình ở sát ranh giới giữa hai đáp án), không phải của cách nén. Bỏ phiếu giữa các cách nén cũng không giúp (cao nhất 45,4 so với 44,6 của `full`, p = 0,70), vì các cách nén sai cùng chiều trên cùng những câu.

Đọc nội dung các câu dễ lật cho thấy chúng cần **loại thông tin khác nhau**. Phân loại thủ công, sai số khoảng ±2–3 câu mỗi nhóm:

| Nhóm | Số câu | Thông tin cần |
|---|---|---|
| Chi tiết nhỏ, chữ trên màn hình | ~13 | độ phân giải cao ở đúng frame chứa chi tiết |
| Đếm qua cả video | ~12 | phủ đủ theo thời gian |
| Định vị thời điểm, thứ tự | ~8 | thông tin thời gian rõ ràng |
| Âm thanh và lời nói | ~13 | audio đầy đủ |
| Quan hệ không gian | ~10 | đủ token trong một frame |

Không có tín hiệu chọn token nào phục vụ cùng lúc cả năm nhóm. Đây là giới hạn của mọi bộ chọn, kể cả dpc. Bảng này cũng chỉ ra hai trục còn lại để cải thiện: **độ phân giải mỗi frame** và **độ phủ theo thời gian**. Phương pháp 2 (mục 4) đánh đổi đúng giữa hai trục đó.

## 2. Phương pháp tpc-dpc

Bộ chọn là `av_temporal_cluster` trong [video_selectors.py](../../src/omni_tokenize/compression/video_selectors.py). Với mỗi cửa sổ 2 giây gồm T frame, mỗi frame có P token và giữ k token:

1. **Pool theo thời gian.** Với frame t > 0, chỉ xét `pool_factor · k` token (mặc định 1,5k) có cosine thấp nhất so với **cùng vị trí** ở frame t−1. Phần tĩnh lặp lại giữa hai frame bị loại trước. Đây là luật frame lẻ của ISTM, được nới thành một pool thay vì chọn thẳng.
2. **Chia cụm.** Chạy soft k-means cầu (vMF-EM, `quota_clusters` = 10) trên token của frame.
3. **Hạn mức theo cụm.** Chia k cho các cụm theo số token đủ điều kiện (thuộc pool) của từng cụm, làm tròn theo largest remainder (`cluster_quota_topk`).
4. **Chọn trong cụm** theo điểm, cao trước:
   - `scores: "random"`: nhiễu đều, theo seed của lần chạy (tpc-rand);
   - `scores: "dpc"`: điểm mật độ DPC-KNN (tpc-dpc);
   - không đặt: điểm AV-Align.

**Điểm DPC-KNN** (`dpc_scores`, tính song song cho mọi frame), với d = 1 − cos trên embedding đã chuẩn hoá:

- ρᵢ = exp(−trung bình khoảng cách tới 5 láng giềng gần nhất), là mật độ quanh token i;
- δᵢ = khoảng cách tới token gần nhất có mật độ cao hơn; riêng token đặc nhất lấy khoảng cách xa nhất;
- điểm = ρᵢ · δᵢ.

Token có điểm cao là **đỉnh mật độ**: nó đại diện cho vùng của mình và nằm xa các token đặc hơn. Trong một cụm, các token đứng đầu vì vậy là các đỉnh tách biệt chứ không dồn vào một chỗ. Kết quả là tất định.

Chi phí: một ma trận khoảng cách P×P cho mỗi frame trong cửa sổ đang xét, với P vài trăm token, không đáng kể so với prefill.

Cài đặt: commit `1f97fd9`, có hai test trong [test_omnizip.py](../../tests/test_omnizip.py):
- DPC đặt mỗi cụm một đỉnh lên đầu;
- tpc với random và với dpc đều giữ đúng ngân sách token.

## 3. Thí nghiệm lần 1

### 3.1. Thiết lập

| | Giá trị |
|---|---|
| Dữ liệu | Video-MME, `videomme_360.json` (bản 360 câu của `videomme_20per_type.json`, dựng lại sau khi file đó bị thay bằng bản 180 câu ngày 14/11): 360 câu, 120 câu mỗi mức `duration` (short dưới 2 phút, medium 4–15 phút, long 30–60 phút) |
| Lấy frame | 2 fps, tối đa 300 frame, `video_max_pixels` 100352; trên server mỗi cặp frame thành 144 token (252×448 với video 16:9) |
| Ngân sách | 36% (`rho_audio` 0,4, `rho_video` 0,7) và 25% (`rho_audio` 0,6, `rho_video` 0,8, `video_drop_range` [0,45; 0,85]); tỷ lệ giữ thực tế 38,2% và 25,6% |
| Method | `full`, ISTM, AV-Align, tpc-rand, tpc-dpc, mỗi method có nén ở hai mức; cùng `pool_factor` 1,5 và 10 cụm |
| Config | [vmme_7b_temporal.json](../../configs/vmme_7b_temporal.json), tag `vmme_omni7B_temporal_f300` |
| Đánh giá | notebook 01 (accuracy, so cặp McNemar và bootstrap CI), notebook 12 (câu bị lật, lặp lại giữa hai mức nén, theo `duration` và `domain`) |

### 3.2. Kết quả

Accuracy trên 360 câu chung:

| Method | 36% | 25% |
|---|---|---|
| `full` | 63,3 | 63,3 |
| AV-Align | 60,8 | 55,3 |
| ISTM | 61,4 | 60,0 |
| tpc-rand | **62,5** | 57,8 |
| tpc-dpc | 60,8 | **60,3** |

So cặp:
- **dpc với rand:** ở 25%, dpc hơn 2,5 điểm (15 câu chỉ dpc đúng, 6 câu chỉ rand đúng, p = 0,078). Ở 36%, dpc kém 1,7 điểm (p = 0,26).
- **dpc 25% với AV-Align 25%:** hơn 5,0 điểm (p = 0,025).
- **dpc 25% với `full`:** không khác biệt có ý nghĩa (p = 0,14). Ngược lại, tpc-rand 25% thua `full` có ý nghĩa (p = 0,008).

Theo `duration`:

| | full | ISTM 36 / 25 | AV 36 / 25 | rand 36 / 25 | dpc 36 / 25 |
|---|---|---|---|---|---|
| short | 71,7 | 70,0 / 70,0 | 65,8 / 55,8 | 71,7 / 65,0 | 71,7 / 70,8 |
| medium | 60,8 | 59,2 / 57,5 | 65,0 / 58,3 | 60,8 / 57,5 | 59,2 / 56,7 |
| long | 57,5 | 55,0 / 52,5 | 51,7 / 51,7 | 55,0 / 50,8 | 51,7 / 53,3 |

Phân tích câu bị lật (notebook 12):
- Tập câu mất so với `full` **trùng rất mạnh** giữa hai mức nén của cùng một họ, và giữa các họ với nhau. Riêng rand và dpc chung 24 câu dễ lật trong khoảng 30 câu mỗi bên, trong khi ngẫu nhiên chỉ khoảng 2,6 (p ≈ 1e-26).
- Nhóm câu mọi cách nén đều làm hỏng là câu cần **chi tiết nhỏ trong khung hình**: OCR (tên cầu thủ, tỉ số), thuộc tính (màu sắc), đếm, thứ tự các bước.
- Bỏ phiếu giữa 9 cấu hình đạt 61,7, không vượt `full`.

### 3.3. Kết luận

1. **dpc chưa tốt hơn rand một cách có ý nghĩa thống kê.** Chênh lệch đổi chiều giữa hai mức nén và nằm trong khoảng nhiễu của 360 câu. Ưu điểm chắc chắn của dpc là tính tất định.
2. **Phần lợi của dpc nằm ở video ngắn.** Ở 25%, dpc hơn rand 5,8 điểm trên nhóm short và gần giữ nguyên `full`. Video ngắn không bị cắt frame, các frame liền nhau rất giống nhau, nên chọn token đại diện có tác dụng.
3. **Điểm nghẽn ở video dài là số frame, không phải cách chọn token.** Video 30–60 phút bị lấy còn 300 frame, khoảng 1 frame mỗi 6–12 giây. Mọi method mất 2–6 điểm ở medium và long, và các bộ chọn chênh nhau trong khoảng nhiễu. Khi cảnh chứa đáp án không nằm trong frame nào, chọn token tốt hơn trong frame không cứu được.
4. **Câu bị lật là tính chất của câu hỏi**, tức các câu mô hình đang ở sát ranh giới giữa hai đáp án. Kết quả này lặp lại đúng như trên WorldSense (mục 1.4). Không thể đọc chênh lệch 1–2 điểm giữa các bộ chọn như một cải thiện thật.

Hệ quả: hướng tiếp theo nên **tăng số frame cho video dài mà không tăng tổng token**, tức đổi bớt độ phân giải mỗi frame lấy độ phủ theo thời gian.

## 4. Phương pháp 2: ngân sách token video tổng, đổi độ phân giải lấy số frame

### 4.1. Cơ chế

`qwen_omni_utils` (hàm `fetch_video` trong `v2_5/vision_process.py`) có sẵn một ngân sách pixel tổng cho cả video:

```python
total_pixels = ele.get("total_pixels", VIDEO_TOTAL_PIXELS)      # mặc định 128000·28·28·0,9 ≈ 115k token
max_pixels = max(min(VIDEO_MAX_PIXELS, total_pixels / nframes * FRAME_FACTOR), int(min_pixels * 1.05))
max_pixels = min(ele.get("max_pixels", max_pixels), max_pixels)
```

Một token video ứng với một ô 28×28 trên một cặp frame, nên tổng token video ≈ `total_pixels / 784`. Khi số frame tăng, mỗi frame tự thu nhỏ để tổng không vượt ngân sách. Video ngắn không chạm ngân sách nên giữ độ phân giải như cũ.

Trước đây cơ chế này không hoạt động vì hai lý do:
- trần mặc định khoảng 115k token, quá xa mức thực tế (khoảng 21,6k token video ở 300 frame);
- `min_pixels` mặc định là `VIDEO_MIN_PIXELS` = 128·28·28, đúng bằng `video_max_pixels` đang dùng, nên frame không thể nhỏ hơn mức hiện tại.

Thay đổi (commit `feat(eval): set max_frames, total_pixels and min_pixels per method`):
- runner cho phép từng method đặt `max_frames`, `total_pixels` và `min_pixels` (truyền thẳng vào khối video của `qwen_omni_utils`);
- `_RUNNER_KEYS` thêm ba khoá này để bộ nén không nhận chúng;
- method không khai báo các khoá này chạy như trước.

### 4.2. Chọn ngân sách

Một bản ghi thực tế ở 300 frame: `n_input_tokens` 29.276 = video 21.600 + audio 7.500 + khoảng 176 token text. Để tổng đầu vào ở 480 frame không vượt mức đang chạy, ngân sách đặt cho **riêng phần video** là 21.600 token:

| Khoá | Giá trị | Lý do |
|---|---|---|
| `max_frames` | 480 | gấp 1,6 lần độ phủ thời gian cho video dài |
| `total_pixels` | 21.600 × 784 = 16.934.400 | bằng số token video của bản 300 frame |
| `min_pixels` | 32 × 784 = 25.088 | hạ mức sàn để frame được phép nhỏ lại |
| `video_max_pixels` | 144 × 784 = 112.896 | khi đã hạ sàn, server không còn ép frame lên 144 token; phải đặt trần đúng 144 để video ngắn giữ độ phân giải như bản 300 frame |

Kết quả dự kiến với video 16:9, tính bằng `smart_resize` của bản `qwen_omni_utils` local:
- video tới 300 frame: 144 token mỗi cặp frame, như cũ;
- video 480 frame: khoảng 84 token mỗi cặp frame, tổng khoảng 20.200 token video, tức tổng đầu vào không vượt mức của bản 300 frame.

Bản `qwen_omni_utils` cài trên server làm tròn kích thước khác bản local (local cho 120 token, server cho 144 token ở cùng cấu hình), nên cần kiểm tra lại bằng bản ghi đầu tiên (mục 5.3).

## 5. Thí nghiệm lần 2

### 5.1. Thiết lập

Cùng dữ liệu, cùng config và tag `vmme_omni7B_temporal_f300` để notebook so cặp trực tiếp với lần 1. Thêm hai nhóm method.

**Đổi frame lấy độ phân giải** (mục 4):

| Method | So với |
|---|---|
| `full_f480` | `full` (300 frame): tác động của riêng việc lấy frame |
| `omnizip_35_0_tpc15_k10_dpc_f480` | `omnizip_35_0_tpc15_k10_dpc` |
| `omnizip_25_0_tpc15_k10_dpc_f480` | `omnizip_25_0_tpc15_k10_dpc` |

**Nén sâu 10%:** `omnizip_istm_10`, `omnizip_10_0` (AV-Align), `omnizip_10_0_tpc15_k10_rand` và `omnizip_10_0_tpc15_k10_dpc`. Tham số giống bản 25%, chỉ đổi `rho_audio` 0,85, `rho_video` 0,92 và `video_drop_range` [0,8; 0,98]. Dự kiến giữ khoảng 17–20% audio và 7–8% video, tổng khoảng 10%. Ở ngân sách này còn rất ít token, nên đây là chỗ rand và dpc có cơ hội tách nhau rõ nhất.

Lệnh chạy, mỗi method một GPU:

```bash
CFG=configs/vmme_7b_temporal.json METHODS="omnizip_istm_10 omnizip_10_0 omnizip_10_0_tpc15_k10_rand omnizip_10_0_tpc15_k10_dpc full_f480 omnizip_35_0_tpc15_k10_dpc_f480 omnizip_25_0_tpc15_k10_dpc_f480" bash scripts/run_methods.sh <gpu> ...
```

### 5.2. Cách đánh giá

- **Notebook 01:**
  - so cặp mỗi method `_f480` với bản 300 frame tương ứng (luật ghép theo `FRAME_KEYS`);
  - so các method 10% với nhau và với `full`;
  - kiểm tra `token_llm` để chắc bản 480 frame không dùng nhiều token hơn;
  - xem bảng accuracy theo `duration`.
- **Notebook 12:** họ `tpc15_k10_dpc_f480` đi qua mọi phân tích theo câu như các họ khác.

### 5.3. Kiểm tra trước khi đọc kết quả

- Với câu có `n_frames` = 480: `n_video_tokens` phải ≤ 21.600.
- Với câu có `n_frames` < 300: `n_video_tokens` phải bằng chính câu đó ở bản 300 frame.
- `full_f480` có thể OOM vì phải decode 480 frame. Nếu vậy, so các method dpc `_f480` với `full` 300 frame.

### 5.4. Giả thuyết

- **Nếu điểm nghẽn ở video dài là độ phủ thời gian**, nhóm long và medium của các method `_f480` sẽ lấy lại một phần trong 2–6 điểm đang mất, còn nhóm short giữ nguyên (đầu vào không đổi).
- **Nếu ngược lại**, nhóm câu OCR và thuộc tính nhỏ sẽ tụt thêm vì frame nhỏ hơn. Khi đó cần chia ngân sách không đều giữa các frame thay vì thu nhỏ đều mọi frame.
- **Ở 10%:** nếu dpc thực sự chọn token tốt hơn rand, khoảng cách giữa hai bên sẽ lớn hơn ở 25%. Nếu không, chênh lệch tiếp tục nằm trong nhiễu.

## 6. Hạn chế

- **Cỡ mẫu nhỏ.** WorldSense có 500 câu, Video-MME có 360 câu (120 câu mỗi mức `duration`). Khoảng tin cậy khoảng ±3 điểm cho cả bộ và ±4,5 điểm cho từng nhóm `duration`, nên chênh lệch 1–2 điểm giữa các bộ chọn không phân biệt được với nhiễu.
- **Một mô hình, một cấu hình video.** Mọi kết quả trên Qwen2.5-Omni-7B với 300 frame. Kết luận "nén 25% không mất accuracy" có thể không đúng với ít frame hơn. MACER (arXiv 2608.01665) dùng 12 frame và báo cáo OmniZip 25% chỉ còn 38,2 so với 46,8 khi không nén.
- **Kiểm định siêu bội giả định hai mức nén độc lập**, trong khi mask của cùng một method ở hai mức rất giống nhau. p rất nhỏ chứng tỏ các câu lật ổn định theo cách nén, chưa chứng tỏ accuracy thay đổi. Thước đo tác động lên accuracy là số câu mất và được.
- **Nhận định "câu dễ lật là câu mô hình không chắc"** mới suy ra từ accuracy của `full` trên nhóm này (52,8% trên WorldSense). Runner chưa ghi xác suất từng đáp án để xác nhận trực tiếp.
- **Probe attention** chỉ chạy trên 100 câu, mỗi lớp chỉ có 16 cặp câu hỏi cùng video.
- **`qwen_omni_utils` trên server làm tròn kích thước frame khác bản local**, nên con số token của phương pháp 2 trong mục 4.2 là ước lượng và cần đối chiếu với bản ghi thật.
- Phần lớn tài liệu so sánh là preprint năm 2026 chưa qua bình duyệt.
