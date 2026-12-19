# Nén token cho Qwen2.5-Omni trên WorldSense: chọn token đã chạm trần

## 1. Tóm tắt

Báo cáo này tổng hợp các thí nghiệm nén token audio–video trước LLM cho Qwen2.5-Omni-7B trên 500 câu hỏi WorldSense. Có ba kết luận chính:

1. **Nén còn khoảng một phần tư token không làm giảm accuracy.** Ở mức giữ 24,3% token audio–video, bộ chọn ISTM của OmniZip đạt 44,8%, so với 44,6% của mô hình không nén (`full`). Số token vào LLM giảm từ khoảng 17,8 nghìn xuống 4,5 nghìn.
2. **Chọn token video theo audio gây hại thật.** Biến thể AV-Align (chọn patch video khớp với audio) thấp hơn ISTM 2,4–3,4 điểm. Trên các câu bị lật ổn định, AV-Align mất 30 câu và chỉ được 16 câu so với `full`; hai bộ chọn không dùng audio mất và được gần bằng nhau.
3. **Chênh lệch 1–2 điểm giữa các bộ chọn còn lại không phải nhiễu ngẫu nhiên, nhưng cũng không phải ưu thế của bộ chọn nào.** Chúng đến từ khoảng 14% câu mà mô hình ở sát ranh giới giữa hai đáp án: `full` chỉ đúng 52,8% trên nhóm này, và mọi cách nén lật cùng những câu đó theo cả hai chiều.

Hệ quả: trên cấu hình này, việc **chọn token nào** đã hết chỗ để cải thiện. Hướng có triển vọng là cung cấp **thông tin đúng loại** cho các câu khó, gồm độ phân giải cao hơn, audio đầy đủ và cách đặt câu hỏi.

## 2. Bối cảnh và câu hỏi nghiên cứu

Mô hình omni như Qwen2.5-Omni xử lý video có tiếng dưới dạng chuỗi token video và audio xen kẽ theo cửa sổ 2 giây. Một video vài phút tạo ra hàng chục nghìn token. Nén token trước LLM giảm chi phí prefill mà không cần huấn luyện lại.

OmniZip (arXiv 2511.14582) là baseline. Phương pháp này gồm ba bước:
- giữ các token audio có điểm attention cao trong audio encoder;
- chia ngân sách video cho từng cửa sổ theo tỷ lệ audio được giữ;
- chọn token video trong cửa sổ bằng ISTM: DPC-KNN ở frame chẵn, và các patch thay đổi nhiều so với frame trước ở frame lẻ.

Bản fork của nhóm thay bước cuối bằng **AV-Align**: chấm điểm mỗi patch video theo attention với audio, dùng q/k đông cứng của một lớp LLM, rồi giữ top-k mỗi frame.

Ba câu hỏi nghiên cứu:
1. Dùng audio để quyết định giữ token video nào có giúp accuracy không?
2. Nếu không dùng audio, nên chọn token video bằng tín hiệu gì?
3. Chênh lệch nhỏ (1–3 điểm) giữa các phương pháp là nhiễu hay khác biệt thật?

## 3. Thiết lập thí nghiệm

| Thành phần | Giá trị |
|---|---|
| Mô hình | Qwen2.5-Omni-7B, bf16, FlashAttention 2, sinh tham lam, tối đa 100 token |
| Dữ liệu | WorldSense, file `worldsense_500.json`: 500 câu trắc nghiệm 4 lựa chọn |
| Video | 2 frame/giây, tối đa 300 frame, tối đa 128·28² pixel mỗi frame |
| Prompt | system prompt mặc định, rồi video và audio, rồi câu hỏi và các lựa chọn |
| Phần cứng | GPU 24 GB, mỗi method chạy trên một card |
| Config | `configs/ws_7b_temporal.json`; tổng hợp ở `notebooks/01-vmme-summary.ipynb` và `notebooks/12-flip-analysis.ipynb` |

Các method so sánh:

| Method | Cách chọn token video | Dùng audio để chọn video |
|---|---|---|
| `full` | không nén | không |
| `omnizip_istm_*` | ISTM (OmniZip gốc) | chỉ để chia ngân sách theo cửa sổ |
| `omnizip_*_0` | AV-Align, q/k của lớp 0 | có |
| `omnizip_*_0_tpc15_k10_rand` | lọc thay đổi theo thời gian, hạn ngạch theo 10 cụm, chọn ngẫu nhiên trong cụm | chỉ để chia ngân sách theo cửa sổ |

Hai mức nén:
- **36%:** `rho_audio` 0,4, `rho_video` 0,7.
- **25%:** `rho_audio` 0,6, `rho_video` 0,8, tỷ lệ bỏ mỗi cửa sổ trong [0,45; 0,85].

Số frame tối đa được hạ từ 360 xuống 300. Ở 360 frame, `full` bị hết bộ nhớ ở 127/500 câu: đều là video dài, với 30–34 nghìn token đầu vào, khi bộ nhớ chạm khoảng 22,8 GB. Các câu lỗi này làm phép so sánh chỉ còn trên video ngắn và trung bình.

Phân tích thống kê:
- **McNemar chính xác** cho từng cặp method, cùng khoảng tin cậy 95% của chênh lệch bằng bootstrap.
- **Kiểm định siêu bội** cho mức trùng lặp của các câu bị lật giữa hai mức nén.
- **Kiểm định dấu** cho số câu mất và được.

## 4. Kết quả

### 4.1. Nén còn 24% token không làm giảm accuracy

| Method | Token giữ lại | Token video giữ lại | Token vào LLM | Thời gian sinh (trung vị) | Accuracy |
|---|---|---|---|---|---|
| `full` | 100% | 100% | 17.777 | 6,78 s | 44,6 |
| ISTM 36% | 36,4% | 30,5% | 6.646 | 3,83 s | 44,8 |
| tpc 36% | 36,4% | 30,5% | 6.646 | 3,93 s | 45,0 |
| AV-Align 36% | 36,4% | 30,5% | 6.646 | 3,92 s | 42,4 |
| ISTM 25% | 24,3% | 20,0% | 4.481 | 3,40 s | 44,8 |
| tpc 25% | 24,3% | 20,0% | 4.481 | 3,55 s | 45,0 |
| AV-Align 25% | 24,3% | 20,0% | 4.481 | 3,56 s | 41,4 |

Không có lỗi nào ở cả bảy method. So cặp ở mức 36%:

| So sánh | Chênh lệch (điểm) | CI 95% | McNemar p | Tỷ lệ đáp án trùng |
|---|---|---|---|---|
| ISTM so với `full` | +0,2 | [−2,4; +3,0] | 1,00 | 90,6% |
| tpc so với `full` | +0,4 | [−2,4; +3,2] | 0,89 | 89,6% |
| AV-Align so với `full` | −2,2 | [−5,6; +0,8] | 0,20 | 87,8% |
| AV-Align so với ISTM | −2,4 | [−5,0; +0,2] | 0,10 | 90,8% |
| tpc so với AV-Align | +2,6 | [0,0; +5,2] | 0,07 | 91,0% |

Trong biên độ khoảng ±3 điểm, ISTM và tpc tương đương `full` ở cả hai mức nén. Kết quả khác với báo cáo của MACER (arXiv 2608.01665), nơi OmniZip ở mức 25% chỉ còn 38,2 so với 46,8 khi không nén. Một khác biệt quan trọng là MACER chỉ dùng 12 frame, còn cấu hình ở đây dùng tới 300 frame. Khi số frame lớn, token video trùng lặp nhiều theo thời gian, nên cắt bớt ít mất thông tin hơn.

### 4.2. Dùng audio để chọn token video gây hại

AV-Align thấp nhất ở cả hai mức nén, và khoảng cách với ISTM tăng khi nén sâu hơn: 2,4 điểm ở 36%, 3,4 điểm ở 25%. Ba quan sát củng cố kết luận này:

- **Không lợi thế ngay cả ở câu hỏi về âm thanh.** Trên 66 câu thuộc các loại Audio Source Localization, Audio Recognition, Audio Counting và Audio Change, AV-Align đạt 39,4% (36%) và 37,9% (25%), so với 40,9% của `full` và 43,9% của tpc 25%.
- **Mất nhiều hơn được một cách ổn định.** Tính trên các câu bị lật ở cả hai mức nén (mục 4.4), AV-Align mất 30 câu so với `full` và chỉ được 16 câu (kiểm định dấu p ≈ 0,054). ISTM mất 19 và được 18; tpc mất 22 và được 21 (p = 1,0 cho cả hai).
- **Lệch về một đáp án.** Ở mức 25%, AV-Align chọn đáp án D ở 30,0% số câu, so với 25,8% của `full`, trong khi đáp án đúng là D chỉ ở 22,2% số câu.

Hướng này khớp với các nghiên cứu gần đây (đều là preprint năm 2026):
- ContextGuard (arXiv 2605.11605), trên chính Qwen2.5-Omni-7B và WorldSense, báo cáo rằng giữ patch giống audio nhất cho 45,2, thấp hơn chọn ngẫu nhiên (47,4) và giữ patch ít giống audio nhất (47,7).
- OmniSIFT (arXiv 2602.04804) báo cáo rằng chọn video chỉ bằng hình ảnh tốt hơn cách dẫn hướng bằng audio kiểu OmniZip.

Các thí nghiệm sơ bộ trên 30 câu trước đó cũng cho kết quả cùng chiều. Một cổng tự động bật audio khi audio đồng bộ với hình (GCS) gần như không bao giờ mở: giá trị cổng ở phân vị 99 chỉ là 0,054.

### 4.3. Câu hỏi không "nhìn" video theo nội dung câu hỏi

Trong prompt hiện tại, video đứng trước câu hỏi. Với attention nhân quả, token video không bao giờ thấy câu hỏi; chỉ token câu hỏi và đáp án đọc lại video. Phần này đo attention của token câu hỏi tới từng cửa sổ video 2 giây, trên 100 câu, ở các lớp 10–18. Mỗi cửa sổ được nén đều 20% để không có cửa sổ nào bị bỏ trống. Config là `ws_7b_attn_probe.json` và `ws_7b_attn_probe_v2.json`; notebook là `11-attention-probe.ipynb`.

| Lớp | Phần attention vào video | Entropy chuẩn hoá theo cửa sổ (1 = đều) | Cửa sổ mạnh nhất so với chia đều |
|---|---|---|---|
| 10 | 3,0% | 0,941 | 4,8 lần |
| 12 | 5,4% | 0,947 | 4,1 lần |
| 14 | 8,3% | 0,944 | 3,9 lần |
| 16 | 8,1% | 0,965 | 3,0 lần |
| 18 | 3,7% | 0,972 | 2,9 lần |

Ba phát hiện:
- **Attention dồn về đầu video.** So với mức chia đều, 10% đầu video nhận 2,97 lần (lớp 10), 2,17 lần (lớp 14) và 1,66 lần (lớp 18). Mức này giảm dần về 0,52–0,90 ở cuối video.
- **Attention chủ yếu phản ánh video, không phản ánh câu hỏi.** Hệ số Spearman giữa bản đồ attention của các câu hỏi khác nhau trên cùng một video vẫn cao sau khi khử thiên lệch vị trí:

  | Lớp | 10 | 12 | 14 | 16 | 18 |
  |---|---|---|---|---|---|
  | Trước khi khử | 0,972 | 0,898 | 0,748 | 0,668 | 0,746 |
  | Sau khi khử | 0,936 | 0,847 | 0,655 | 0,612 | 0,768 |

- **Token cuối prompt và từng head cũng không có tín hiệu.** Token ngay trước khi sinh đáp án chỉ dành khoảng 1% attention cho video, và Spearman cùng video của nó là 0,88–0,97. Trong khoảng 140 head được xét, chỉ một head (lớp 10, head 1) có Spearman thấp (0,09). Head này chỉ dành 1,2% attention cho video và vẫn dồn mạnh về đầu video, nên nhiều khả năng là ngẫu nhiên.

Vì vậy, ý tưởng nén hai lượt (nén thô, đọc attention từ câu hỏi, rồi chọn lại token) được dừng: attention ở các lớp giữa không chứa đủ thông tin riêng của câu hỏi để chọn token tốt hơn ISTM.

### 4.4. Chênh lệch nhỏ là có hệ thống nhưng cân bằng hai chiều

Nếu chênh lệch giữa các method là nhiễu ngẫu nhiên, tập câu bị lật ở mức 36% và ở mức 25% chỉ trùng nhau ở mức ngẫu nhiên. Kết quả cho thấy chúng trùng nhiều hơn hẳn:

| Họ method | Chiều lật | Số câu ở 36% | Số câu ở 25% | Trùng | Kỳ vọng nếu ngẫu nhiên | p |
|---|---|---|---|---|---|---|
| ISTM | mất | 23 | 32 | 19 | 3,3 | 1,5·10⁻¹⁵ |
| ISTM | được | 24 | 33 | 18 | 2,9 | 1,2·10⁻¹⁴ |
| AV-Align | mất | 36 | 45 | 30 | 7,3 | 3,0·10⁻²⁰ |
| AV-Align | được | 25 | 29 | 16 | 2,6 | 2,4·10⁻¹² |
| tpc | mất | 25 | 34 | 22 | 3,8 | 7,5·10⁻¹⁹ |
| tpc | được | 27 | 36 | 21 | 3,5 | 6,6·10⁻¹⁷ |

Các họ method khác nhau cũng lật cùng những câu. ISTM và tpc có 28 câu dễ lật trùng nhau, so với kỳ vọng 3,2 (p ≈ 2,5·10⁻²⁷). AV-Align trùng 19 câu với ISTM và 25 câu với tpc. Tổng cộng có 72 câu (14%) dễ lật ở ít nhất một họ method, và trên nhóm này `full` chỉ đúng 52,8%.

Kết hợp với số câu mất và được ở mục 4.2: với ISTM và tpc, các câu bị lật là ổn định nhưng mất và được cân bằng, nên accuracy tổng không đổi. "Dễ lật" là tính chất của câu hỏi, vì mô hình ở sát ranh giới giữa hai đáp án, không phải tính chất của cách nén.

Hai quan sát bổ sung:
- **Tỷ lệ câu lật tăng theo độ dài video.** Với ISTM 36%, tỷ lệ này là 6,4% ở nhóm ngắn nhất (trung bình 90 frame) và 12,8% ở nhóm 300 frame. Chênh lệch ròng so với `full` thì không theo xu hướng nào.
- **Bỏ phiếu đa số giữa các cách nén không giúp:**

  | Tổ hợp | Chi phí LLM so với `full` | Accuracy | McNemar p so với `full` |
  |---|---|---|---|
  | `full` | 1,00 | 44,6 | — |
  | ISTM 25% + tpc 25% + tpc 36% | 0,85 | 45,4 | 0,70 |
  | ISTM 25% + tpc 25% + ISTM 36% | 0,85 | 45,2 | 0,80 |
  | 4 method ISTM/tpc | 1,21 | 44,8 | 1,00 |
  | `full` + ISTM 25% + tpc 25% | 1,49 | 44,2 | 0,89 |

  Các cách nén sai cùng chiều trên cùng những câu, nên gộp lại không làm sai số triệt tiêu nhau.

### 4.5. Bản chất của các câu dễ lật

Đọc nội dung 70 câu bị lật ổn định (mục 4 của notebook 12), có thể chia thành năm nhóm theo nguồn thông tin cần để trả lời đúng. Cách chia là phân loại thủ công, nên số câu mỗi nhóm có sai số khoảng ±2–3.

| Nhóm | Số câu (ước lượng) | Ví dụ | Thông tin cần |
|---|---|---|---|
| Chi tiết nhỏ, chữ trên màn hình | ~13 | "What is the value of the ultra-rare card revealed at the end of the video?"; "What are the last three letters in the final row of the competition location information bar…?" | Độ phân giải cao ở đúng frame chứa chi tiết |
| Đếm qua cả video | ~12 | "How many bottles of glue appear in the video?"; "How many times does the woman eat cookies in the video?" | Phủ đủ theo thời gian và lập luận đếm |
| Định vị thời điểm, thứ tự | ~8 | "At what point in the video does a reddish-brown liquid appear in the bottle?" | Thông tin thời gian rõ ràng |
| Âm thanh và lời nói | ~13 | "Where is the clearly audible laughter in the video coming from?"; "According to the video, what activities does the man mention using a tablet for?" | Audio đầy đủ, nhất là nội dung lời nói |
| Quan hệ không gian, chi tiết theo vùng | ~10 | "What is the position of the whiskey glass relative to the wine glass in the video?" | Độ phân giải không gian và đủ token trong một frame |

Không có tín hiệu chọn token nào phục vụ cùng lúc cả năm nhóm. Đây là lý do các cách chọn khác nhau chỉ lật qua lật lại trên nhóm câu này.

## 5. Thảo luận

**Vì sao chọn token đã chạm trần.** Ở mức giữ 24–36%, mô hình không thiếu token theo nghĩa số lượng. Các câu trả lời sai còn lại rơi vào hai loại:
- thiếu **thông tin đúng loại**: chữ nhỏ cần độ phân giải cao hơn 128·28² pixel mỗi frame, hoặc lời nói bị cắt khi bỏ 35% token audio;
- thiếu **khả năng lập luận**: đếm và định vị thời gian.

Chọn lại token trong cùng một nguồn đầu vào không giải quyết được cả hai.

**Liên hệ với các phương pháp dùng câu hỏi.** SEATS (arXiv 2605.20035) và MACER (arXiv 2608.01665) chọn token theo attention từ câu hỏi bên trong LLM và báo cáo vượt OmniZip. Kết quả probe ở mục 4.3 cho thấy, trên mô hình và dữ liệu này, attention đó chủ yếu phản ánh nội dung video. Vì vậy, nếu có lợi ích, nó có thể đến từ việc cắt dần qua nhiều lớp nhiều hơn là từ việc hiểu câu hỏi. Điều này cần kiểm chứng bằng code chính thức của các phương pháp đó trên cùng cấu hình.

**Về cách đọc chênh lệch nhỏ.** McNemar cho biết chênh lệch tổng chưa đủ lớn, nhưng không phân biệt được nhiễu ngẫu nhiên với độ nhạy có hệ thống của từng câu. Phân tích theo từng câu ở mục 4.4 tách được hai trường hợp:
- chênh lệch cân bằng hai chiều (ISTM, tpc): các phương pháp tương đương nhau;
- chênh lệch lệch một chiều (AV-Align): có tác động thật.

Với benchmark có nhiều câu mô hình không chắc chắn, nên báo cáo cả hai loại phân tích này.

## 6. Hạn chế

- Kết quả chỉ trên một mô hình (Qwen2.5-Omni-7B), một benchmark (WorldSense, 500 câu) và một cấu hình video (300 frame, 128·28² pixel). Kết luận "nén không mất accuracy" có thể không đúng với ít frame hơn hoặc mức nén sâu hơn 24%.
- Probe attention chỉ chạy trên 100 câu; mỗi lớp chỉ có 16 cặp câu hỏi cùng video, nên các hệ số Spearman còn dao động.
- Kiểm định siêu bội giả định hai mức nén độc lập, trong khi mask của cùng một method ở hai mức rất giống nhau. Vì vậy p rất nhỏ chứng tỏ các câu lật ổn định theo cách nén, chứ chưa chứng tỏ accuracy thay đổi. Thước đo tác động lên accuracy là số câu mất và được.
- Nhận định "câu dễ lật là câu mô hình không chắc" mới suy ra từ accuracy 52,8% của `full` trên nhóm này. Runner chưa ghi xác suất của từng đáp án để xác nhận trực tiếp.
- Năm nhóm ở mục 4.5 là phân loại thủ công.
- Phần lớn tài liệu so sánh là preprint năm 2026 chưa qua bình duyệt.

## 7. Hướng tiếp theo

Mỗi hướng nhắm vào một nhóm câu dễ lật ở mục 4.5:

| Hướng | Nhóm câu nhắm tới | Thay đổi | Trạng thái |
|---|---|---|---|
| Tăng độ phân giải rồi nén | Chi tiết nhỏ, không gian | Độ phân giải mỗi frame gấp 2 hoặc 4, nén ISTM/tpc về khoảng 17,8 nghìn token như `full` | Đã có config (`omnizip_istm_px2`, `omnizip_istm_px4` và hai bản tpc), chưa chạy |
| Giữ 100% audio | Âm thanh, lời nói | `rho_audio` = 0, nén video sâu hơn để giữ tổng ngân sách | Đề xuất |
| Đặt câu hỏi trước video | Định vị thời gian, đếm | Câu hỏi xuất hiện trước và sau video để token video "biết" câu hỏi | Đề xuất, cần sửa nhỏ ở runner |
| Ngân sách rất sâu (5–10%) | Kiểm tra điều kiện cho bộ nén học được | ISTM ở 10% và 5% | Đề xuất; chỉ khi accuracy tụt rõ mới đáng huấn luyện bộ nén |
| Ghi xác suất đáp án | Xác nhận bản chất câu dễ lật | Lưu xác suất A–D ở token đầu tiên | Đề xuất |

## Phụ lục: nguồn số liệu

| Mục | Config | Notebook |
|---|---|---|
| 4.1, 4.2 | `configs/ws_7b_temporal.json` (300 frame) | `notebooks/01-vmme-summary.ipynb` |
| 4.2 (lật, đáp án), 4.4, 4.5 | `configs/ws_7b_temporal.json` | `notebooks/12-flip-analysis.ipynb` |
| 4.3 | `configs/ws_7b_attn_probe.json`, `configs/ws_7b_attn_probe_v2.json` | `notebooks/11-attention-probe.ipynb` |
| Thí nghiệm 30 câu (GCS) | `configs/ws_7b_gcs.json` | `notebooks/10-gcs-summary.ipynb` |

Danh sách đầy đủ các thí nghiệm nằm trong `reports/experiments.md`.
