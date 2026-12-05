# Interface nén token giữa mô hình và phương pháp

## Bài toán

Repo cần so sánh nhiều phương pháp nén token audio và video trên nhiều LLM đa phương thức, ở cùng ngân sách token. Trước khi tái cấu trúc, OmniZip gắn chặt vào mô hình theo hai cách:
- file modeling gọi trực tiếp hàm `omnizip()` với các tỷ lệ mặc định ngầm;
- runner đánh giá thay hàm chọn video trong module `omnizip_core` bằng monkeypatch để thử từng biến thể.

Hệ quả là mỗi phương pháp mới phải sửa cả file modeling lẫn runner. Kết quả còn phụ thuộc vào thứ tự patch.

Các ràng buộc:
- Kết quả đã chạy phải tái lập được: với cùng đầu vào và seed, mask sau tái cấu trúc phải giống từng bit với mask trước đó.
- Không đụng vào phần tính toán của encoder và LLM; hai file modeling (khoảng 4.000 dòng mỗi file) chỉ được sửa ở điểm nối.
- Chạy được với FlashAttention 2 và KV cache, batch size 1 như các lệnh `generate` hiện có.
- Notebook tổng hợp đọc kết quả trên CPU, không cần torch.

## Thiết kế

```mermaid
flowchart LR
    CFG["method config<br/>(configs/*.json)"] --> BC["build_compressor"]
    BC --> C["compressor<br/>(OmniZip, ...)"]
    M["modeling<br/>(Qwen2.5-Omni / Qwen3-Omni)"] -- "TokenBatch.from_qwen_omni" --> C
    C -- "(embeds, keep_mask)" --> M
    C --> S["video selector<br/>(SELECTORS)"]
    M --> LLM["decoder LLM<br/>(chuỗi đã cắt)"]
    R["eval/runner"] -. "bọc compressor:<br/>ghi số token giữ, stats, dump" .-> C
```

Thiết kế gồm bốn thành phần, mỗi thành phần một trách nhiệm:

- **`TokenBatch`** (`compression/base.py`) là dữ liệu mà mô hình giao cho phương pháp. Nó gồm:
  - embedding và `input_ids` của cả chuỗi;
  - id token audio và video;
  - số token mỗi frame;
  - điểm saliency audio từ encoder;
  - danh sách lớp decoder.

  Phương pháp chỉ đọc `TokenBatch`, không biết mô hình nào đang chạy. Hàm `from_qwen_omni` chứa phần riêng của họ Qwen-Omni, ví dụ vision merger gộp 2×2 patch nên mỗi frame có (h/2)·(w/2) token.
- **Compressor** là callable `TokenBatch -> (embeds, keep_mask)`, kèm thuộc tính `stats` của lần gọi gần nhất. `build_compressor` chọn compressor theo khoá `wrapper` trong config qua bảng `COMPRESSORS`; `"none"` cho ra `None`, tức chạy mô hình đầy đủ.
- **OmniZip** (`compression/omnizip.py`) giữ nguyên ba bước của bài báo: chọn token audio, chia ngân sách video theo cửa sổ 2 giây, rồi chọn token video trong từng cửa sổ. Bước cuối gọi một bộ chọn trong `SELECTORS` (`compression/video_selectors.py`), chọn theo khoá `video_compressor`. Mọi bộ chọn có cùng chữ ký. Tham số riêng của bộ chọn lấy thẳng từ các khoá còn lại của config và được kiểm tra ngay khi tạo compressor.
- **Điểm nối trong modeling.** Thuộc tính `thinker.token_compressor` của mô hình, mặc định `None`. Khi khác `None`, modeling dựng `TokenBatch`, gọi compressor, rồi lọc embedding, attention mask và `position_ids` theo mask. Với Qwen3-Omni, modeling lọc thêm `visual_pos_masks` và đặc trưng deepstack. Token giữ lại vẫn mang tọa độ M-RoPE gốc.

Runner đánh giá bọc compressor trước khi gán vào mô hình. Lớp bọc ghi số token audio và video được giữ, `stats` của phương pháp (ví dụ gate `gcs_g` của GCS), mask cho phần hiển thị, và dump phục vụ phân tích độ trùng token.

## Quyết định và phương án đã loại

| Quyết định | Phương án đã loại | Lý do |
|---|---|---|
| Phương pháp nhận một `TokenBatch` độc lập với mô hình | Mỗi phương pháp tự đọc tensor của mô hình | Cùng một phương pháp phải chạy trên Qwen2.5-Omni và Qwen3-Omni mà không sửa code |
| Phần riêng của mô hình nằm trong một hàm dựng `TokenBatch` (`from_qwen_omni`) | Một lớp adapter cho mỗi mô hình | Hai mô hình hiện có cùng cách đánh số token; lớp adapter chỉ cần khi có mô hình khác họ |
| Compressor được gán vào mô hình (`token_compressor`) và chọn qua registry | Monkeypatch hàm trong module (`omnizip_av_align`, `omnizip`) như runner cũ | Patch là trạng thái toàn cục: hai method trong một tiến trình dễ dẫm lên nhau, và tên lạ bị âm thầm thay bằng bộ chọn mặc định |
| Giữ nguyên tên khoá trong config (`wrapper`, `video_compressor`, `pool_factor`, `scores`, `quota_clusters`...) | Đổi sang lược đồ config mới | Các config đã chạy dùng được nguyên văn; kết quả cũ vẫn khớp tên method |
| Dump mask và đặc trưng nằm trong runner | Biến toàn cục `DUMP` trong module OmniZip | Phân tích là việc của khâu đánh giá; compressor không cần biết đường dẫn hay câu hỏi |
| Chỉ cắt token trước LLM | Thêm luôn điểm cắt giữa các lớp decoder (kiểu SEATS, MACER, FastV) | Cắt giữa LLM phải sửa vòng lặp decoder, RoPE và KV cache; việc này để lại thành bước riêng |

Tên stage thời gian `omnizip` trong record vẫn giữ (`t_omnizip`, `peak_omnizip_gb`) cho mọi compressor, vì notebook hiện có đọc các trường này.

## Đánh đổi và giới hạn

- **Chỉ hỗ trợ cắt trước LLM.** Các phương pháp cần hidden state hoặc attention của câu hỏi ở lớp giữa chưa cắm được. Theo SEATS, nhóm phương pháp này có trần accuracy cao hơn khoảng 1 điểm ở mức giữ 25–35%. Điểm nối dự kiến cho chúng là một hàm thứ hai của compressor, được gọi trong vòng lặp decoder ở các lớp đã đăng ký. Compressor hiện có sẽ không phải thay đổi.
- **Batch size 1.** `TokenBatch` làm phẳng chuỗi và từ chối batch lớn hơn 1, giống cách các lệnh `generate` hiện dùng.
- **Lỗi đã biết của OmniZip được giữ nguyên để tái lập kết quả cũ.** Gồm hai lỗi:
  - điểm audio tính softmax trên toàn chuỗi, bỏ qua `cu_seqlens`;
  - cửa sổ video không có audio đi kèm được chấm điểm bằng audio của cả video.

  Sửa các lỗi này sẽ làm đổi baseline, nên cần config và lần chạy riêng.
- **Kiểm chứng tương đương mới chạy trên dữ liệu giả.** Phép đối chiếu một lần trên CPU so mask và embedding của code mới với code cũ: 110 trường hợp giống hệt, gồm 11 cấu hình bộ chọn, 5 kiểu chuỗi và 2 cặp tỷ lệ nén. Phần nối trong hai file modeling chưa chạy với model thật, vì máy kiểm tra không có transformers 4.52.3 và GPU.
- **OmniVinci nằm ngoài interface.** `experiments/omnivinci/` dùng env và bản ISTM riêng. Đưa nó vào cần một hàm dựng `TokenBatch` cho OmniVinci và một điểm nối trong code mô hình đó.
