# omni_tokenize

Nén token không cần huấn luyện cho các LLM đa phương thức (Qwen2.5-Omni, Qwen3-Omni). Repo bắt nguồn từ bản fork của [OmniZip](https://arxiv.org/abs/2511.14582) (CVPR 2026). Từ đó, các phương pháp nén được tách khỏi mô hình qua một interface chung, để thêm mô hình hay phương pháp mới mà không phải sửa code của nhau.

![OmniZip](docs/figures/method.png)

## Cấu trúc

```
src/omni_tokenize/
  models/        file modeling của Qwen2.5-Omni, Qwen3-Omni (bản transformers 4.52.3, đã nối compressor)
  compression/   interface TokenBatch, registry build_compressor, OmniZip và các bộ chọn video
  eval/          runner đánh giá (results.py không cần torch), wrapper lmms-eval
configs/         mỗi file một thí nghiệm, liệt kê trong reports/experiments.md
scripts/         run_eval.py, run_methods.sh, lmms_eval.sh, demo, script eval gốc của OmniZip
notebooks/       notebook tổng hợp kết quả
experiments/omnivinci/   OmniZip trên OmniVinci-9B (env riêng)
docs/design/     tài liệu thiết kế
```

Thiết kế interface: [docs/design/token-compression.md](docs/design/token-compression.md).

## Cài đặt

```bash
conda create -n omni_tokenize python=3.10 -y && conda activate omni_tokenize
pip install torch torchvision          # bản khớp với CUDA của máy
pip install -e ".[notebooks,dev]"      # thêm ",lmms" nếu chạy lmms-eval
bash scripts/build_fa2.sh              # FlashAttention 2, khi wheel có sẵn không hợp GLIBC của máy
```

## Chạy

Đánh giá các method của một config, mỗi method một GPU:

```bash
CFG=configs/ws_7b_gcs.json bash scripts/run_methods.sh 0 1 2      # METHODS="a b" để chọn method
python scripts/run_eval.py --config configs/ws_7b_gcs.json --methods gcs_auto   # một method, GPU hiện tại
```

Kết quả được ghi thêm vào `<results_dir>/<run_tag>__<method>__shard<k>.jsonl`. Khi chạy lại, các câu đã xong được bỏ qua. Tổng hợp bằng notebook tương ứng trong `notebooks/`, ví dụ:

```bash
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 10-gcs-summary.ipynb   # kết quả lưu ngay trong notebook
```

Benchmark của lmms-eval (ví dụ Video-MME), demo và script eval gốc:

```bash
TASKS=videomme bash scripts/lmms_eval.sh
python scripts/demo_qwen2_5_omni.py --video <file.mp4> --omnizip --rho_audio 0.4 --rho_video 0.7
python scripts/upstream_eval/eval_worldsense.py --WAPPER-METHOD omnizip
```

## Thêm một phương pháp

Một compressor nhận `TokenBatch` và trả `(embeds, keep_mask)`. Để thêm phương pháp mới:
1. viết class trong `src/omni_tokenize/compression/`;
2. thêm một dòng vào `COMPRESSORS`;
3. đặt `"wrapper": "<tên>"` trong config.

Với OmniZip, một bộ chọn video mới chỉ cần thêm hàm vào `SELECTORS` trong `compression/video_selectors.py` và đặt `"video_compressor": "<tên>"`.

## Kiểm tra

```bash
python -m pytest -q     # CPU, vài giây, không cần model
```

## Trích dẫn

```bibtex
@article{omnizip,
  title={OmniZip: Audio-Guided Dynamic Token Compression for Fast Omnimodal Large Language Models},
  author={Keda Tao and Kele Shao and Bohan Yu and Weiqiang Wang and Jian liu and Huan Wang},
  journal={arXiv preprint arXiv:2511.14582},
  year={2025}
}
```
