# ViLNM trên VN3K

Tìm ảnh người từ mô tả tiếng Việt. Dự án tái hiện [ViLNM](https://doi.org/10.1109/LSP.2025.3553424) bằng PyTorch với CLIP ViT-B/16.

## 1. Cài thư viện

Dùng Python 3.10 trở lên. Mở terminal trong thư mục chứa `train.py` và chạy các lệnh sau. Nếu máy đã có PyTorch và torchvision, bỏ qua lệnh đầu.

```bash
python -m pip install torch torchvision
python -m pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu

Đặt thư mục `data/` cạnh `train.py`. Mỗi ảnh nằm ở `data/images/<file_path>`, với `file_path` lấy từ tệp JSON.

```text
data/
├── images/
└── description-level/
    └── vn3k_traocau_00.json
```

## 3. Train

```bash
python train.py
```

Mặc định mô hình học 60 epoch với batch size 64 và seed 1. Các tham số nằm trong [utils/options.py](utils/options.py), không cần tạo file config.

Lần đầu chạy cần Internet để tải CLIP. Nếu đã có trọng số, thêm `--set runtime.weights_path=weights/ViT-B-16.pt` vào lệnh train.

Để chạy thử 2 epoch với batch nhỏ hơn, dùng lệnh sau.

```bash
python train.py --run-dir runs/thu --set solver.num_epoch=2 data.batch_size=16
```

Mô hình chỉ lưu trọng số ở epoch cuối. Nếu dừng giữa chừng, lần sau sẽ train lại từ đầu.

## 4. Đánh giá

Sau khi train xong, chạy một lần trên tập test sạch.

```bash
python evaluate.py --run-dir runs/vilnm_clean
```

Nếu chạy thử 2 epoch, đổi `runs/vilnm_clean` thành `runs/thu`. Kết quả Rank-1, Rank-5, Rank-10, mAP và mINP nằm trong `results.json` cùng thư mục với `final_model.pth` và `config.json`.

<details>
<summary>Đổi sang mSigLIP hoặc SigLIP 2</summary>

```bash
# mSigLIP
python train.py --set name=msiglip_clean model.backbone=siglip model.pretrain=google/siglip-base-patch16-256-multilingual model.freeze_token_embedding=true data.text_length=64

# SigLIP 2
python train.py --set name=siglip2_clean model.backbone=siglip model.pretrain=google/siglip2-base-patch16-256 model.freeze_token_embedding=true data.text_length=64
```

Khi đánh giá, dùng `--run-dir runs/msiglip_clean` hoặc `--run-dir runs/siglip2_clean` tương ứng.

</details>

[Giải thích kiến trúc](docs/ViLNM_giai_thich_kien_truc.md) · [Nguồn mã CLIP](model/clip/PROVENANCE.md)
