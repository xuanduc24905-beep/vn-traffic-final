# Phát hiện phương tiện giao thông Việt Nam: YOLOv8s và Faster R-CNN

So sánh bộ phát hiện **một giai đoạn** (YOLOv8s) và **hai giai đoạn** (Faster R-CNN ResNet50-FPN) trên dữ liệu giao thông
Việt Nam được chia theo **khung cảnh camera**, kèm hai cách chống quên kiến thức COCO và ứng dụng đếm xe.

Bốn lớp: `motorcycle` (hộp bao cả người lái), `car`, `bus`, `truck` (gồm container).

![Dự đoán trên ảnh kiểm thử: nhãn thật, YOLOv8s, Faster R-CNN](outputs/notebook_ssrc/figs/10_du_doan.png)

## Mục lục

- [Tóm tắt kết quả](#tóm-tắt-kết-quả)
- [Quy trình tổng](#quy-trình-tổng)
- [Dữ liệu](#dữ-liệu)
- [Mô hình và huấn luyện](#mô-hình-và-huấn-luyện)
- [Cài đặt](#cài-đặt)
- [Cách dùng](#cách-dùng)
- [Kết quả chi tiết](#kết-quả-chi-tiết)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Hạn chế](#hạn-chế)
- [Giấy phép và nguồn](#giấy-phép-và-nguồn)

## Tóm tắt kết quả

Chấm bằng pycocotools trên tập test 2.196 ảnh (3 khung cảnh chưa thấy khi train, cả ngày và đêm).

| Mô hình | Test mAP50 | Test mAP50-95 | VN Aerial mAP50 |
|---|---|---|---|
| **YOLOv8s + WiSE-FT α=0,7** (được chọn theo val) | **0,7721** | **0,4226** | 0,4355 |
| YOLOv8s cơ sở | 0,7114 | 0,3859 | 0,4422 |
| YOLOv8s-CW (trọng số lớp) | 0,7431 | 0,4117 | 0,4134 |
| Cơ sở + 2.000 ảnh COCO | 0,7611 | 0,4174 | **0,5530** |
| Faster R-CNN ResNet50-FPN | 0,7426 | 0,4024 | 0,4312 |

- Mô hình được chọn hơn Faster R-CNN **2,95 điểm** mAP50 (KTC 95% bootstrap [+2,10; +3,91]), nhanh hơn khoảng **6,4 lần**.
- WiSE-FT tăng **6,07 điểm** trong miền mà không train lại; trộn ảnh COCO tăng **11,08 điểm** ngoài miền (VN Aerial).
- Trọng số lớp tăng **0,89 điểm** qua 3 hạt giống: nhỏ nhưng nhất quán.

> **Đọc kết quả cho đúng:** phần lớn cấu hình chỉ train một lần, trong khi các lượt chỉ khác hạt giống chênh nhau tới
> 3,84 điểm. Mức hơn Faster R-CNN là bằng chứng sơ bộ, chưa phải thứ hạng đã được khẳng định. Dự án áp dụng các phương
> pháp đã công bố, không đề xuất kiến trúc hay hàm mất mát mới.

![So sánh năm mô hình chính](outputs/notebook_ssrc/figs/07_so_sanh_chinh.png)

## Quy trình tổng

![Sơ đồ pipeline](outputs/notebook_ssrc/figs/00_pipeline.png)

## Dữ liệu

### Nguồn

| Nguồn | Mô tả | Số ảnh dùng |
|---|---|---|
| SOICT 2024 | Camera ban ngày, TP.HCM | 3.379 |
| SOICT Night | Camera ban đêm, TP.HCM | 1.385 |
| Vietnam Vehicles v10 | Ảnh chụp nhanh nhiều điểm | 4.404 |

Tổng **9.168 ảnh, 81.969 hộp**. Hai nguồn Vehicle Vietnam-CanTho và Vietnamese Vehicle v3 bị **loại** vì tỷ lệ xe thiếu
nhãn ước tính 18,5% và 36,5%, vượt ngưỡng 15% đặt trước.

### Chia theo khung cảnh camera

Khung hình cùng camera gần như giống hệt nhau, và video đêm có thể quay cùng cảnh với video ngày. Vì vậy mỗi khung cảnh
nằm trọn trong **đúng một tập**.

| Tập | Camera | Khung cảnh | Ảnh | Tỷ lệ |
|---|---|---|---|---|
| Train | cam_01, 02, 06, cam_03 (đêm), toàn bộ v10 | S01, S06 | 5.672 | 61,9% |
| Validation | cam_07, cam_08 (đêm) | S07 | 1.300 | 14,2% |
| Test | cam_04, cam_05 (đêm), cam_09, cam_10 | S04, S09, S10 | 2.196 | 24,0% |

Kiểm tra dHash 256 bit: không có cặp ảnh nào giữa các tập có khoảng cách Hamming ≤ 20 (nhỏ nhất 59 giữa val và train,
43 giữa test và train).

Ngoài miền: **VN Aerial** (635 ảnh góc nhìn trên cao), chỉ dùng để đánh giá.

![Phân bố dữ liệu](outputs/notebook_ssrc/figs/01_du_lieu.png)

### Định dạng nhãn

Mỗi ảnh có một tệp `.txt` cùng tên, mỗi dòng một xe, chuẩn hóa về [0, 1]:

```
class_id  x_center  y_center  width  height
```

`0` motorcycle, `1` car, `2` bus, `3` truck.

## Mô hình và huấn luyện

### Cấu hình

| Cấu hình | Khởi tạo | Epoch (tốt nhất) | Ảnh | Batch | lr0 |
|---|---|---|---|---|---|
| Cơ sở | COCO | 40 (32) | 960 | 6 | 0,005 |
| Cơ sở + 2.000 COCO | COCO | 40 (30) | 960 | 6 | 0,005 |
| YOLOv8s-CW (`cls_pw=0,5`) | Cơ sở | 15 (3) | 960 | 16 | 0,001 |
| Đối chứng `cls_pw` (6 lượt) | Cơ sở | 10 | 960 | 16 | 0,001 |
| p4_scale | Cơ sở | 16 (1) | 960 | 6 | 0,0005 |
| p4_imgsz1280 | Cơ sở | 20 (5) | 1.280 | 6 | 0,0005 |
| r_p2 (thêm tầng P2) | COCO (phần tương thích) | 25 (23) | 960 | 16 | 0,005 |
| r_progressive | COCO | 20 + 10 | 960 → 1.280 | 16 / 8 | 0,005 / 0,002 |
| Faster R-CNN | COCO | 30 (5) | 800 / 1.333 | 4 (×2) | 0,005 |

Siêu tham số đầy đủ của từng lượt YOLO nằm trong [`configs/train_args/`](configs/train_args).

### Chống quên kiến thức COCO

1. **Trộn lại ảnh COCO:** thêm 2.000 ảnh COCO train2017 vào tập train. Hộp xe máy được gộp với người lái; xe tải COCO bị
   tô xám vì gồm cả xe bán tải.
2. **WiSE-FT:** nội suy trọng số backbone (lớp 0–9) `w = α·w_tinh_chỉnh + (1 − α)·w_COCO`, rồi tính lại BatchNorm trên 256
   ảnh train. Không cần train lại.

### Quy tắc chọn mô hình

Đặt trước khi xem kết quả: chọn cấu hình có **mAP50-95 trên validation** cao nhất. Tập test chỉ dùng để báo cáo.

## Cài đặt

Yêu cầu: Python 3.10, khoảng 8 GB ổ trống. Train cần GPU NVIDIA (đã dùng RTX 3500 Ada 12 GB, CUDA 11.8).

```bash
git clone https://github.com/xuanduc24905-beep/vn-traffic-final.git
```

```bash
cd vn-traffic-final
```

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```bash
pip install -r requirements.txt
```

### Tải dữ liệu và trọng số

**Cách 1** (cần [GitHub CLI](https://cli.github.com/), đã `gh auth login`):

```bash
python scripts/setup_data.py
```

**Cách 2** (tải tay): tải các tệp `.tar` ở
[Release v1.0](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/tag/v1.0) vào thư mục `downloads/`, rồi:

```bash
python scripts/setup_data.py --no-download
```

| Gói | Nội dung | Dung lượng |
|---|---|---|
| `data_v5_scene.tar` | Ảnh và nhãn train / val / test | ~730 MB |
| `data_coco2k.tar` | 2.000 ảnh COCO đã đổi nhãn | ~280 MB |
| `weights_yolo.tar` | YOLOv8s các lượt, WiSE-FT, `yolov8s.pt` | ~750 MB |
| `weights_frcnn.tar` | Faster R-CNN | ~470 MB |
| `eval_predictions.tar` | Dự đoán đã lưu để tính lại chỉ số | ~220 MB |

Sau khi chạy, tập train / val / test phải có 5.672 / 1.300 / 2.196 ảnh. Script cũng tạo `data/*.yaml` theo đường dẫn
trên máy bạn.

### Chỉ cần trọng số (không tải dữ liệu)

Muốn chạy ứng dụng đếm xe hoặc suy luận mà không tải cả bộ dữ liệu, tải riêng từng tệp `.pt` bên dưới rồi đặt đúng
đường dẫn ở cột cuối. `ui/streamlit_app.py` tự nhận các tệp ở những đường dẫn này. `yolov8s.pt` (COCO gốc) được
Ultralytics tự tải khi cần.

| Tệp | Mô hình | Dung lượng | Đặt tại |
|---|---|---|---|
| [`v5sc_baseline_a0.7.pt`](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/v5sc_baseline_a0.7.pt) | **YOLOv8s + WiSE-FT α=0,7 (mô hình được chọn)** | 22 MB | `weights/wise_v5sc/v5sc_baseline_a0.7.pt` |
| [`v5sc_baseline_best.pt`](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/v5sc_baseline_best.pt) | YOLOv8s cơ sở | 22 MB | `runs/detect/v5sc_baseline/weights/best.pt` |
| [`v5sc_baseline_coco2k_best.pt`](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/v5sc_baseline_coco2k_best.pt) | Cơ sở + 2.000 ảnh COCO | 22 MB | `runs/detect/v5sc_baseline_coco2k/weights/best.pt` |
| [`v5sc_cw_best.pt`](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/v5sc_cw_best.pt) | YOLOv8s-CW | 22 MB | `runs/detect/v5sc_cw/weights/best.pt` |
| [`frcnn_v5_scene_best.pt`](https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/frcnn_v5_scene_best.pt) | Faster R-CNN ResNet50-FPN | 159 MB | `weights/trained/frcnn_v5_scene/best.pt` |

Ví dụ tải mô hình được chọn:

```bash
mkdir -p weights/wise_v5sc && curl -L -o weights/wise_v5sc/v5sc_baseline_a0.7.pt https://github.com/xuanduc24905-beep/vn-traffic-final/releases/download/v1.0/v5sc_baseline_a0.7.pt
```

Trọng số của các lượt còn lại (đối chứng, p4, r_p2, r_progressive, `last.pt`) chỉ có trong `weights_yolo.tar`.

<details>
<summary>SHA-256 để kiểm tra tệp tải về</summary>

```
e8981dda9fde03371df87111029b77dd6e5a5611d61cc38fcadbaf6757fe86a3  v5sc_baseline_a0.7.pt
e8f67b350ec8d8be863c93027d6cc96aed3dd08f8542d855f4f49d6f1c1e0a3a  v5sc_baseline_best.pt
3bbedd9d2dffe5d2dbc56826d9054b90f965dbefc0c4e5f7ea430d96aa9fb8f4  v5sc_baseline_coco2k_best.pt
e51690b97dbbe0d788c1c1ead20ec34cb5daee01c178591b884f44a44085039d  v5sc_cw_best.pt
a0cb76e8e3e739fc65188af79b21db3ddeb8e883df75968a833efcbcdd5bcc71  frcnn_v5_scene_best.pt
```

</details>

## Cách dùng

### Xem toàn bộ kết quả, không cần train

[`notebooks/ssrc_end_to_end.ipynb`](notebooks/ssrc_end_to_end.ipynb) đã lưu sẵn kết quả chạy, mở trên GitHub là xem được.
Để tự chạy lại, đăng ký kernel rồi mở notebook:

```bash
python -m ipykernel install --user --name vehicle_env
```

Notebook gồm: dữ liệu, kiểm tra rò rỉ, tăng cường dữ liệu, đường cong huấn luyện, nạp mô hình, chọn mô hình, đánh giá,
bootstrap, phân tích lỗi, chạy thử và bảng đối chiếu số liệu. Công tắc ở ô đầu:

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `TRAIN` | Train các lượt chưa có `best.pt` | `False` |
| `RUN_INFERENCE` | Chạy lại model trên toàn bộ val/test (cần cả ảnh VN Aerial) | `False` |
| `RECOMPUTE_ALL` | Tính lại pycocotools cho mọi cấu hình | `False` |
| `BOOT_B` | Số lần bootstrap | `1000` |

Chạy toàn bộ mất khoảng vài chục phút vì phải chấm điểm và bootstrap.

### Huấn luyện lại

Xem trước kế hoạch, không train:

```bash
python scripts/training/v5_scene_train.py --dry-run
```

Train:

```bash
python scripts/training/v5_scene_train.py
```

Lượt nào đã có tệp `DONE` trong `runs/detect/<tên>/` sẽ được **bỏ qua**. Muốn train lại một lượt, sao lưu rồi xóa tệp
`DONE` và thư mục `weights/` của lượt đó, sau đó chạy với `--only <tên>`.

### Tạo bản WiSE-FT

```bash
python scripts/training/v5_scene_wise.py --bases v5sc_baseline --alphas 0.3 0.5 0.7
```

Lệnh này ghi đè các tệp cùng tên trong `weights/wise_v5sc/`.

### Đánh giá

```bash
python scripts/evaluation/v5_scene_eval.py ultra frcnn coco select boot
```

Kết quả đã có trong `outputs/v5_scene_eval/` sẽ không bị tính lại. Để tính mới vào thư mục khác, đặt biến môi trường
`V5SC_EVAL_OUT`.

```bash
python scripts/evaluation/v5_scene_error_analysis.py
```

```bash
python scripts/evaluation/v5_scene_paper_numbers.py
```

### Ứng dụng đếm xe

```bash
streamlit run ui/streamlit_app.py
```

Tải video lên, chọn mô hình (mặc định là mô hình được chọn), đặt vạch đếm, xem video chú thích và tải CSV sự kiện.
Cách hoạt động:

1. YOLOv8s phát hiện xe trên từng khung hình.
2. ByteTrack gán ID theo vết.
3. Đếm khi điểm neo của xe cắt vạch ảo; mỗi cặp (vạch, ID) chỉ đếm một lần, lớp được bỏ phiếu theo độ tin cậy.

### Kiểm thử

```bash
pip install pytest
```

```bash
pytest tests
```

## Kết quả chi tiết

### AP50 theo lớp (test)

| Mô hình | motorcycle | car | bus | truck |
|---|---|---|---|---|
| YOLOv8s được chọn | 0,8378 | 0,8852 | 0,6933 | **0,6723** |
| Cơ sở | 0,8127 | 0,8629 | 0,5765 | 0,5937 |
| Cơ sở + COCO | 0,8597 | 0,8537 | **0,7551** | 0,5758 |
| Faster R-CNN | **0,8643** | **0,8999** | 0,6531 | 0,5531 |

### mAP50 theo khung cảnh

| Mô hình | S09 + S10 (ngày) | S04 ngày | S04 đêm |
|---|---|---|---|
| YOLOv8s được chọn | 0,7823 | 0,7657 | 0,7850 |
| Cơ sở | 0,7354 | 0,7882 | 0,7373 |
| Faster R-CNN | 0,7458 | 0,7682 | 0,7904 |

### Phân tích lỗi (mô hình được chọn, conf 0,25, IoU 0,5)

| Lớp | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| motorcycle | 31.664 | 5.555 | 10.467 | 0,8507 | 0,7516 |
| car | 6.239 | 820 | 1.953 | 0,8838 | 0,7616 |
| bus | 473 | 250 | 301 | 0,6542 | 0,6111 |
| truck | 601 | 602 | 336 | 0,4996 | 0,6414 |

Vật nhỏ là điểm yếu chính: recall xe máy nhỏ 36,4%, ô tô nhỏ 8,3%.

<img src="outputs/v5_scene_eval/fig_confusion_vi.png" alt="Ma trận nhầm lẫn" width="520">

### Tốc độ (RTX 3500 Ada)

| Mô hình | Kết quả |
|---|---|
| YOLOv8s FP32, batch 1 | 6,66 ms mỗi ảnh |
| Faster R-CNN FP32, batch 1 | 42,36 ms mỗi ảnh |
| Pipeline phát hiện + theo vết + đếm | 77,1 khung hình/giây (41,8 khi ghi video) |

### Cấu hình không hiệu quả

Thêm tầng P2 (test mAP50 0,6725) và tăng độ phân giải lên 1.280 (0,6616) làm giảm kết quả. p4_scale và r_progressive
không vượt mô hình cơ sở ngoài phạm vi dao động giữa các hạt giống.

## Cấu trúc thư mục

### Cây thư mục

Thư mục / tệp đánh dấu `*` **không có trong repo** (bị `.gitignore`): được tạo khi chạy `scripts/setup_data.py`, khi
train hoặc khi đánh giá.

```
vn-traffic-final/
├── README.md                       tài liệu chính (tệp này)
├── DATA_LICENSE.md                 nguồn và giấy phép từng bộ dữ liệu
├── requirements.txt                thư viện Python (phiên bản đã dùng)
├── .gitignore                      loại dữ liệu, trọng số .pt, video, tệp tạm khỏi repo
│
├── configs/                        CẤU HÌNH
│   ├── counting_zones.json         vạch đếm cho từng video (tọa độ pixel gốc)
│   └── train_args/*.yaml           siêu tham số đầy đủ của từng lượt train YOLO (14 tệp)
│
├── data/                           DỮ LIỆU
│   ├── manifests/
│   │   ├── v5_scene_manifest.json  quy tắc chia, khung cảnh → tập, số ảnh / hộp mỗi tập
│   │   └── coco2k_files.txt        danh sách 2.000 ảnh COCO được trộn vào train
│   ├── merged_v5_scene/*           ảnh + nhãn train / val / test (giải nén từ Release)
│   ├── merged_v5_scene_coco2k/*    như trên + 2.000 ảnh COCO (hardlink, không tốn thêm ổ)
│   ├── vn_vehicles_aerial_all/*    VN Aerial, chỉ dùng để đánh giá ngoài miền
│   ├── data_*.yaml*                tệp cấu hình dữ liệu cho Ultralytics, sinh theo đường dẫn máy bạn
│   └── test_videos/raw/*           video để thử ứng dụng đếm xe (tự đặt vào)
│
├── downloads/*                     các gói .tar tải từ Release v1.0
│
├── src/                            THƯ VIỆN LÕI (được ui/ và notebook import)
│   ├── tracking/                   theo vết + đếm xe qua vạch
│   ├── pipeline/                   ghép phát hiện → theo vết → đếm thành một hàm
│   ├── stats/                      thống kê và vẽ biểu đồ lưu lượng
│   ├── evaluation/                 chỉ số đếm xe, phân tích lỗi phát hiện
│   └── detection/                  wrapper train / suy luận YOLO (bản đầu dự án)
│
├── scripts/                        SCRIPT CHẠY MỘT LẦN (theo thứ tự quy trình)
│   ├── setup_data.py               bước 0: tải + giải nén dữ liệu và trọng số
│   ├── data_prep/                  bước 1: dựng bộ dữ liệu (cần dữ liệu gốc)
│   ├── training/                   bước 2: train YOLO, Faster R-CNN, tạo WiSE-FT
│   ├── evaluation/                 bước 3: chấm điểm, chọn mô hình, bootstrap, phân tích lỗi
│   ├── verify/                     kiểm tra bổ sung: ma trận nhầm lẫn, đo tốc độ
│   └── colab/                      sinh notebook Faster R-CNN cho Google Colab
│
├── notebooks/                      NOTEBOOK
│   ├── ssrc_end_to_end.ipynb       toàn bộ dự án từ dữ liệu đến kết quả (đã lưu output)
│   ├── frcnn_v5_scene_local.ipynb  train Faster R-CNN trên máy
│   └── colab_frcnn_v5_scene.ipynb  train Faster R-CNN trên Colab
│
├── runs/detect/<tên lượt>/         NHẬT KÝ TRAIN YOLO (Ultralytics ghi ra)
├── weights/                        TRỌNG SỐ (tệp .pt tải từ Release)
│   ├── trained/frcnn_v5_scene/     cấu hình, môi trường, nhật ký train Faster R-CNN
│   └── wise_v5sc/                  các bản WiSE-FT + manifest.json
│
├── outputs/                        KẾT QUẢ
│   ├── v5_scene_eval/              số liệu chấm điểm gốc (JSON) + ví dụ lỗi
│   ├── notebook_ssrc/              hình và bảng do notebook end-to-end xuất ra
│   └── verify/                     kết quả đo tốc độ
│
├── ui/                             ỨNG DỤNG
│   ├── streamlit_app.py            giao diện web: đếm xe trên video, gán nhãn ảnh, thống kê
│   └── image_batch.py              logic tab "Ảnh hàng loạt" (tách ra để kiểm thử)
│
└── tests/                          KIỂM THỬ pytest (không cần GPU)
```

### Luồng giữa các tệp

```
setup_data.py ──► data/merged_v5_scene*, weights/*.pt, data/*.yaml
                       │
                       ▼
training/v5_scene_train.py ──(configs/train_args/*.yaml)──► runs/detect/v5sc_*/
training/v5_scene_wise.py  ──(runs/detect/*/weights/best.pt)──► weights/wise_v5sc/
                       │
                       ▼
evaluation/v5_scene_eval.py ──► outputs/v5_scene_eval/{ultralytics,pycocotools,selection,bootstrap}.json
evaluation/v5_scene_error_analysis.py ──► error_analysis_selected.json, error_examples/, fig_confusion_vi.png
evaluation/v5_scene_paper_numbers.py ──► paper_numbers.json (gom mọi con số dùng trong báo cáo)
                       │
                       ▼
notebooks/ssrc_end_to_end.ipynb ──► outputs/notebook_ssrc/{figs,tables}/

ui/streamlit_app.py ──► src/pipeline/run.py ──► src/tracking/track.py (YOLO + ByteTrack)
                                           └──► src/tracking/counter.py (đếm qua vạch, configs/counting_zones.json)
                    └──► src/stats/ (thống kê, biểu đồ)
```

### `configs/`

| Tệp | Vai trò |
|---|---|
| `counting_zones.json` | Định nghĩa vạch đếm theo từng video: độ phân giải gốc, tọa độ hai đầu vạch, hướng đếm (`both`, ...). `src/tracking/counter.py` tự co giãn tọa độ nếu video có độ phân giải khác. |
| `train_args/v5sc_baseline.yaml` | Lượt **cơ sở**: YOLOv8s khởi tạo từ COCO, 40 epoch, ảnh 960. |
| `train_args/v5sc_baseline_coco2k.yaml` | Như cơ sở nhưng dữ liệu có thêm 2.000 ảnh COCO (chống quên). |
| `train_args/v5sc_cw.yaml` | **YOLOv8s-CW**: tinh chỉnh tiếp từ cơ sở với trọng số lớp `cls_pw = 0,5`. |
| `train_args/v5sc_ctrl_cw05_s{0,1,2}.yaml` | Đối chứng: `cls_pw = 0,5`, 3 hạt giống. |
| `train_args/v5sc_ctrl_cw0_s{0,1,2}.yaml` | Đối chứng: `cls_pw = 0` (không trọng số lớp), 3 hạt giống — để tách hiệu ứng trọng số lớp khỏi hiệu ứng "train thêm". |
| `train_args/v5sc_p4_scale.yaml` | Thử tăng biên độ phóng to/thu nhỏ khi tăng cường dữ liệu. |
| `train_args/v5sc_p4_imgsz1280.yaml` | Thử train ở ảnh 1.280. |
| `train_args/v5sc_r_p2.yaml` | Thử thêm đầu phát hiện tầng P2 (vật nhỏ). |
| `train_args/v5sc_r_progressive.yaml`, `..._s1.yaml` | Train tăng dần độ phân giải 960 → 1.280 (2 hạt giống). |

Các tệp này là bản sao `args.yaml` mà Ultralytics ghi ra; `v5_scene_train.py` đọc chúng để train lại đúng cấu hình.

### `data/`

| Tệp / thư mục | Vai trò |
|---|---|
| `manifests/v5_scene_manifest.json` | "Hợp đồng" của bộ dữ liệu: quy tắc chia, ánh xạ khung cảnh → tập, số ảnh bị loại theo nguồn, số ảnh / hộp / hộp theo lớp mỗi tập. Dùng để đối chiếu sau khi giải nén. |
| `manifests/coco2k_files.txt` | Tên 2.000 ảnh COCO train2017 đã chọn (một dòng một tệp). |
| `merged_v5_scene/{images,labels}/{train,val,test}/` | Bộ dữ liệu chính, nhãn YOLO 4 lớp. |
| `merged_v5_scene_coco2k/` | Bộ trên + COCO 2k; `setup_data.py` tạo bằng hardlink. |
| `vn_vehicles_aerial_all/` | 635 ảnh VN Aerial (val + test của nguồn), chỉ để đánh giá. |
| `data_v5_scene.yaml`, `data_v5_scene_coco2k.yaml`, `data_vn_aerial_all.yaml` | Tệp dữ liệu cho Ultralytics; sinh tự động, chứa đường dẫn tuyệt đối nên không commit. |

### `src/` — thư viện lõi

| Tệp | Vai trò | Dùng bởi |
|---|---|---|
| `tracking/track.py` | Bọc `YOLO.track()` với ByteTrack / BoT-SORT có sẵn của Ultralytics; tự chọn thiết bị CUDA → MPS → CPU; trả về luồng khung hình kèm ID vết. | `pipeline/run.py` |
| `tracking/counter.py` | Bộ đếm qua vạch: `Line` (vạch), `load_lines` (đọc + kiểm tra + co giãn tọa độ), `Counter` (giữ trạng thái mỗi vết). Chỉ đếm khi vết đã ổn định ở **hai phía** vạch (có vùng trễ chống rung hộp), bỏ qua khi vết mất quá lâu, mỗi cặp (vạch, ID) đếm một lần, lớp xe chọn bằng bỏ phiếu theo độ tin cậy. | `pipeline/run.py`, notebook, `tests/test_counter.py` |
| `pipeline/run.py` | Hàm `run_pipeline()`: đọc video → phát hiện + theo vết → đếm → vẽ lớp phủ → ghi video chú thích và CSV sự kiện (`frame, time_sec, line, track_id, class_name`, ghi nguyên tử). Có CLI `python -m src.pipeline.run`. | `ui/streamlit_app.py`, notebook |
| `stats/aggregator.py` | Chuyển CSV sự kiện thành DataFrame; tổng hợp theo lớp / vạch / hướng, theo phút / giờ / khoảng tùy chọn, lưu lượng xe/phút, giai đoạn cao điểm, đếm tích lũy. | `ui/streamlit_app.py`, `tests/test_aggregator.py` |
| `stats/visualize.py` | Biểu đồ matplotlib: số xe theo lớp, theo khoảng thời gian, heatmap, tích lũy, so sánh vạch. | `ui/streamlit_app.py` |
| `evaluation/metrics.py` | Chỉ số đếm xe: accuracy, MAE, MAPE; chỉ số **thay thế** cho theo vết (tỷ lệ đếm thừa, độ ổn định ID). Không phải IDF1/MOTA chuẩn. | `ui/streamlit_app.py`, `tests/test_metrics.py` |
| `evaluation/det_analysis.py` | Phân tích lỗi phát hiện độc lập Ultralytics: ghép dự đoán–nhãn, recall theo kích thước COCO, ma trận nhầm lẫn, quét ngưỡng conf, ảnh tệ nhất. | notebook phân tích |
| `evaluation/compare.py` | So số đếm của hệ thống với số đếm thủ công (JSON) cho một video. | dùng tay |
| `evaluation/eval_full.py` | Đánh giá 2 tầng: (A) mAP trên tập test, (B) độ chính xác đếm trên video có nhãn đếm. | dùng tay |
| `detection/train.py`, `infer.py`, `evaluate.py` | Wrapper train / suy luận / chấm mAP YOLO từ **giai đoạn đầu** dự án. Kết quả trong README **không** dùng các tệp này; train chính thức dùng `scripts/training/v5_scene_train.py`. | dùng tay |

### `scripts/` — script chạy theo quy trình

**Gốc**

| Tệp | Vai trò |
|---|---|
| `setup_data.py` | Tải các gói `.tar` từ Release v1.0 bằng `gh` (hoặc dùng `--no-download` nếu đã tải tay vào `downloads/`), giải nén, tạo `merged_v5_scene_coco2k` bằng hardlink và sinh `data/*.yaml`. |

**`data_prep/`** — ghi lại cách dựng dữ liệu; cần dữ liệu gốc **không kèm trong repo** (bộ đã dựng sẵn nằm trong Release)

| Tệp | Vai trò |
|---|---|
| `build_v5_scene.py` | Dựng bộ **V5_scene**: gán mỗi ảnh vào khung cảnh camera, chia train / val / test theo khung cảnh, loại hai nguồn thiếu nhãn > 15%, ghi `data_v5_scene.yaml`. |
| `build_v6split_coco.py` | Chọn ảnh COCO train2017 có xe và đổi nhãn sang 4 lớp: gộp hộp xe máy với người lái, tô xám xe tải COCO (lẫn xe bán tải). Phiên bản gốc dùng 5.000 ảnh; bộ hiện tại dùng 2.000 ảnh trong `coco2k_files.txt`. |
| `download_vn_aerial.py` | Tải VN Aerial (val + test, 635 ảnh) từ Ultralytics Platform, đổi mã lớp, kiểm tra trùng ảnh với tập train bằng MD5. |
| `export_missing_label_view.py` | Dùng YOLOv8x (COCO) tìm xe mà nhãn gốc bỏ sót, xuất ảnh để xem và tệp đề xuất nhãn; là căn cứ ước tính tỷ lệ thiếu nhãn theo nguồn. Chỉ đọc, không sửa nhãn. |
| `validate_labels.py` | Kiểm tra toàn vẹn nhãn YOLO trước khi train: đủ tệp nhãn, mã lớp hợp lệ, tọa độ trong [0, 1], hộp không suy biến / vượt biên, đúng 5 cột. |

**`training/`**

| Tệp | Vai trò |
|---|---|
| `v5_scene_train.py` | Hàng đợi train toàn bộ lượt YOLO (đọc `configs/train_args/`) và Faster R-CNN. Bỏ qua lượt có `DONE`, tự train tiếp từ `last.pt` nếu bị ngắt. `--dry-run` xem kế hoạch, `--only <tên>` chạy một lượt. |
| `v5_scene_wise.py` | Tạo bản **WiSE-FT**: nội suy backbone (lớp 0–9) giữa bản tinh chỉnh và YOLOv8s COCO, tính lại BatchNorm trên 256 ảnh train, ghi `weights/wise_v5sc/<base>_a<α>.pt` + `manifest.json`. |
| `build_frcnn_notebook_v5_scene.py` | Sinh `notebooks/frcnn_v5_scene_local.ipynb` (train Faster R-CNN trên máy, tự resume). |

**`evaluation/`**

| Tệp | Vai trò |
|---|---|
| `v5_scene_eval.py` | Chấm điểm toàn bộ, gồm các bước chọn được: `ultra` (Ultralytics `val()` cho mọi mô hình YOLO trên val / test / aerial), `frcnn` (dự đoán Faster R-CNN), `coco` (pycocotools mAP, theo khung cảnh, theo lớp), `select` (chọn mô hình theo mAP50-95 val), `boot` (bootstrap KTC 95%). Bước nào đã có kết quả thì bỏ qua. |
| `v5_scene_error_analysis.py` | Phân tích lỗi mô hình được chọn: TP / FP / FN theo lớp, theo kích thước, ngày / đêm, ma trận nhầm lẫn, ảnh ví dụ lỗi. Tái dùng logic của `verify/31_error_analysis.py` và `verify/86_plot_confusion_vi.py`. |
| `v5_scene_paper_numbers.py` | Gom mọi con số dùng trong báo cáo vào `paper_numbers.json`; tính thêm bootstrap cho đối chứng `cls_pw` và trọng số lớp. |

**`verify/`**

| Tệp | Vai trò |
|---|---|
| `31_error_analysis.py` | Phân tích lỗi gốc (bản V5+ trước đây); được `v5_scene_error_analysis.py` gọi lại với đường dẫn mới. |
| `86_plot_confusion_vi.py` | Vẽ ma trận nhầm lẫn nhãn tiếng Việt. |
| `86_speed_eval_mode.py` | Đo độ trễ YOLOv8s và Faster R-CNN ở **đúng chế độ** dùng để chấm độ chính xác (cùng ngưỡng, cùng NMS, batch 1). Ghi `outputs/verify/speed_eval_mode_rerun.json`, không ghi đè số cũ. |

**`colab/`**

| Tệp | Vai trò |
|---|---|
| `build_frcnn_notebook.py` | Bộ sinh notebook Faster R-CNN gốc (công thức train, tự resume từ Google Drive). |
| `build_frcnn_notebook_v5_scene_colab.py` | Sinh `notebooks/colab_frcnn_v5_scene.ipynb` (30 epoch, dữ liệu V5_scene). |
| `run_notebook_cells.py` | Chạy các ô code của notebook Colab trên máy local (bỏ ô cài pip). |

> Một số docstring trong `scripts/` nhắc tới tệp của phiên bản trước (`V5+`, `pack_v5_scene_for_colab.sh`,
> `chong_quen_wise.py`, ...) không có trong repo; đó là ghi chú lịch sử, không ảnh hưởng các lệnh ở mục Cách dùng.

### `notebooks/`

| Tệp | Vai trò |
|---|---|
| `ssrc_end_to_end.ipynb` | Notebook chính, 11 phần: dữ liệu → kiểm tra rò rỉ → tăng cường → train → WiSE-FT → chọn mô hình → đánh giá → bootstrap → phân tích lỗi → chạy thử / tốc độ / đếm xe → đối chiếu số liệu. Đã lưu output, mở trên GitHub là xem được. |
| `frcnn_v5_scene_local.ipynb` | Train Faster R-CNN ResNet50-FPN trên máy (được `v5_scene_train.py` gọi). |
| `colab_frcnn_v5_scene.ipynb` | Cùng công thức, chạy trên Google Colab. |

### `runs/detect/` — nhật ký train YOLO

Mỗi thư mục là một lượt, tên trùng với tệp trong `configs/train_args/`. Trọng số `weights/best.pt`, `last.pt` không
commit (tải từ Release).

| Tệp trong mỗi lượt | Nội dung |
|---|---|
| `args.yaml` | Siêu tham số thực tế của lượt. |
| `results.csv` | Loss và mAP / precision / recall trên val theo từng epoch. |
| `results.png` | Đồ thị của `results.csv`. |
| `Box{P,R,F1,PR}_curve.png` | Đường precision, recall, F1, PR trên val. |
| `confusion_matrix*.png` | Ma trận nhầm lẫn trên val (số đếm và chuẩn hóa). |
| `labels.jpg` | Phân bố lớp, vị trí và kích thước hộp trong tập train. |
| `train_batch*.jpg` | Ảnh train sau tăng cường (đầu và cuối quá trình). |
| `val_batch*_{labels,pred}.jpg` | Nhãn thật và dự đoán trên vài ảnh val. |
| `DONE` | Đánh dấu lượt đã xong; `v5_scene_train.py` dựa vào đây để bỏ qua. |

Các lượt `v5sc_ctrl_*` chỉ giữ `args.yaml`, `results.csv`, `DONE` (lượt đối chứng ngắn).

### `weights/`

| Tệp | Vai trò |
|---|---|
| `wise_v5sc/manifest.json` | Thông tin mỗi bản WiSE-FT: mô hình gốc, α, lớp được trộn, số ảnh dùng tính lại BatchNorm. |
| `wise_v5sc/v5sc_{baseline,cw}_a{0.3,0.5,0.7}.pt`\* | Trọng số WiSE-FT. **Mô hình được chọn: `v5sc_baseline_a0.7.pt`**. |
| `trained/frcnn_v5_scene/config.json` | Siêu tham số train Faster R-CNN. |
| `trained/frcnn_v5_scene/train_log.csv` | Loss, val mAP50 / mAP, lr, thời gian mỗi epoch. |
| `trained/frcnn_v5_scene/env*.json` | Phiên bản thư viện, CUDA, GPU (máy local và Colab T4). |
| `trained/frcnn_v5_scene/resume_history.txt` | Các lần train tiếp sau khi bị ngắt. |
| `trained/frcnn_v5_scene/*.pt`\* | Trọng số Faster R-CNN. |

### `outputs/`

**`v5_scene_eval/`** — số liệu gốc, mọi bảng và hình đều tính lại được từ đây

| Tệp | Nội dung |
|---|---|
| `gt_{val,test,aerial}.json` | Nhãn thật dạng COCO, sinh từ nhãn YOLO, dùng cho pycocotools. |
| `ultralytics.json` | Kết quả `val()` của Ultralytics, khóa `<tập>/<mô hình>`. |
| `pycocotools.json` | mAP50 / mAP50-95 tổng và theo lớp, theo tập con khung cảnh (`test_s09s10_ngay`, `test_s04_ngay`, `test_s04_dem`). |
| `selection.json` | Quy tắc chọn, xếp hạng theo val, mô hình được chọn. |
| `bootstrap.json` | KTC 95% bootstrap cho các hiệu số mAP trên test và aerial. |
| `error_analysis_selected.json` | TP / FP / FN theo lớp, kích thước, ngày / đêm; ma trận nhầm lẫn. |
| `error_examples/*.jpg` | Ảnh ví dụ: `missed_` (bỏ sót), `extra_` (báo thừa), `wrong_cls_` (nhầm lớp). |
| `fig_confusion_vi.png` | Ma trận nhầm lẫn nhãn tiếng Việt. |
| `paper_numbers.json` | Mọi con số dùng trong báo cáo, gom một chỗ. |
| `v5_scene_manifest.json`, `wise_manifest.json` | Bản sao manifest dữ liệu và WiSE-FT tại thời điểm chấm. |

**`notebook_ssrc/`** — do `ssrc_end_to_end.ipynb` xuất ra; tiền tố số ở tên hình là số phần trong notebook

| Tệp | Nội dung |
|---|---|
| `figs/00_pipeline.png` | Sơ đồ quy trình tổng. |
| `figs/01_*`, `figs/02_*` | Phân bố dữ liệu, mẫu nhãn, kiểm tra dHash, ước tính thiếu nhãn. |
| `figs/03_*` | Tăng cường dữ liệu (từng phép, kết hợp), đổi nhãn COCO. |
| `figs/04_*` | Bảng cấu hình, đường cong train từng lượt và Faster R-CNN. |
| `figs/05_wise.png`, `06_chon_mo_hinh.png` | WiSE-FT theo α; xếp hạng chọn mô hình. |
| `figs/07_*` | So sánh chính, mọi cấu hình, theo khung cảnh, đường PR. |
| `figs/08_*` | Bootstrap, dao động theo hạt giống. |
| `figs/09_*` | Nhầm lẫn, recall theo kích thước, ví dụ lỗi. |
| `figs/10_*` | Dự đoán mẫu, tốc độ. |
| `tables/bang*.csv` | Các bảng đánh số dùng trong báo cáo (dữ liệu, mọi cấu hình, so sánh chính, theo khung cảnh, theo lớp, TP / FP / FN). |
| `tables/*.csv` khác | Bảng phụ: bootstrap, dHash, độ trễ, đối chứng hạt giống, trọng số lớp, kích thước hộp, recall ngày / đêm, thông số mô hình, ... |

**`verify/`**

| Tệp | Nội dung |
|---|---|
| `speed_cw.json` | Tốc độ YOLOv8s FP16 / FP32, Faster R-CNN, pipeline có / không ghi video (phiên bản trước). |
| `speed_eval_mode.json` | Tốc độ ở đúng chế độ chấm độ chính xác (phiên bản trước). |

### `ui/`

| Tệp | Vai trò |
|---|---|
| `streamlit_app.py` | Ứng dụng web, 4 tab. **Chạy pipeline**: tải video, chọn mô hình (có thể so với YOLOv8s COCO gốc), đặt vạch đếm, chạy `run_pipeline`, xem video chú thích (chuyển H.264 để phát trên trình duyệt), tải CSV sự kiện. **Ảnh hàng loạt**: chạy 1–2 mô hình trên nhiều ảnh, xem cạnh nhau, tải ZIP nhãn YOLO. **Thống kê**: biểu đồ lưu lượng từ `src/stats/`. **Đánh giá**: so số đếm với số đếm thủ công bằng `src/evaluation/metrics.py`. |
| `image_batch.py` | Logic tab ảnh hàng loạt: giải mã ảnh, dự đoán, lọc hộp quá lớn, vẽ hộp, xuất nhãn YOLO 4 lớp, đóng gói ZIP. |

### `tests/`

| Tệp | Kiểm tra |
|---|---|
| `test_counter.py` | Đếm một lần mỗi vết, chống rung trong vùng trễ, không đếm ảo khi mất vết lâu, bỏ phiếu lớp, giao đoạn thẳng, co giãn tọa độ vạch. |
| `test_aggregator.py` | Cột thời gian, gom theo phút / giờ, lưu lượng, cao điểm, đếm tích lũy, dữ liệu rỗng. |
| `test_metrics.py` | Accuracy, MAE, MAPE, kiểm tra độ dài đầu vào. |
| `test_runtime_pipeline.py` | `run_pipeline` với mô hình giả: ghi CSV nguyên tử, báo lỗi khi thiếu video. |

## Hạn chế

1. Phần lớn cấu hình chỉ train một lần; dao động giữa các hạt giống tới 3,84 điểm.
2. Hai bộ phát hiện khác cỡ (11,1 triệu so với 41,4 triệu tham số); Faster R-CNN quá khớp từ khoảng epoch 5.
3. Tập train có 49,8% hộp lớn, tập test chỉ 7,5%, góp phần làm recall vật nhỏ thấp.
4. Nhãn có thể còn thiếu; ảnh SOICT Night trên Roboflow là ảnh đã tăng cường sẵn.
5. Tập test chỉ có ba khung cảnh tại TP.HCM.
6. **Độ chính xác đếm xe, IDF1, MOTA chưa được đo** vì chưa có video gán nhãn đếm và ID.

### Lưu ý khi tái lập

- Số tốc độ trong `outputs/verify/` được đo ở phiên bản trước, trên 1.500 ảnh camera SOICT, với trọng số YOLOv8s cùng
  kiến trúc. `scripts/verify/86_speed_eval_mode.py` đo lại trên tập test hiện tại và ghi ra tệp riêng, nên số có thể khác.
- Môi trường đã dùng: PyTorch 2.7.1, TorchVision 0.22.1, Ultralytics 8.4.126.
- Video demo đếm xe không kèm theo. Đặt video của bạn vào `data/test_videos/raw/demo_traffic.mp4` nếu muốn chạy ô đếm
  trong notebook.
- Ảnh VN Aerial không kèm theo; tải bằng `scripts/data_prep/download_vn_aerial.py` và xem điều khoản của trang nguồn.
  Kết quả đã chấm vẫn đọc được từ `outputs/v5_scene_eval/`.

## Giấy phép và nguồn

- Dữ liệu SOICT 2024, SOICT Night, Vietnam Vehicles v10: CC BY 4.0 (Roboflow Universe). Chi tiết ở
  [`DATA_LICENSE.md`](DATA_LICENSE.md).
- COCO: nhãn CC BY 4.0; ảnh theo điều khoản Flickr của từng ảnh.
- Mã và trọng số YOLOv8 thuộc [Ultralytics](https://github.com/ultralytics/ultralytics), giấy phép AGPL-3.0.
- Faster R-CNN từ TorchVision.

### Tham khảo chính

- Redmon et al., *You Only Look Once*, CVPR 2016.
- Ren et al., *Faster R-CNN*, NeurIPS 2015.
- Zhang et al., *ByteTrack*, ECCV 2022.
- Wortsman et al., *Robust fine-tuning of zero-shot models* (WiSE-FT), CVPR 2022.
- Lin et al., *Microsoft COCO*, ECCV 2014.

Dự án phục vụ học tập và nghiên cứu.
