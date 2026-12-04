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

```
configs/            vạch đếm, siêu tham số từng lượt train
data/manifests/     mô tả cách chia và danh sách ảnh COCO
notebooks/          notebook end-to-end, notebook Faster R-CNN
runs/detect/        nhật ký train (results.csv, args.yaml, biểu đồ)
weights/            WiSE-FT và Faster R-CNN (tải từ Release)
outputs/            kết quả chấm điểm, hình và bảng
scripts/
  data_prep/        cách tạo bộ dữ liệu
  training/         train YOLO, Faster R-CNN, WiSE-FT
  evaluation/       chấm điểm, chọn mô hình, bootstrap, phân tích lỗi
  verify/           ma trận nhầm lẫn, đo tốc độ
src/                theo vết, đếm, thống kê, pipeline
ui/                 ứng dụng Streamlit
tests/              kiểm thử
```

`scripts/data_prep/` ghi lại cách dựng dữ liệu. Các script này cần dữ liệu gốc **không kèm trong repo**; bộ đã dựng sẵn
nằm trong Release.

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
