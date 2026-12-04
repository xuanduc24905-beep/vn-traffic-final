# Phát hiện phương tiện giao thông Việt Nam: YOLOv8s và Faster R-CNN (V5_scene)

Mã nguồn, dữ liệu và trọng số của bài NCKH (SSRC) / báo cáo cuối kì. Dữ liệu chia theo **khung cảnh camera**.

## Kết quả chính (pycocotools)

| Mô hình | Test mAP50 | Test mAP50-95 | VN Aerial mAP50 |
|---|---|---|---|
| **YOLOv8s + WiSE-FT α=0,7 (chọn theo val)** | **0,7721** | **0,4226** | 0,4355 |
| YOLOv8s cơ sở | 0,7114 | 0,3859 | 0,4422 |
| YOLOv8s-CW | 0,7431 | 0,4117 | 0,4134 |
| Cơ sở + 2.000 ảnh COCO | 0,7611 | 0,4174 | 0,5530 |
| Faster R-CNN ResNet50-FPN | 0,7426 | 0,4024 | 0,4312 |

Phần lớn cấu hình chỉ train một lần; các lượt chỉ khác hạt giống chênh tới 3,84 điểm, nên mức hơn Faster R-CNN là bằng chứng sơ bộ.

## Cài đặt

```bash
pip install -r requirements.txt
```

```bash
python scripts/setup_data.py
```

Lệnh thứ hai tải dữ liệu và trọng số từ Release `v1.0` (cần `gh auth login` nếu repo private).

## Chạy lại kết quả (không train)

Mở `notebooks/ssrc_end_to_end.ipynb` và chạy toàn bộ.

## Quy trình đầy đủ

| Bước | Lệnh |
|---|---|
| Train 14 lượt YOLO + Faster R-CNN | `python scripts/training/v5_scene_train.py` |
| WiSE-FT | `python scripts/training/v5_scene_wise.py` |
| Chấm điểm, chọn mô hình, bootstrap | `python scripts/evaluation/v5_scene_eval.py` |
| Phân tích lỗi | `python scripts/evaluation/v5_scene_error_analysis.py` |
| Gom số liệu | `python scripts/evaluation/v5_scene_paper_numbers.py` |
| Ứng dụng đếm xe | `streamlit run ui/streamlit_app.py` |
| Kiểm thử | `pytest tests` |

Lượt đã có tệp `DONE` sẽ được bỏ qua. `scripts/data_prep/` ghi lại cách tạo dữ liệu; các script này cần dữ liệu gốc
(không kèm trong repo), còn bộ đã dựng sẵn nằm trong Release.

## Cấu trúc

- `src/` theo vết, đếm, pipeline; `ui/` ứng dụng Streamlit
- `configs/train_args/` siêu tham số từng lượt
- `runs/detect/v5sc_*` nhật ký train; `outputs/v5_scene_eval/` kết quả chấm

Nguồn dữ liệu và giấy phép: `DATA_LICENSE.md`.

## Lưu ý khi tái lập

- Số tốc độ trong bài (`outputs/verify/speed_eval_mode.json`, `speed_cw.json`) được đo ở phiên bản trước, trên
  1.500 ảnh camera SOICT, với trọng số YOLOv8s cùng kiến trúc. `scripts/verify/86_speed_eval_mode.py` đo lại trên tập
  test V5_scene và ghi ra tệp riêng, nên số có thể khác.
- Độ chính xác đếm xe, IDF1, MOTA chưa được đo.

- Video demo đếm xe không kèm theo (chưa rõ giấy phép). Đặt video của bạn vào `data/test_videos/raw/demo_traffic.mp4`.
- Ảnh VN Aerial không kèm theo; tải bằng `scripts/data_prep/download_vn_aerial.py` và xem điều khoản của trang nguồn.
  Kết quả đã chấm trên VN Aerial vẫn đọc được từ `outputs/v5_scene_eval/`.
- Mã và trọng số YOLOv8 thuộc Ultralytics, giấy phép AGPL-3.0.
