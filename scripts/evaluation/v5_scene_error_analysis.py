#!/usr/bin/env python3
"""Phan tich loi (TP/FP/FN theo lop, theo kich thuoc, ngay/dem, ma tran nham lan) cho mo hinh YOLO duoc chon tren V5_scene.

Dung nguyen logic cua scripts/verify/31_error_analysis.py (predict() NMS mot nhan, conf 0,25, NMS IoU 0,7, ghep IoU >= 0,5;
moi hop that dem dung mot lan), chi doi diem luu, tap kiem thu va tep ket qua; ve lai Hinh 3 bang 86_plot_confusion_vi.py.
Chay: python scripts/evaluation/v5_scene_error_analysis.py [duong_dan_diem_luu]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Mac dinh cham mo hinh duoc chon (WiSE-FT alpha 0,7); truyen duong dan khac o tham so dau de cham mo hinh khac.
ck = sys.argv[1] if len(sys.argv) > 1 else "weights/wise_v5sc/v5sc_baseline_a0.7.pt"
out = "outputs/v5_scene_eval/error_analysis_selected.json"
src = (ROOT / "scripts/verify/31_error_analysis.py").read_text(encoding="utf-8")
# Doc 31_error_analysis.py duoi dang text, thay duong dan / tap test / tep ra / cach gan ngay-dem, roi exec.
# assert dam bao moi chuoi can thay van ton tai (bao loi ngay neu tep goc bi doi).
for a, b in [('ROOT / "runs/detect/r_clspw_v2/weights/best.pt"', f'ROOT / "{ck}"'),
             ('"data/merged_v5plus/images/test"', '"data/merged_v5_scene/images/test"'),
             ('"data/merged_v5plus/labels/test"', '"data/merged_v5_scene/labels/test"'),
             ('"ckpt": "runs/detect/r_clspw_v2/weights/best.pt"', f'"ckpt": "{ck}"'),
             ('"outputs/verify/error_analysis_r_clspw_v2.json"', f'"{out}"'),
             ("Wrote outputs/verify/error_analysis_r_clspw_v2.json", f"Wrote {out}"),
             ('ROOT / "outputs/verify/error_examples_v2"', 'ROOT / "outputs/v5_scene_eval/error_examples"'),
             ('daynight = "day"', 'daynight = "night" if "soictnight" in img_path.name else "day"'),
             ('"V5+_test (1500 images, all SOICT24 day cam_09/cam_10)"',
              '"V5_scene test (2196 anh: SOICT24 ngay cam_09, cam_10, cam_04 + SOICT night cam_05)"')]:
    assert src.count(a) >= 1, a
    src = src.replace(a, b)
exec(compile(src, "31_error_analysis(v5_scene)", "exec"), {"__name__": "__main__", "__file__": str(ROOT / "scripts/verify/31_error_analysis.py")})

# Ve lai ma tran nham lan tieng Viet tu JSON vua ghi, cung cach thay chuoi.
fig = (ROOT / "scripts/verify/86_plot_confusion_vi.py").read_text(encoding="utf-8")
for a, b in [('"outputs/verify/error_analysis_r_clspw_v2.json"', f'"{out}"'),
             ('"outputs/verify/fig_confusion_vi.png"', '"outputs/v5_scene_eval/fig_confusion_vi.png"')]:
    assert fig.count(a) >= 1, a
    fig = fig.replace(a, b)
exec(compile(fig, "86_plot_confusion_vi(v5_scene)", "exec"), {"__file__": str(ROOT / "scripts/verify/86_plot_confusion_vi.py"), "__name__": "__main__"})
