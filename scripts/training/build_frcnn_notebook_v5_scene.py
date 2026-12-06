#!/usr/bin/env python3
"""Sinh notebook Faster R-CNN cho V5_scene, train tu dau tren MAY (khong can Colab).

Lay nguyen cong thuc cua scripts/colab/build_frcnn_notebook.py (ban da dung trong bai), chi doi:
  - bo dong assert "phai co last.pt tai tu Colab" cua che do LOCAL (o day train tu dau; van tu resume neu co last.pt)
  - nhan du lieu trong config.json: "V5_scene (merged_v5_scene)"
Chay notebook: xem buoc frcnn trong scripts/training/v5plus_scene_train.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "scripts/colab/build_frcnn_notebook.py").read_text(encoding="utf-8")
# Cac cap (chuoi trong builder goc, chuoi thay the).
reps = [
    ('OUT = ROOT / "notebooks/colab_frcnn_v5plus.ipynb"', 'OUT = ROOT / "notebooks/frcnn_v5_scene_local.ipynb"'),
    ('    assert (OUT_DIR / "last.pt").exists(), f"chưa có {OUT_DIR / \'last.pt\'} tải từ Colab"\n', ''),
    # 30 epoch, giong ban Colab (notebooks/colab_frcnn_v5_scene.ipynb) de train tiep duoc tu last.pt cua Colab
    ('data="V5+ (merged_v5plus)", epochs=8,', 'data="V5_scene (merged_v5_scene)", epochs=30,'),
    ("assert _old == CFG, (\"config khác bản Colab\", _old, CFG)", "assert _old == CFG, (\"config khác lần chạy trước\", _old, CFG)"),
    # loi cua builder goc khi resume: torch.load(map_location=cuda) dua ca trang thai RNG CPU len GPU -> TypeError
    ('torch.set_rng_state(ck["rng_cpu"])', 'torch.set_rng_state(ck["rng_cpu"].cpu())'),
    # loi cua builder goc: "\n" trong chuoi o 6 bi bien thanh xuong dong that -> SyntaxError trong notebook
    ("python {ENV['python']})" + "\\" + "n\")", "python {ENV['python']})" + "\\\\" + "n\")"),
]
# Moi chuoi phai xuat hien DUNG mot lan trong builder goc, roi chay ban da thay de ghi notebook.
for a, b in reps:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(compile(src, "build_frcnn_notebook_v5_scene", "exec"), {"__file__": str(ROOT / "scripts/colab/build_frcnn_notebook.py"), "__name__": "__main__"})
