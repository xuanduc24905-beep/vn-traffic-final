#!/usr/bin/env python3
"""Sinh notebook Colab train Faster R-CNN tren V5_scene, 30 epoch (cung cong thuc ban Colab cua bai, chi doi du lieu
va so epoch; sua them loi "\\n" trong o 6 cua builder goc). Ra: notebooks/colab_frcnn_v5_scene.ipynb
Chuan bi du lieu: bash scripts/colab/pack_v5_scene_for_colab.sh
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "scripts/colab/build_frcnn_notebook.py").read_text(encoding="utf-8")
# Cac cap (chuoi trong builder goc, chuoi thay the): doi duong dan / ten du lieu V5+ -> V5_scene, 8 -> 30 epoch,
# va sua loi "\n" trong o 6 (cap cuoi).
reps = [
    ('OUT = ROOT / "notebooks/colab_frcnn_v5plus.ipynb"', 'OUT = ROOT / "notebooks/colab_frcnn_v5_scene.ipynb"'),
    ("pack_v5plus_for_colab.sh", "pack_v5_scene_for_colab.sh"),
    ("v5plus_frcnn", "v5_scene_frcnn"),
    ("frcnn_v5plus/", "frcnn_v5_scene/"),
    ('DRIVE / "frcnn_v5plus"', 'DRIVE / "frcnn_v5_scene"'),
    ('Path("/content/v5plus")', 'Path("/content/v5_scene")'),
    ('data="V5+ (merged_v5plus)", epochs=8,', 'data="V5_scene (merged_v5_scene)", epochs=30,'),
    ("# Train lại Faster R-CNN ResNet50-FPN trên V5+ (Colab)", "# Train Faster R-CNN ResNet50-FPN trên V5_scene, 30 epoch (Colab)"),
    ("rồi chạy `python scripts/colab/verify_frcnn_v5plus.py`", "rồi chấm bằng `scripts/evaluation/v5_scene_eval.py frcnn coco boot`"),
    ("python {ENV['python']})" + "\\" + "n\")", "python {ENV['python']})" + "\\\\" + "n\")"),
]
# Moi chuoi phai co trong builder goc (bao loi som neu builder goc bi sua), roi chay ban da thay.
for a, b in reps:
    assert src.count(a) >= 1, a
    src = src.replace(a, b)
exec(compile(src, "build_frcnn_notebook_v5_scene_colab", "exec"),
     {"__file__": str(ROOT / "scripts/colab/build_frcnn_notebook.py"), "__name__": "__main__"})
