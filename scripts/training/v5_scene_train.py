#!/usr/bin/env python3
"""Train lai toan bo bai bao SSRC tren bo V5_scene (chia theo khung canh camera, bo Can Tho va VNv3).

Moi luot YOLO doc lai DUNG args.yaml cua luot goc trong bai, chi doi: du lieu, ten luot (tien to v5sc_),
diem khoi tao (cac luot khoi tao am lay v5sc_baseline thay cho exp_baseline) va hat giong cua cac luot doi chung.
Them: v5sc_baseline_coco2k (cong thuc co so + 2.000 anh COCO) va Faster R-CNN train tren may
(notebooks/frcnn_v5_scene_local.ipynb, cung cong thuc ban Colab cua bai).

- Chay tuan tu theo thu tu uu tien; giu khoa logs/cuoi_ki.lock nen hang doi cuoi ki tu cho.
- Chay lai duoc sau khi may tat: luot co tep DONE thi bo qua, luot dang do (co last.pt) thi train tiep.
- --dry-run: chi in va kiem tra cau hinh.

Chay:  python scripts/training/v5_scene_train.py [--only ten ...]
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/detect"
DATA = ROOT / "data/data_v5_scene.yaml"
DATA_COCO = ROOT / "data/data_v5_scene_coco2k.yaml"
LOCK = ROOT / "logs/cuoi_ki.lock"
PY = sys.executable
BASE_BEST = RUNS / "v5sc_baseline/weights/best.pt"
FRCNN_OUT = ROOT / "weights/trained/frcnn_v5_scene"

# (ten, luot goc lay args.yaml, diem khoi tao, kien truc .yaml neu co, ghi de them)
PLAN = [
    ("v5sc_baseline", "exp_baseline", "yolov8s.pt", None, {}),
    ("v5sc_cw", "r_clspw_v2", BASE_BEST, None, {}),
    ("v5sc_baseline_coco2k", "exp_baseline", "yolov8s.pt", None, {"data": str(DATA_COCO)}),
    ("frcnn", None, None, None, {}),
    ("v5sc_ctrl_cw0_s0", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 0}),
    ("v5sc_ctrl_cw05_s0", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 0}),
    ("v5sc_ctrl_cw0_s1", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 1}),
    ("v5sc_ctrl_cw05_s1", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 1}),
    ("v5sc_ctrl_cw0_s2", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 2}),
    ("v5sc_ctrl_cw05_s2", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 2}),
    ("v5sc_p4_scale", "p4_scale_from_baseline", BASE_BEST, None, {}),
    ("v5sc_r_p2", "r_p2", "yolov8s.pt", "yolov8s-p2.yaml", {}),
    ("v5sc_r_progressive_s1", "r_progressive_s1", "yolov8s.pt", None, {}),
    ("v5sc_r_progressive", "r_progressive", RUNS / "v5sc_r_progressive_s1/weights/best.pt", None, {}),
    ("v5sc_p4_imgsz1280", "p4_imgsz1280_from_baseline", BASE_BEST, None, {}),
]
# Cac khoa trong args.yaml cu khong dung lai (duong dan may cu, ten luot, che do resume ...).
DROP = {"save_dir", "model", "data", "name", "project", "resume", "exist_ok", "pretrained"}


def log(msg):
    """In thong bao kem moc thoi gian."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def build_cfg(name, orig, extra):
    """Doc sieu tham so cua luot tu configs/train_args/<name>.yaml va thay du lieu / thu muc ra / ten luot.

    extra ghi de them (vi du du lieu co COCO, hat giong). `orig` chi de in log.
    """
    a = yaml.safe_load(open(ROOT / "configs/train_args" / f"{name}.yaml"))  # sieu tham so cua tung luot
    # bo khoa None: ban 8.4.142 ghi vai khoa = null ma 8.4.126 khong nhan; mac dinh cung la None/False
    cfg = {k: v for k, v in a.items() if k not in DROP and v is not None}
    cfg.update(data=str(DATA), project=str(RUNS), name=name, exist_ok=True)
    cfg.update(extra)
    return cfg


def run_frcnn(dry):
    """Train Faster R-CNN bang cach chay cac o cua notebooks/frcnn_v5_scene_local.ipynb (che do may local)."""
    if (FRCNN_OUT / "DONE").exists():
        log("frcnn: da xong, bo qua")
        return
    nb = ROOT / "notebooks/frcnn_v5_scene_local.ipynb"
    log(f"frcnn <- {nb.name}; du lieu {DATA.parent / 'merged_v5_scene'}; ra {FRCNN_OUT}")
    if dry:
        return
    FRCNN_OUT.mkdir(parents=True, exist_ok=True)
    # Notebook doc cac bien moi truong nay de chuyen sang che do train tren may (khong Google Drive).
    env = dict(os.environ, FRCNN_LOCAL="1", FRCNN_LOCAL_DATA=str(ROOT / "data/merged_v5_scene"),
               FRCNN_LOCAL_OUT=str(FRCNN_OUT))
    # cwd khong chua .py de tranh import nham module
    subprocess.run([PY, str(ROOT / "scripts/colab/run_notebook_cells.py"), str(nb)], env=env, cwd=str(FRCNN_OUT),
                   check=True)
    (FRCNN_OUT / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("frcnn: xong")


def run_yolo(name, orig, init, arch, extra, dry):
    """Train mot luot YOLO: bo qua neu da xong, train tiep neu co last.pt dang do, nguoc lai train moi."""
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    d = RUNS / name
    if (d / "DONE").exists():
        log(f"{name}: da xong, bo qua")
        return
    cfg = build_cfg(name, orig, extra)
    # Kiem tra cfg voi Ultralytics ngay ca o che do --dry-run.
    get_cfg(overrides=cfg)  # bao loi ngay neu co khoa khong hop le
    show = {k: cfg[k] for k in ("epochs", "patience", "batch", "imgsz", "lr0", "lrf", "cls_pw", "seed",
                                "close_mosaic", "copy_paste", "scale", "translate") if k in cfg}
    log(f"{name} <- args cua {orig}; data {Path(cfg['data']).name}; khoi tao {Path(str(init)).name}"
        f"{' + ' + arch if arch else ''}; {show}")
    if dry:
        return
    # Diem khoi tao dang chuoi la duong dan tuong doi tu goc repo (vi du yolov8s.pt).
    init = init if isinstance(init, Path) else ROOT / init
    if not init.exists():
        raise SystemExit(f"{name}: chua co diem khoi tao {init}")
    last = d / "weights/last.pt"
    if last.exists():
        import torch
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("epoch", -1) == -1 or ck.get("optimizer") is None:
            # last.pt da bi Ultralytics rut gon = luot da train xong (ke ca dung som) nhung chua kip ghi DONE.
            # KHONG goi resume: Ultralytics se mo mot luot moi voi tham so mac dinh (coco8).
            log(f"{name}: last.pt da hoan tat (epoch -1), chi ghi DONE")
        else:
            log(f"{name}: train tiep tu {last} (epoch {ck['epoch'] + 1})")
            YOLO(str(last)).train(resume=True)
    else:
        # Luot co kien truc rieng (P2): dung tu .yaml roi nap phan trong so tuong thich tu diem khoi tao.
        model = YOLO(arch).load(str(init)) if arch else YOLO(str(init))
        model.train(**cfg)
    (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"{name}: xong")


def main():
    """Kiem tra du lieu, giu khoa (de khong chay chong voi hang doi khac tren cung GPU), roi chay lan luot cac luot."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for p in (DATA, DATA_COCO):
        if not p.exists():
            raise SystemExit(f"Chua co {p}: chay scripts/data_prep/build_v5_scene.py truoc")
    plan = [p for p in PLAN if a.only is None or p[0] in a.only]
    fh = None
    if not a.dry_run:
        LOCK.parent.mkdir(exist_ok=True)
        fh = open(LOCK, "a")
        log(f"Cho khoa {LOCK} ...")
        fcntl.flock(fh, fcntl.LOCK_EX)
        log("Da giu khoa, bat dau")
    for p in plan:
        if p[0] == "frcnn":
            run_frcnn(a.dry_run)
        else:
            run_yolo(*p, dry=a.dry_run)
    log("Hoan tat cac luot da chon")


if __name__ == "__main__":
    sys.exit(main())
