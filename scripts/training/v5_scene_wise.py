#!/usr/bin/env python3
"""WiSE-FT (Wortsman va cong su, 2022) cho bai bao SSRC tren V5_scene: tron trong so voi YOLOv8s COCO, KHONG train lai.

Cach tron giong scripts/training/chong_quen_wise.py (ban 2, da kiem tren project cuoi ki):
  - chi tron BACKBONE (layer 0..9): w = alpha * w_tinh_chinh + (1 - alpha) * w_COCO; neck + head 4 lop giu ban tinh chinh
    (tron ca neck lam hong mo hinh, mAP ~ 0 o alpha <= 0,5)
  - hieu chinh lai BatchNorm cua rieng cac layer duoc tron tren 256 anh TAP HUAN LUYEN V5_scene (khong dung val/test)
alpha = 1 la ban tinh chinh. alpha duoc CHON TREN TAP XAC THUC (scripts/evaluation/v5_scene_eval.py), khong xem test.

Chay:  python scripts/training/v5_scene_wise.py [--bases v5sc_baseline v5sc_cw] [--alphas 0.3 0.5 0.7]
Ra:    weights/wise_v5sc/<base>_a<alpha>.pt + manifest.json
"""
import argparse
import json
import random
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "weights/wise_v5sc"
TRAIN_IMGS = ROOT / "data/merged_v5_scene/images/train"
MIX_UPTO = 10
BN_IMAGES = 256


def recalibrate_bn(model, n_images, dev):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox
    ims = sorted(TRAIN_IMGS.glob("*.jpg"))
    ims = random.Random(0).sample(ims, n_images)
    model.to(dev).float()
    bns = [m for i, layer in enumerate(model.model) if i < MIX_UPTO
           for m in layer.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # trung binh cong don
    model.eval()
    for m in bns:
        m.train()  # chi BN cua layer duoc tron cap nhat thong ke
    lb = LetterBox((960, 960), auto=False)
    with torch.no_grad():
        for i in range(0, len(ims), 16):
            x = np.stack([lb(image=cv2.imread(str(p)))[..., ::-1].transpose(2, 0, 1) for p in ims[i:i + 16]])
            model(torch.from_numpy(np.ascontiguousarray(x)).to(dev).float() / 255)
    for m in bns:
        m.momentum = 0.03
    model.eval().cpu()


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", nargs="*", default=["v5sc_baseline", "v5sc_cw"])
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.3, 0.5, 0.7])
    ap.add_argument("--ckpt", default=None, help="duong dan diem luu thay cho runs/detect/<base>/weights/best.pt (de thu)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--bn-images", type=int, default=BN_IMAGES)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    coco = YOLO(str(ROOT / "yolov8s.pt")).model.float().state_dict()
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    for base in a.bases:
        ck = Path(a.ckpt) if a.ckpt else ROOT / "runs/detect" / base / "weights/best.pt"
        for alpha in a.alphas:
            m = YOLO(str(ck))
            sd = m.model.float().state_dict()
            mixed = kept = 0
            for k, v in sd.items():
                idx = int(k.split(".")[1])
                if idx >= MIX_UPTO or k not in coco or coco[k].shape != v.shape or not v.dtype.is_floating_point:
                    kept += 1
                    continue
                sd[k] = alpha * v + (1 - alpha) * coco[k].to(v.dtype)
                mixed += 1
            m.model.load_state_dict(sd)
            recalibrate_bn(m.model, a.bn_images, dev)
            dst = out / f"{base}_a{alpha}.pt"
            m.save(str(dst))
            man[dst.name] = {"base": str(ck.relative_to(ROOT)) if ck.is_relative_to(ROOT) else str(ck), "alpha": alpha,
                             "mixed_layers": f"0..{MIX_UPTO - 1}", "tensors_mixed": mixed, "tensors_kept": kept,
                             "bn_recalibrated_on": f"{a.bn_images} anh train V5_scene (hat giong 0)"}
            print(dst.name, man[dst.name], flush=True)
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
