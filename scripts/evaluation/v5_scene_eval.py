#!/usr/bin/env python3
"""Danh gia toan bo mo hinh cua bai bao SSRC tren V5_scene (chay sau scripts/training/v5_scene_train.py).

Cac buoc (chay lan luot, moi buoc ghi ket qua vao outputs/v5_scene_eval/, chay lai thi bo qua phan da co):
  ultra   model.val() cua Ultralytics (FP16, conf 0,001, IoU 0,7, toi da 300 hop) cho moi mo hinh YOLO co trong runs/detect
          (v5sc_*) va weights/wise_v5sc/*.pt, tren: val (chon mo hinh), test (2.196 anh), aerial (VN Aerial 635 anh).
          Luu du doan NMS da nhan (save_json) thanh .npz de cham bang pycocotools.
  frcnn   du doan Faster R-CNN (nguong diem 0,001, NMS 0,5, toi da 300 hop) tren val, test, aerial.
  coco    pycocotools mAP@0,5 va mAP@0,5:0,95 cho moi .npz tren test, aerial va 3 tap con cua test
          (S09+S10 ngay, S04 ngay, S04 dem); ghi them P/R tai nguong cho F1 trung binh cao nhat.
  select  chon mo hinh YOLO cuoi theo mAP@0,5:0,95 tren TAP XAC THUC (khong xem test) -> selection.json
  boot    khoang tin cay 95% bootstrap (1.000 lan lay mau lai anh) cho cac cap so sanh chinh.
Chay:  python scripts/evaluation/v5_scene_eval.py ultra frcnn coco select boot
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# Thu muc ket qua (doi bang bien moi truong V5SC_EVAL_OUT) va thu muc tam cho du doan cua Ultralytics.
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("V5SC_EVAL_OUT", ROOT / "outputs/v5_scene_eval"))
TMP = Path(os.environ.get("V5SC_EVAL_TMP", "/tmp/claude-1000/v5sc_valpred"))
# Bon lop; MAXDET = so hop toi da moi anh; B = so lan bootstrap; REC = 101 muc recall cua COCO.
NAMES = ["motorcycle", "car", "bus", "truck"]
MAXDET = 300
B = 1000
REC = np.linspace(0, 1, 101)
# Ba tap duoc cham: (tep yaml, split, thu muc anh).
SETS = {  # ten: (yaml, split, thu muc anh)
    "val": ("data/data_v5_scene.yaml", "val", "data/merged_v5_scene/images/val"),
    "test": ("data/data_v5_scene.yaml", "test", "data/merged_v5_scene/images/test"),
    "aerial": ("data/data_vn_aerial_all.yaml", "test", "data/vn_vehicles_aerial_all/images/test"),
}
# Tap con theo khung canh camera cua test, nhan dang bang tien to ten tep anh.
SUBSETS = {"test_s09s10_ngay": ("soict24_cam_09_", "soict24_cam_10_"), "test_s04_ngay": ("soict24_cam_04_",),
           "test_s04_dem": ("soictnight_cam_05_",)}
IMGSZ = {"v5sc_p4_imgsz1280": 1280, "v5sc_r_progressive": 1280}  # cham o kich thuoc giai doan train cuoi (+ them 960)
FRCNN_CKPT = ROOT / "weights/trained/frcnn_v5_scene/best.pt"


def yolo_models():
    """Moi mo hinh YOLO can cham: {ten: duong dan .pt}.

    Gom best.pt cua moi luot runs/detect/v5sc_* da xong (co tep DONE) va moi ban WiSE-FT trong weights/wise_v5sc/
    (ten co tien to "wise_").
    """
    m = {}
    for d in sorted((ROOT / "runs/detect").glob("v5sc_*")):
        if (d / "DONE").exists() and (d / "weights/best.pt").exists():
            m[d.name] = d / "weights/best.pt"
    for p in sorted((ROOT / "weights/wise_v5sc").glob("*.pt")):
        m["wise_" + p.stem] = p
    return m


def list_images(d: Path):
    """Danh sach anh trong thu muc d, sap theo ten (thu tu nay la image_id 0..n-1 cua tep gt_*.json)."""
    return sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def build_gt(imgs):
    """Doi nhan YOLO cua danh sach anh sang dinh dang COCO (bbox x, y, w, h pixel; category_id = lop + 1)."""
    from PIL import Image
    images, anns, aid = [], [], 1
    for i, p in enumerate(imgs):
        w, h = Image.open(p).size
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        # Tep nhan nam o thu muc labels/ song song voi images/.
        lp = Path(str(p.parent).replace("/images/", "/labels/")) / (p.stem + ".txt")
        for ln in lp.read_text().splitlines() if lp.exists() else []:
            s = ln.split()
            if len(s) < 5:
                continue
            c, xc, yc, bw, bh = int(s[0]), *map(float, s[1:5])
            bw, bh = bw * w, bh * h
            anns.append({"id": aid, "image_id": i, "category_id": c + 1,
                         "bbox": [xc * w - bw / 2, yc * h - bh / 2, bw, bh], "area": bw * bh, "iscrowd": 0})
            aid += 1
    return {"images": images, "annotations": anns, "categories": [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]}


def gt_of(sname):
    """Nhan that COCO cua tap sname; tao gt_<sname>.json lan dau roi doc lai tu tep cho cac lan sau."""
    p = OUT / f"gt_{sname}.json"
    if not p.exists():
        p.write_text(json.dumps(build_gt(list_images(ROOT / SETS[sname][2]))))
    return json.loads(p.read_text())


def load_json(name):
    """Doc tep ket qua trong OUT; tra {} neu chua co (de buoc chay lai bo qua phan da xong)."""
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else {}


def save_json(name, obj):
    """Ghi tep ket qua vao OUT (ghi sau moi mo hinh de dung giua chung khong mat ket qua)."""
    (OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def step_ultra():
    """Buoc ultra: Ultralytics val() cho moi mo hinh YOLO x moi tap, luu chi so va du doan (.npz).

    Du doan duoc luu theo dang moi anh mot mang [x1, y1, x2, y2, score, lop] de buoc coco va boot
    cham lai ma khong can chay mo hinh nua.
    """
    from ultralytics import YOLO
    res = load_json("ultralytics.json")
    for name, ck in yolo_models().items():
        # Luot train o 1.280 duoc cham ca o 1.280 (ten goc) va 960 (ten @960).
        sizes = [IMGSZ[name], 960] if name in IMGSZ else [960]
        for sz in sizes:
            tag = name if sz == sizes[0] else f"{name}@{sz}"
            for sname, (yml, split, _) in SETS.items():
                key = f"{sname}/{tag}"
                if key in res:
                    continue
                gt = gt_of(sname)
                # Ultralytics dat image_id = ten tep (khong duoi): anh xa ve id so trong gt.
                by_stem = {Path(i["file_name"]).stem: i["id"] for i in gt["images"]}
                proj = TMP / f"{sname}_{tag}"
                t0 = time.time()
                r = YOLO(str(ck)).val(data=str(ROOT / yml), split=split, imgsz=sz, batch=16, conf=0.001, iou=0.7,
                                      max_det=MAXDET, half=True, device=0, plots=False, verbose=False, save_json=True,
                                      project=str(proj), name="v", exist_ok=True)
                preds = json.loads((proj / "v/predictions.json").read_text())
                per = {i: [] for i in range(len(gt["images"]))}
                for p in preds:
                    # Doi bbox COCO (x, y, w, h) sang [x1, y1, x2, y2, score, lop 0..3].
                    x, y, w, h = p["bbox"]
                    per[by_stem[str(p["image_id"])]].append([x, y, x + w, y + h, p["score"], p["category_id"] - 1])
                np.savez_compressed(OUT / f"pred_{sname}_{tag}.npz",
                                    **{f"b{i}": np.array(per[i], dtype=np.float64).reshape(-1, 6) for i in per})
                shutil.rmtree(proj, ignore_errors=True)
                res[key] = {"ckpt": str(ck.relative_to(ROOT)), "imgsz": sz, "mAP50": float(r.box.map50),
                            "mAP50_95": float(r.box.map), "P": float(r.box.mp), "R": float(r.box.mr),
                            "AP50_per_class": {NAMES[k]: float(v) for k, v in enumerate(r.box.ap50)},
                            "sec": round(time.time() - t0, 1)}
                print(key, {k: round(v, 4) for k, v in res[key].items() if isinstance(v, float)}, flush=True)
                save_json("ultralytics.json", res)


def step_frcnn():
    """Buoc frcnn: chay Faster R-CNN tren val / test / aerial va luu du doan cung dinh dang .npz voi YOLO."""
    import cv2
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.transforms import functional as F
    if not FRCNN_CKPT.exists():
        print("chua co", FRCNN_CKPT)
        return
    st = torch.load(FRCNN_CKPT, map_location="cpu", weights_only=False)
    # Cung cau hinh khi cham do chinh xac: diem toi thieu 0,001, NMS 0,5, toi da 300 hop; 5 lop = 4 xe + nen.
    m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=800, max_size=1333,
                                box_score_thresh=0.001, box_detections_per_img=MAXDET, box_nms_thresh=0.5)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 5)
    m.load_state_dict(st["model"])
    m.eval().cuda()
    for sname in SETS:
        out = OUT / f"pred_{sname}_frcnn.npz"
        if out.exists():
            continue
        imgs = list_images(ROOT / SETS[sname][2])
        gt_of(sname)
        preds = {}
        with torch.inference_mode():
            for i, p in enumerate(imgs):
                # Doc BGR -> RGB -> tensor [0, 1]; nhan TorchVision 1..4 -> 0..3.
                o = m([F.to_tensor(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)).cuda()])[0]
                preds[f"b{i}"] = np.concatenate([o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()[:, None],
                                                 o["labels"].cpu().numpy()[:, None] - 1], 1).astype(np.float64)
        np.savez_compressed(out, **preds)
        print("frcnn", sname, len(imgs), "anh", flush=True)


def coco_eval(gt, dets):
    """Cham bang pycocotools: mAP50, mAP50-95 tong va AP50, AP50-95 tung lop."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        # Tat output in ra man hinh cua pycocotools.
        cg = COCO(); cg.dataset = gt; cg.createIndex()
        E = COCOeval(cg, cg.loadRes(dets) if dets else None, "bbox")
        E.params.maxDets = [1, 10, MAXDET]
        E.evaluate(); E.accumulate(); E.summarize()
    # precision co dang [nguong IoU, muc recall, lop, vung dien tich, maxDets]; lay vung "all" va maxDets = 300.
    prec = E.eval["precision"]

    def ap(t, k):
        """AP cua lop k tai nguong IoU thu t (bo cac diem recall khong xac dinh = -1)."""
        p = prec[t, :, k, 0, -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else float("nan")
    allp = prec[:, :, :, 0, -1]
    return {"mAP50": float(E.stats[1]), "mAP50_95": float(allp[allp > -1].mean()),
            "AP50_per_class": {NAMES[k]: ap(0, k) for k in range(4)},
            "AP50_95_per_class": {NAMES[k]: float(np.nanmean([ap(t, k) for t in range(prec.shape[0])])) for k in range(4)}}


def load_preds(sname, name, n):
    """Doc du doan da luu cua mo hinh `name` tren tap `sname`: danh sach n mang (k, 6)."""
    z = np.load(OUT / f"pred_{sname}_{name}.npz")
    return [z[f"b{i}"] for i in range(n)]


def to_coco(preds, ids):
    """Doi du doan cua cac anh `ids` sang danh sach detection COCO, danh lai image_id tu 0."""
    dets = []
    for new_id, i in enumerate(ids):
        for b in preds[i]:
            dets.append({"image_id": new_id, "category_id": int(b[5]) + 1,
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(b[4])})
    return dets


def sub_gt(gt, ids):
    """Tap con nhan that COCO chi gom cac anh `ids`, danh lai image_id tu 0 (khop voi to_coco)."""
    keep = {old: new for new, old in enumerate(ids)}
    return {"images": [dict(gt["images"][i], id=keep[i]) for i in ids],
            "annotations": [dict(a, image_id=keep[a["image_id"]]) for a in gt["annotations"] if a["image_id"] in keep],
            "categories": gt["categories"]}


# Ghep tham lam: moi du doan lay nhan that chua dung co IoU lon nhat.
# ---- AP tu viet (giong scripts/verify/81_bootstrap_ci.py, da doi chieu voi pycocotools) ----
def iou(a, b):
    """Ma tran IoU giua a [N, 4] va b [M, 4] (xyxy)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-12)


def gt_boxes(gt):
    """Nhan that theo anh va theo lop: G[anh][lop] = mang hop xyxy (k, 4)."""
    g = [[[] for _ in range(4)] for _ in gt["images"]]
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        g[a["image_id"]][a["category_id"] - 1].append([x, y, x + w, y + h])
    return [[np.array(c).reshape(-1, 4) for c in im] for im in g]


def match(G, preds):
    """Ghep du doan voi nhan that, IoU >= 0,5, rieng tung lop, theo diem giam dan (nhu COCO).

    Tra S[anh][lop] = (diem cac du doan, mang True/False du doan do la TP).
    Ghep mot lan cho ca tap; bootstrap chi can lay mau lai anh tren ket qua nay.
    """
    S = []
    for i, p in enumerate(preds):
        row = []
        for c in range(4):
            q = p[p[:, 5] == c]
            q = q[np.argsort(-q[:, 4], kind="mergesort")]
            g = G[i][c]
            tp = np.zeros(len(q), bool)
            if len(q) and len(g):
                M = iou(q[:, :4], g)
                used = np.zeros(len(g), bool)
                for k in range(len(q)):
                    mm = np.where(used, -1, M[k]); j = int(mm.argmax())
                    if mm[j] >= 0.5:
                        used[j] = True; tp[k] = True
            row.append((q[:, 4], tp))
        S.append(row)
    return S


def ap_from(scores, tps, ngt):
    """AP noi suy 101 diem (cach cua COCO) tu diem, nhan TP va so nhan that."""
    if ngt == 0:
        return np.nan
    o = np.argsort(-scores, kind="mergesort")
    tp = tps[o]; ctp = np.cumsum(tp); cfp = np.cumsum(~tp)
    rc = ctp / ngt; pr = ctp / np.maximum(ctp + cfp, 1e-12)
    # Lam tron precision thanh duong bao giam dan (nhu COCO), roi lay precision tai 101 muc recall.
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    idx = np.searchsorted(rc, REC, side="left")
    return np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0).mean()


def mAP(S, G, ids):
    """mAP50 trung binh 4 lop tren tap anh `ids` (co the lap lai anh, dung cho bootstrap)."""
    return np.nanmean([ap_from(np.concatenate([S[i][c][0] for i in ids]), np.concatenate([S[i][c][1] for i in ids]),
                               sum(len(G[i][c]) for i in ids)) for c in range(4)])


def pr_at_best_f1(S, G):
    """Precision / Recall trung binh 4 lop tai nguong conf cho F1 trung binh lon nhat (quet 1.000 nguong)."""
    th = np.linspace(0, 1, 1000)
    P, R = [], []
    for c in range(4):
        sc = np.concatenate([s[c][0] for s in S]); tp = np.concatenate([s[c][1] for s in S])
        ng = sum(len(g[c]) for g in G)
        o = np.argsort(-sc); sc, tp = sc[o], tp[o]
        ctp = np.cumsum(tp)
        # So du doan co diem >= moi nguong (score da sap giam dan).
        k = np.searchsorted(-sc, -th, side="right")
        t = np.where(k > 0, ctp[np.maximum(k - 1, 0)], 0)
        P.append(np.where(k > 0, t / np.maximum(k, 1), 1.0)); R.append(t / max(ng, 1))
    P, R = np.array(P), np.array(R)
    j = int((2 * P * R / (P + R + 1e-16)).mean(0).argmax())
    return {"conf": float(th[j]), "P": float(P[:, j].mean()), "R": float(R[:, j].mean())}


def models_with_preds(sname):
    """Ten cac mo hinh da co tep du doan pred_<sname>_*.npz."""
    return sorted(p.stem[len(f"pred_{sname}_"):] for p in OUT.glob(f"pred_{sname}_*.npz"))


def step_coco():
    """Buoc coco: cham pycocotools moi mo hinh tren test, aerial va 3 tap con khung canh cua test."""
    res = load_json("pycocotools.json")
    for sname in ("test", "aerial"):
        gt = gt_of(sname)
        n = len(gt["images"])
        # Ca tap, va voi test them 3 tap con khung canh.
        groups = {sname: list(range(n))}
        if sname == "test":
            for sub, pre in SUBSETS.items():
                groups[sub] = [i for i, im in enumerate(gt["images"]) if im["file_name"].startswith(pre)]
        G = gt_boxes(gt)
        for name in models_with_preds(sname):
            preds = load_preds(sname, name, n)
            S = None
            for gname, ids in groups.items():
                key = f"{gname}/{name}"
                if key in res:
                    continue
                if S is None:
                    S = match(G, preds)
                r = coco_eval(sub_gt(gt, ids), to_coco(preds, ids))
                r.update(n_images=len(ids), n_gt=sum(len(G[i][c]) for i in ids for c in range(4)),
                         **pr_at_best_f1([S[i] for i in ids], [G[i] for i in ids]))
                res[key] = r
                print(key, round(r["mAP50"], 4), round(r["mAP50_95"], 4), flush=True)
            save_json("pycocotools.json", res)


def step_select():
    """Chon theo mAP@0,5:0,95 Ultralytics tren tap xac thuc (fitness cua Ultralytics), chi trong cac mo hinh YOLO."""
    u = load_json("ultralytics.json")
    # Chi cac luot YOLO tren val, bo ban @960 va cac luot doi chung cls_pw (khong la ung vien).
    cands = {k.split("/", 1)[1]: v["mAP50_95"] for k, v in u.items() if k.startswith("val/") and "@" not in k
             and "ctrl_" not in k}
    ranked = sorted(cands.items(), key=lambda kv: -kv[1])
    sel = {"rule": "mAP@0,5:0,95 tren tap xac thuc (Ultralytics), khong xem test; doi chung cls_pw khong la ung vien",
           "ranking_val_mAP50_95": ranked, "selected": ranked[0][0] if ranked else None}
    save_json("selection.json", sel)
    print(json.dumps(sel, indent=1, ensure_ascii=False))


def step_boot():
    """Buoc boot: khoang tin cay 95% cho hieu so mAP50 giua cac cap mo hinh.

    Lay mau lai anh co hoan lai B = 1.000 lan; cung bo chi so anh cho moi mo hinh (bootstrap ghep cap)
    nen hieu so phan anh dung do bat dinh khi so hai mo hinh tren cung du lieu.
    """
    sel = load_json("selection.json").get("selected")
    rng = np.random.default_rng(0)
    out = {}
    for sname in ("test", "aerial"):
        gt = gt_of(sname); G = gt_boxes(gt); n = len(gt["images"])
        have = set(models_with_preds(sname))
        # Cac cap so sanh chinh (chi giu cap co du du doan) + moi ban WiSE-FT so voi mo hinh goc cua no.
        pairs = [(a, b) for a, b in [(sel, "frcnn"), (sel, "v5sc_baseline"), ("v5sc_cw", "v5sc_baseline"),
                                     ("v5sc_baseline_coco2k", "v5sc_baseline"), ("v5sc_cw", "frcnn"),
                                     ("v5sc_baseline", "frcnn")]
                 if a and a != b and a in have and b in have]
        pairs += [(m, m.split("wise_", 1)[1].rsplit("_a", 1)[0]) for m in have if m.startswith("wise_")
                  and m.split("wise_", 1)[1].rsplit("_a", 1)[0] in have]
        # Bo cap trung, giu thu tu.
        pairs = list(dict.fromkeys(pairs))
        names = sorted({x for p in pairs for x in p})
        S = {m: match(G, load_preds(sname, m, n)) for m in names}
        idx = [rng.integers(0, n, n) for _ in range(B)]
        boot = {m: np.array([mAP(S[m], G, ii) for ii in idx]) for m in names}
        full = {m: float(mAP(S[m], G, range(n))) for m in names}
        out[sname] = {"mAP50_own": full, "B": B, "diffs": {
            f"{a} - {b}": {"point": full[a] - full[b],
                           "ci95": [float(np.percentile(boot[a] - boot[b], 2.5)), float(np.percentile(boot[a] - boot[b], 97.5))]}
            for a, b in pairs}}
        print(sname, json.dumps(out[sname]["diffs"], indent=1), flush=True)
    save_json("bootstrap.json", out)


def main():
    """Chay cac buoc theo thu tu tren dong lenh (mac dinh: ca 5 buoc)."""
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"ultra": step_ultra, "frcnn": step_frcnn, "coco": step_coco, "select": step_select, "boot": step_boot}
    for s in sys.argv[1:] or ["ultra", "frcnn", "coco", "select", "boot"]:
        print(f"===== {s}", flush=True)
        steps[s]()


if __name__ == "__main__":
    main()
