#!/usr/bin/env python3
"""Gom moi con so dung trong bai v5 vao outputs/v5_scene_eval/paper_numbers.json (lay truc tiep tu tep ket qua).

Them hai phep tinh chua co trong v5_scene_eval.py:
  - bootstrap cho doi chung cls_pw: hieu so trung binh 3 hat giong (cls_pw 0,5 - 0) va (cls_pw 0 - co so), 1.000 lan
  - trong so lop cls_pw = 0,5 tinh tu so hop tap huan luyen V5_scene (cong thuc (1) cua bai)
Chay: python scripts/evaluation/v5_scene_paper_numbers.py
"""
import csv
import importlib.util
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "outputs/v5_scene_eval"
# Dung lai cac ham cham diem cua v5_scene_eval.py (gt_of, match, mAP, ...) de khong viet lai.
spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts/evaluation/v5_scene_eval.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

# Doc cac tep ket qua da co.
U = json.loads((E / "ultralytics.json").read_text())
C = json.loads((E / "pycocotools.json").read_text())
SEL = json.loads((E / "selection.json").read_text())
BOOT = json.loads((E / "bootstrap.json").read_text())
ERR = json.loads((E / "error_analysis_selected.json").read_text())
NAMES = ["motorcycle", "car", "bus", "truck"]
out = {"selected": SEL["selected"], "selection_ranking_val": SEL["ranking_val_mAP50_95"]}


def row(m):
    """Moi chi so cua mo hinh m: mAP val (Ultralytics) va mAP / P / R / AP theo lop tren test, 3 tap con, aerial (pycocotools)."""
    g = lambda s, k: C.get(f"{s}/{m}", {}).get(k)
    r = {"val_mAP50_95": U.get(f"val/{m}", {}).get("mAP50_95"), "val_mAP50": U.get(f"val/{m}", {}).get("mAP50")}
    for s in ("test", "test_s09s10_ngay", "test_s04_ngay", "test_s04_dem", "aerial"):
        r[s] = {k: g(s, k) for k in ("mAP50", "mAP50_95", "P", "R", "AP50_per_class", "n_images", "n_gt")}
    return r


models = sorted({k.split("/", 1)[1] for k in C if k.startswith("test/")})
out["models"] = {m: row(m) for m in models}

# epoch thuc chay / tot nhat (fitness = mAP50-95 val) cua moi luot YOLO
ep = {}
for d in sorted((ROOT / "runs/detect").glob("v5sc_*")):
    # Epoch tot nhat = epoch co mAP50-95 val cao nhat trong results.csv.
    rows = [{k.strip(): v for k, v in x.items()} for x in csv.DictReader(open(d / "results.csv"))]
    m = [float(x["metrics/mAP50-95(B)"]) for x in rows]
    ep[d.name] = {"epochs_run": len(m), "best_epoch": int(np.argmax(m)) + 1}
fr = list(csv.DictReader(open(ROOT / "weights/trained/frcnn_v5_scene/train_log.csv")))
v = [float(x["val_mAP50"]) for x in fr]
ep["frcnn"] = {"epochs_run": len(v), "best_epoch": int(np.argmax(v)) + 1, "val_mAP50_per_epoch": [round(x, 4) for x in v]}
out["epochs"] = ep

# trong so lop (cong thuc 1): w_c = (1/n_c)^g / mean
cnt = {n: 0 for n in NAMES}
for f in (ROOT / "data/merged_v5_scene/labels/train").glob("*.txt"):
    for ln in f.read_text().splitlines():
        if ln.strip():
            cnt[NAMES[int(ln.split()[0])]] += 1
# Trong so lop dang (1 / n_c)^0,5 chuan hoa cho trung binh = 1 (cls_pw = 0,5).
raw = {n: (1 / c) ** 0.5 for n, c in cnt.items()}
mu = st.mean(raw.values())
out["train_box_counts"] = cnt
out["class_weights_clspw05"] = {n: raw[n] / mu for n in NAMES}

# doi chung cls_pw: trung binh, SD, theo hat giong, bootstrap
ctrl = {g: [f"v5sc_ctrl_{g}_s{s}" for s in range(3)] for g in ("cw0", "cw05")}
cs = {}
for g, ms in ctrl.items():
    for key in ("val_mAP50_95",):
        vals = [out["models"][m][key] for m in ms]
        cs[f"{g}_{key}"] = (st.mean(vals), st.stdev(vals))
    for s in ("test", "aerial"):
        vals = [out["models"][m][s]["mAP50"] for m in ms]
        cs[f"{g}_{s}_mAP50"] = (st.mean(vals), st.stdev(vals), vals)
        vals = [out["models"][m][s]["mAP50_95"] for m in ms]
        cs[f"{g}_{s}_mAP50_95"] = (st.mean(vals), st.stdev(vals))
    cs[f"{g}_test_AP50_per_class"] = {n: st.mean(out["models"][m]["test"]["AP50_per_class"][n] for m in ms) for n in NAMES}
cs["per_seed_test_diff_cw05_minus_cw0"] = [out["models"][f"v5sc_ctrl_cw05_s{s}"]["test"]["mAP50"]
                                         - out["models"][f"v5sc_ctrl_cw0_s{s}"]["test"]["mAP50"] for s in range(3)]
# Bootstrap ghep cap cho doi chung: cung bo chi so anh cho moi mo hinh, lay trung binh 3 hat giong moi nhom.
rng = np.random.default_rng(0)
for sname in ("test", "aerial"):
    gt = ev.gt_of(sname); G = ev.gt_boxes(gt); n = len(gt["images"])
    need = ctrl["cw0"] + ctrl["cw05"] + ["v5sc_baseline"]
    S = {m: ev.match(G, ev.load_preds(sname, m, n)) for m in need}
    idx = [rng.integers(0, n, n) for _ in range(ev.B)]
    bs = {m: np.array([ev.mAP(S[m], G, ii) for ii in idx]) for m in need}
    full = {m: float(ev.mAP(S[m], G, range(n))) for m in need}
    m0 = np.mean([bs[m] for m in ctrl["cw0"]], 0); m5 = np.mean([bs[m] for m in ctrl["cw05"]], 0)
    f0 = np.mean([full[m] for m in ctrl["cw0"]]); f5 = np.mean([full[m] for m in ctrl["cw05"]])
    cs[f"boot_{sname}"] = {
        "cw05_mean - cw0_mean": {"point": f5 - f0, "ci95": list(np.percentile(m5 - m0, [2.5, 97.5]))},
        "cw0_mean - baseline": {"point": f0 - full["v5sc_baseline"],
                                "ci95": list(np.percentile(m0 - bs["v5sc_baseline"], [2.5, 97.5]))}}
out["clspw_control"] = cs
out["bootstrap"] = BOOT
# Phan tich loi cua mo hinh duoc chon (tu error_analysis_selected.json).
out["error_analysis"] = {k: ERR[k] for k in ("per_class", "per_size", "per_daynight", "confusion_matrix")}
(E / "paper_numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print("selected", out["selected"]); print("epochs", {k: (v["epochs_run"], v["best_epoch"]) for k, v in ep.items()})
print("train counts", cnt, {k: round(v, 3) for k, v in out["class_weights_clspw05"].items()})
print(json.dumps({k: v for k, v in cs.items() if k.startswith(("boot", "per_seed", "cw0_test_mAP50", "cw05_test_mAP50"))}, indent=1, default=float))
