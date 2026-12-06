#!/usr/bin/env python3
"""Dung bo V5_scene cho ban cap nhat bai bao SSRC (theo gop y phan bien, 30/11/2026).

Nguyen tac:
  1. Chia theo KHUNG CANH camera: ngay va dem cung khung canh luon o cung mot tap
     (outputs/verify/cam_compare_*.jpg: cam_03 ~ cam_01/02, cam_05 ~ cam_04, cam_08 ~ cam_07).
  2. Bo nguon co ti le xe thieu nhan uoc tinh > 15% (outputs/review_missing_labels): VNv3 36,5%, Can Tho 18,5%
     (SOICT ngay 9,4%, SOICT dem 2,6%, v10 ~2,8% duoc giu).

Ket qua (anh = symlink toi data/merged_v5plus, nhan duoc chep):
  train = SOICT ngay cam_01, cam_02, cam_06 + SOICT dem cam_03 + Vietnam Vehicles v10       (khung canh S01, S06)
  val   = SOICT ngay cam_07 + SOICT dem cam_08                                                 (S07)
  test  = SOICT ngay cam_09, cam_10, cam_04 + SOICT dem cam_05                                (S09, S10, S04)
  data/merged_v5_scene, data/data_v5_scene.yaml

Them:
  data/merged_v5_scene_coco2k + data_v5_scene_coco2k.yaml: train them 2.000 anh COCO (chon ngau nhien, hat giong 42,
      tu 5.000 anh COCO da doi nhan cua scripts/data_prep/build_v6split_coco.py: xe may gop nguoi lai, xe tai to xam);
      val/test giu nguyen.
  data/vn_vehicles_aerial_all + data_vn_aerial_all.yaml: VN Aerial gop 486 + 149 = 635 anh lam mot tap kiem thu.
Chay: python3 scripts/data_prep/build_v5_scene.py
"""
import collections
import json
import os
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Nguon: bo V5+ cu (chia theo video) va 5.000 anh COCO da doi nhan; dich: cac bo moi.
SRC = ROOT / "data/merged_v5plus"
DST = ROOT / "data/merged_v5_scene"
COCO_SRC = ROOT / "data/merged_v6split_coco"
DST_COCO = ROOT / "data/merged_v5_scene_coco2k"
AER_SRC = ROOT / "data/vn_vehicles_aerial"
AER_DST = ROOT / "data/vn_vehicles_aerial_all"
NAMES = ["motorcycle", "car", "bus", "truck"]
# So camera SOICT -> khung canh. Camera cung goc nhin (ngay / dem) dung chung mot khung canh.
SCENE = {1: "S01", 2: "S01", 3: "S01", 4: "S04", 5: "S04", 6: "S06", 7: "S07", 8: "S07", 9: "S09", 10: "S10"}
# Khung canh -> tap. Moi khung canh nam tron trong dung mot tap de khong ro ri.
SPLIT_OF_SCENE = {"S01": "train", "S06": "train", "S07": "val", "S04": "test", "S09": "test", "S10": "test"}
# Tien to ten tep cua hai nguon bi loai vi thieu nhan > 15%.
DROP_PREFIX = ("cantho_", "vnv3_")


def is_img(f):
    """True neu ten tep la anh (.jpg / .jpeg / .png)."""
    return f.lower().endswith((".jpg", ".jpeg", ".png"))


def source_of(f):
    """Tu ten tep anh suy ra (nguon, khung canh).

    Anh SOICT co dang soict24_cam_NN_* (ngay) hoac soictnight_cam_NN_* (dem) -> khung canh tra theo bang SCENE.
    Anh v10_* khong thuoc khung canh camera co dinh -> ("v10", None). Nguon bi loai -> (ten nguon, None).
    """
    m = re.match(r"(soict24|soictnight)_cam_(\d+)_", f)
    if m:
        return ("soict_day" if m.group(1) == "soict24" else "soict_night"), SCENE[int(m.group(2))]
    if f.startswith("v10_"):
        return "v10", None
    if f.startswith(DROP_PREFIX):
        return f.split("_")[0], None
    raise SystemExit(f"khong ro nguon: {f}")


def link_split(dst, items):
    """Tao thu muc images/ + labels/ cho moi tap: anh la symlink (khong ton o dia), nhan duoc chep.

    Tra thong ke moi tap: so anh, so hop, so hop theo lop, so anh theo nhom (nguon:khung canh).
    """
    stats = {}
    for sp, lst in items.items():
        (dst / "images" / sp).mkdir(parents=True)
        (dst / "labels" / sp).mkdir(parents=True)
        cls, per = collections.Counter(), collections.Counter()
        for img_path, lab_path, key in lst:
            os.symlink(img_path, dst / "images" / sp / img_path.name)
            shutil.copy2(lab_path, dst / "labels" / sp / lab_path.name)
            for line in open(lab_path):
                if line.strip():
                    cls[int(line.split()[0])] += 1
            per[key] += 1
        stats[sp] = {"images": len(lst), "boxes": sum(cls.values()),
                     "boxes_per_class": {n: cls[i] for i, n in enumerate(NAMES)},
                     "images_per_group": dict(sorted(per.items()))}
    return stats


def write_yaml(name, path, note, test="images/test"):
    """Ghi tep data/<name> cho Ultralytics (duong dan goc, train / val / test, 4 lop)."""
    (ROOT / "data" / name).write_text(
        f"# {note}\n# sinh boi scripts/data_prep/build_v5_scene.py\n"
        f"path: {path}\ntrain: images/train\nval:   images/val\ntest:  {test}\n\nnc: 4\n"
        "names:\n  0: motorcycle\n  1: car\n  2: bus\n  3: truck\n")


def main():
    """Dung V5_scene, ban tron COCO 2k va VN Aerial gop, roi ghi manifest.json."""
    # Doc lai moi anh cua V5+ (ca ba tap cu), gan tap moi theo khung canh.
    items = {"train": [], "val": [], "test": []}
    dropped = collections.Counter()
    for sp in ("train", "val", "test"):
        for f in sorted(os.listdir(SRC / "images" / sp)):
            if not is_img(f):
                continue
            src, scene = source_of(f)
            if src in ("cantho", "vnv3"):
                dropped[src] += 1
                continue
            new_sp = SPLIT_OF_SCENE[scene] if scene else "train"   # v10 -> train
            key = f"{src}:{scene}" if scene else src
            items[new_sp].append((SRC / "images" / sp / f, SRC / "labels" / sp / (os.path.splitext(f)[0] + ".txt"), key))

    # kiem tra khong trung khung canh, khong trung ten
    scenes = {sp: {k.split(":")[1] for *_, k in lst if ":" in k} for sp, lst in items.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (scenes[a] & scenes[b]), (a, b, scenes[a] & scenes[b])
        assert not ({p.name for p, *_ in items[a]} & {p.name for p, *_ in items[b]}), (a, b)

    # Xoa ban cu truoc khi dung lai (chi xoa symlink va nhan chep, khong dong toi anh goc).
    for d in (DST, DST_COCO, AER_DST):
        if d.exists():
            shutil.rmtree(d)
    stats = link_split(DST, items)
    write_yaml("data_v5_scene.yaml", DST, "V5_scene: chia theo khung canh camera, bo Can Tho va VNv3")

    # Ban tron 2.000 anh COCO (chi them vao train)
    if not (COCO_SRC / "images/train").is_dir():  # chi can de train ban tron COCO, khong can khi test
        print(f"[bo qua] khong co {COCO_SRC} -> khong dung ban v5_scene_coco2k")
        coco = None
    else:
        coco = sorted(f for f in os.listdir(COCO_SRC / "images/train") if f.startswith("coco_") and is_img(f))
        assert len(coco) == 5000, len(coco)
    pick, stats_c = [], {"train": {"images": 0, "boxes_per_class": {}}}
    if coco:
        # Chon ngau nhien 2.000 / 5.000 anh COCO voi hat giong co dinh 42.
        pick = sorted(random.Random(42).sample(coco, 2000))
        items_c = {sp: list(lst) for sp, lst in items.items()}
        items_c["train"] += [(COCO_SRC / "images/train" / f, COCO_SRC / "labels/train" / (f[:-4] + ".txt"), "coco")
                             for f in pick]
        stats_c = link_split(DST_COCO, items_c)
        write_yaml("data_v5_scene_coco2k.yaml", DST_COCO, "V5_scene + 2.000 anh COCO trong tap huan luyen (val/test giu nguyen)")

    # VN Aerial gop 635 anh lam mot tap kiem thu
    aer = {"test": [(AER_SRC / "images" / sp / f, AER_SRC / "labels" / sp / (f[:-4] + ".txt"), f"aerial_{sp}")
                    for sp in ("val", "test") for f in sorted(os.listdir(AER_SRC / "images" / sp)) if is_img(f)]}
    aer["train"], aer["val"] = aer["test"][:1], aer["test"][:1]   # Ultralytics can train/val khong rong; khong dung
    stats_a = link_split(AER_DST, aer)
    write_yaml("data_vn_aerial_all.yaml", AER_DST, "VN Aerial gop 635 anh, CHI dung split test (train/val chi la cho trong)")

    # Manifest: quy tac chia, khung canh moi tap, so anh bi loai, thong ke cac bo (ban sao o data/manifests/).
    man = {"rule": "chia theo khung canh camera; bo nguon thieu nhan > 15% (Can Tho, VNv3)",
           "scene_to_split": SPLIT_OF_SCENE, "scenes": {k: sorted(v) for k, v in scenes.items()},
           "dropped_images": dict(dropped), "v5_scene": stats,
           "coco2k": {"source": str(COCO_SRC), "seed": 42, "files": pick[:5] + ["..."], "train": stats_c["train"]},
           "vn_aerial_all_test": stats_a["test"]}
    (DST / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    if pick:
        (DST_COCO / "coco2k_files.txt").write_text("\n".join(pick) + "\n")
    print(json.dumps({k: man[k] for k in ("scenes", "dropped_images", "v5_scene")}, indent=1, ensure_ascii=False))
    print("coco2k train:", stats_c["train"]["images"], stats_c["train"]["boxes_per_class"])
    print("aerial_all test:", stats_a["test"]["images"], stats_a["test"]["boxes_per_class"])


if __name__ == "__main__":
    main()
