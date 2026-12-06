"""Tải dữ liệu + trọng số từ GitHub Release, giải nén và tạo data/*.yaml.

Chạy một lần sau khi clone:  python scripts/setup_data.py
(Repo private: cần đăng nhập `gh auth login`. Nếu đã tải tay các tệp .tar vào downloads/ thì dùng --no-download.)
"""
import argparse, os, subprocess, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "downloads"
TAG = "v1.0"
NAMES = "nc: 4\nnames:\n  0: motorcycle\n  1: car\n  2: bus\n  3: truck\n"


def yaml_file(name, folder):
    """Ghi data/<name> cho Ultralytics, tro toi data/<folder> bang duong dan tuyet doi tren may hien tai."""
    (ROOT / "data" / name).write_text(
        f"path: {ROOT / 'data' / folder}\ntrain: images/train\nval: images/val\ntest: images/test\n\n{NAMES}")


def link(src, dst):
    """Hardlink src -> dst neu dst chua co; khong hardlink duoc (khac o dia) thi chep."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())


def main():
    """Tai cac goi .tar tu Release (tru khi --no-download), giai nen vao goc repo, dung ban coco2k va sinh yaml."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    DL.mkdir(exist_ok=True)
    if not a.no_download:
        # --skip-existing: tep da tai roi thi khong tai lai.
        subprocess.run(["gh", "release", "download", TAG, "--dir", str(DL), "--skip-existing"], cwd=ROOT, check=True)
    for t in sorted(DL.glob("*.tar")):
        print("giai nen", t.name)
        with tarfile.open(t) as f:
            # filter="data" (Python >= 3.12 / ban va loi) chan tep trong goi ghi ra ngoai thu muc dich.
            f.extractall(ROOT, filter="data") if hasattr(tarfile, "data_filter") else f.extractall(ROOT)
    # V5_scene + COCO 2k = anh V5_scene (hardlink) + 2.000 anh COCO trong goi rieng
    # Goi data_coco2k.tar chi chua 2.000 anh COCO; phan V5_scene duoc hardlink tu bo chinh.
    base, mix = ROOT / "data/merged_v5_scene", ROOT / "data/merged_v5_scene_coco2k"
    for kind in ("images", "labels"):
        for split in ("train", "val", "test"):
            for f in (base / kind / split).glob("*"):
                if f.suffix in (".jpg", ".png", ".jpeg", ".txt"):
                    link(f, mix / kind / split / f.name)
    yaml_file("data_v5_scene.yaml", "merged_v5_scene")
    yaml_file("data_v5_scene_coco2k.yaml", "merged_v5_scene_coco2k")
    yaml_file("data_vn_aerial_all.yaml", "vn_vehicles_aerial_all")
    # In so tep moi tap de doi chieu voi README (5.672 / 1.300 / 2.196 anh).
    for k in ("images", "labels"):
        for s in ("train", "val", "test"):
            print(k, s, len(list((base / k / s).glob("*"))))


if __name__ == "__main__":
    main()
