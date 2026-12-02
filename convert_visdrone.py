import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def convert_split(raw_dir, out_dir, split_name):
    img_src = Path(raw_dir) / "images"
    ann_src = Path(raw_dir) / "annotations"
    img_dst = Path(out_dir) / "images" / split_name
    lbl_dst = Path(out_dir) / "labels" / split_name
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(list(img_src.glob("*.jpg")), desc=f"Processing {split_name}"):
        os.symlink(img_path.resolve(), img_dst / img_path.name)
        if not ann_src.exists():
            continue  # test-challenge has no ground-truth annotations

        ann_path = ann_src / f"{img_path.stem}.txt"
        if not ann_path.exists():
            continue

        with Image.open(img_path) as im:
            w_img, h_img = im.size

        yolo_lines = []
        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, w, h, score, cls_id = map(int, parts[:6])
                # Skip ignored regions (0) and others (11), shift 1..10 -> 0..9
                if cls_id == 0 or cls_id == 11 or w <= 0 or h <= 0:
                    continue
                x_center = (x + w / 2.0) / w_img
                y_center = (y + h / 2.0) / h_img
                w_norm = w / w_img
                h_norm = h / h_img
                yolo_lines.append(f"{cls_id - 1} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        with open(lbl_dst / f"{img_path.stem}.txt", "w") as out_f:
            out_f.write("\n".join(yolo_lines))

if __name__ == "__main__":
    base_raw = "/content/raw_visdrone"
    base_out = "/content/datasets/VisDrone"
    convert_split(f"{base_raw}/VisDrone2019-DET-train", base_out, "train")
    convert_split(f"{base_raw}/VisDrone2019-DET-val", base_out, "val")
    convert_split(f"{base_raw}/VisDrone2019-DET-test-dev", base_out, "test-dev")
    convert_split(f"{base_raw}/VisDrone2019-DET-test-challenge", base_out, "test-challenge")