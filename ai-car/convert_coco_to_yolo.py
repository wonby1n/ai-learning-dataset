"""
COCO 형식 → YOLO 형식 변환 + train/val 분할

사용법:
  python convert_coco_to_yolo.py
"""

import json
import shutil
import random
from pathlib import Path


COCO_DIR = Path("My First Project.coco/train")
NEG_DIR = Path("car/흠집x")   # 흠집 없는 이미지 폴더
OUTPUT_DIR = Path("dataset")
VAL_RATIO = 0.2
SEED = 42


def convert(coco_dir: Path, output_dir: Path, val_ratio: float, seed: int):
    json_path = coco_dir / "_annotations.coco.json"
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # 카테고리 매핑 (id → 0부터 재정렬, 'objects' 같은 루트 카테고리 제외)
    categories = {c["id"]: c["name"] for c in data["categories"]}
    # scratch만 사용 (id=1), 0-indexed로 변환
    valid_cat_ids = [c["id"] for c in data["categories"] if c["name"] != "objects"]
    cat_id_to_idx = {cat_id: idx for idx, cat_id in enumerate(valid_cat_ids)}
    class_names = [categories[cat_id] for cat_id in valid_cat_ids]

    print(f"클래스: {class_names}")
    print(f"이미지: {len(data['images'])}장")
    print(f"어노테이션: {len(data['annotations'])}개")

    # 이미지별 어노테이션 그룹화
    img_id_to_anns = {}
    for ann in data["annotations"]:
        img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

    # train/val 분할
    random.seed(seed)
    images = data["images"].copy()
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))
    val_images = images[:n_val]
    train_images = images[n_val:]

    splits = {"train": train_images, "val": val_images}

    for split, split_images in splits.items():
        img_out = output_dir / "images" / split
        lbl_out = output_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_info in split_images:
            src = coco_dir / img_info["file_name"]
            if not src.exists():
                print(f"  [건너뜀] 이미지 없음: {src}")
                continue

            # 이미지 복사
            shutil.copy2(src, img_out / img_info["file_name"])

            # YOLO 라벨 변환
            iw, ih = img_info["width"], img_info["height"]
            anns = img_id_to_anns.get(img_info["id"], [])
            label_path = lbl_out / (Path(img_info["file_name"]).stem + ".txt")

            with open(label_path, "w") as f:
                for ann in anns:
                    cat_id = ann["category_id"]
                    if cat_id not in cat_id_to_idx:
                        continue
                    cls_idx = cat_id_to_idx[cat_id]
                    x, y, w, h = [float(v) for v in ann["bbox"]]  # COCO: x_min, y_min, width, height
                    # YOLO: x_center, y_center, width, height (정규화)
                    xc = (x + w / 2) / iw
                    yc = (y + h / 2) / ih
                    nw = w / iw
                    nh = h / ih
                    f.write(f"{cls_idx} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")

        print(f"  {split}: {len(split_images)}장")

    # dataset.yaml 생성
    yaml_path = output_dir / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {output_dir.resolve()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"names: {class_names}\n")

    print(f"\n변환 완료!")
    print(f"  데이터셋: {output_dir}/")
    print(f"  YAML: {yaml_path}")
    return str(yaml_path)


def add_negatives(neg_dir: Path, output_dir: Path, val_ratio: float, seed: int):
    """흠집 없는 이미지를 빈 라벨로 데이터셋에 추가"""
    if not neg_dir.exists():
        print(f"[건너뜀] 흠집x 폴더 없음: {neg_dir}")
        return

    exts = {".jpg", ".jpeg", ".png"}
    images = [f for f in neg_dir.iterdir() if f.suffix.lower() in exts]
    if not images:
        return

    random.seed(seed + 1)
    random.shuffle(images)
    n_val = max(1, int(len(images) * val_ratio))
    splits = {"val": images[:n_val], "train": images[n_val:]}

    for split, files in splits.items():
        img_out = output_dir / "images" / split
        lbl_out = output_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for f in files:
            shutil.copy2(f, img_out / f.name)
            # 빈 라벨 파일 = 흠집 없음
            (lbl_out / (f.stem + ".txt")).touch()

    print(f"  흠집x {len(images)}장 추가 (train: {len(images) - n_val}, val: {n_val})")


if __name__ == "__main__":
    yaml_path = convert(COCO_DIR, OUTPUT_DIR, VAL_RATIO, SEED)
    add_negatives(NEG_DIR, OUTPUT_DIR, VAL_RATIO, SEED)
    print(f"\n다음 단계:")
    print(f"  python train.py --data {yaml_path}")
