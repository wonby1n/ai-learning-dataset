"""
YOLO11 차량 흠집 탐지 추론
- 흠집 위치에 정확한 바운딩박스 표시
- 심각도 자동 판단 (경미 / 보통 / 심각)

사용법:
  python predict.py --image 사진.jpg
  python predict.py --folder 테스트폴더/
  python predict.py --image 사진.jpg --conf 0.3
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path


SEVERITY_COLOR = {
    "경미":  (0, 200, 255),   # 노랑
    "보통":  (0, 120, 255),   # 주황
    "심각":  (0, 0, 220),     # 빨강
}


def estimate_severity(box_area: float, img_area: float) -> str:
    ratio = box_area / img_area
    if ratio < 0.02:
        return "경미"
    elif ratio < 0.08:
        return "보통"
    return "심각"


def draw_boxes(image: np.ndarray, result) -> tuple[np.ndarray, list]:
    img_h, img_w = image.shape[:2]
    img_area = img_h * img_w
    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]

        box_area = (x2 - x1) * (y2 - y1)
        severity = estimate_severity(box_area, img_area)
        color = SEVERITY_COLOR[severity]

        # 바운딩박스
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # 라벨 배경
        label = f"{cls_name} {conf:.0%} [{severity}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(image, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        detections.append({
            "class": cls_name,
            "confidence": round(conf, 3),
            "bbox": [x1, y1, x2, y2],
            "severity": severity,
        })

    # 탐지 요약 (상단)
    n = len(detections)
    summary = f"흠집 {n}개 탐지" if n > 0 else "흠집 없음"
    summary_color = (0, 0, 200) if n > 0 else (0, 180, 0)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (img_w, 45), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)
    cv2.putText(image, summary, (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, summary_color, 2, cv2.LINE_AA)

    return image, detections


def run(args):
    from ultralytics import YOLO

    if not Path(args.weights).exists():
        print(f"[오류] 모델 없음: {args.weights}")
        print("먼저 학습: python train.py")
        return

    model = YOLO(args.weights)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    sources = []
    if args.folder:
        folder = Path(args.folder)
        sources = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png"))
        print(f"{len(sources)}장 처리 중...\n")
    else:
        sources = [Path(args.image)]

    all_results = []

    for img_path in sources:
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            iou=0.45,
            imgsz=640,
            verbose=False,
        )

        image = cv2.imread(str(img_path))
        result = results[0]
        image, detections = draw_boxes(image, result)

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), image)

        n = len(detections)
        marker = "🔴" if n > 0 else "🟢"
        print(f"{marker} {img_path.name}: 흠집 {n}개", end="")
        if detections:
            severities = [d["severity"] for d in detections]
            print(f" ({', '.join(severities)})", end="")
        print()

        all_results.append({"file": img_path.name, "detections": detections})

    if args.save_json:
        json_path = output_dir / "results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 저장: {json_path}")

    print(f"\n결과 저장: {output_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--folder", type=str, default=None)
    parser.add_argument("--weights", type=str, default="runs/detect/car_scratch/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.25, help="신뢰도 임계값")
    parser.add_argument("--output", type=str, default="results/")
    parser.add_argument("--save-json", action="store_true")
    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.error("--image 또는 --folder 를 입력하세요")

    run(args)


if __name__ == "__main__":
    main()
