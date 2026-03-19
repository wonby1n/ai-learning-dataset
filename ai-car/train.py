"""
YOLO11 차량 흠집 탐지 학습

사용법:
  python train.py                              # 기본
  python train.py --model yolo11m.pt          # 더 큰 모델
  python train.py --epochs 150 --batch 16     # 설정 변경
  python train.py --device 0                  # GPU 지정
"""

import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="dataset/dataset.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="yolo11n / yolo11s / yolo11m / yolo11l / yolo11x")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--name", type=str, default="car_scratch")
    args = parser.parse_args()

    if not Path(args.data).exists():
        print(f"[오류] 데이터셋 없음: {args.data}")
        print("먼저 실행하세요: python convert_coco_to_yolo.py")
        return

    from ultralytics import YOLO

    device = args.device
    if not device:
        device = "0" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"\n모델: {args.model} | 에폭: {args.epochs} | 배치: {args.batch} | 디바이스: {device}\n")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        name=args.name,
        # 소량 데이터 특화 설정
        patience=30,
        save_period=10,
        # 데이터 증강 (조명/반사 대응)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=0.5,       # 소량 데이터에서 mosaic 너무 강하면 오히려 역효과
        mixup=0.0,
        close_mosaic=10,
        plots=True,
        verbose=True,
    )

    best = Path("runs/detect") / args.name / "weights/best.pt"
    print(f"\n학습 완료! 최적 모델: {best}")
    print(f"추론: python predict.py --image 사진.jpg")


if __name__ == "__main__":
    main()
