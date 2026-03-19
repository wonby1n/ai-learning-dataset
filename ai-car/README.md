# 차량 흠집 탐지 AI — YOLO11 기반 Object Detection

YOLO11(Ultralytics)을 활용하여 차량 흠집을 탐지하고 심각도를 분류하는 모델입니다.
학습된 가중치 `best.pt`를 제공하며, 바로 추론에 사용할 수 있습니다.

---

## 모델 정보

| 항목 | 내용 |
|------|------|
| 베이스 모델 | YOLO11n (Nano) |
| 탐지 클래스 | `scratch` (차량 흠집) |
| 입력 이미지 크기 | 640 × 640 |
| 학습 에폭 | 100 |
| 배치 사이즈 | 8 |
| 학습 중단 조건 (patience) | 30 epoch 무개선 시 조기 종료 |
| 가중치 파일 | `model/best.pt` |

---

## 데이터셋

- **출처**: Roboflow — COCO 형식으로 export
- **구성**: 흠집 있는 차량 이미지 + 흠집 없는 네거티브 이미지
- **포맷 변환**: COCO JSON → YOLO txt (`convert_coco_to_yolo.py`)
- **분할**: train / val (자동 분리)

---

## 학습 설정 (Hyperparameters)

```python
model.train(
    data      = "dataset/dataset.yaml",
    epochs    = 100,
    batch     = 8,
    imgsz     = 640,
    patience  = 30,          # 조기 종료
    save_period = 10,        # 10 epoch마다 체크포인트 저장

    # 데이터 증강 (조명 변화 · 반사 대응)
    hsv_h     = 0.015,       # 색조 변화
    hsv_s     = 0.7,         # 채도 변화
    hsv_v     = 0.4,         # 명도 변화
    degrees   = 10.0,        # 회전
    translate = 0.1,         # 이동
    scale     = 0.5,         # 크기
    fliplr    = 0.5,         # 좌우 반전
    mosaic    = 0.5,         # 모자이크 (소량 데이터 조정)
    mixup     = 0.0,         # mixup 미사용
    close_mosaic = 10,       # 마지막 10 epoch는 모자이크 비활성
)
```

---

## 심각도 분류 기준

| 심각도 | 색상 표시 | 바운딩박스 면적 비율 |
|--------|----------|-------------------|
| 경미 | 노랑 | 이미지 면적의 2% 미만 |
| 보통 | 주황 | 2% ~ 8% |
| 심각 | 빨강 | 8% 이상 |

---

## 폴더 구조

```
ai-car/
├── model/
│   └── best.pt                   # 학습된 최적 가중치
├── convert_coco_to_yolo.py       # 1단계: COCO → YOLO 변환
├── train.py                      # 2단계: 학습
├── predict.py                    # 3단계: 추론
├── requirements.txt
├── My First Project.coco/        # Roboflow 원본 데이터
│   └── train/
│       ├── *.jpg
│       └── _annotations.coco.json
├── car/                          # 테스트용 이미지
│   └── 흠집x/                   # 네거티브 샘플
└── dataset/                      # 변환 후 자동 생성
    ├── images/train/
    ├── images/val/
    ├── labels/train/
    ├── labels/val/
    └── dataset.yaml
```

---

## 빠른 시작 (학습 없이 바로 추론)

### 1. 환경 설치

```bash
# PyTorch GPU (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 나머지 패키지
pip install -r requirements.txt
```

### 2. 추론 실행

```bash
# 단일 이미지
python predict.py --image 사진.jpg

# 폴더 전체 일괄 처리
python predict.py --folder car/

# 신뢰도 낮춰서 더 많이 탐지 (기본값 0.25)
python predict.py --image 사진.jpg --conf 0.2

# JSON 결과 저장
python predict.py --folder car/ --save-json
```

결과 이미지는 `results/` 폴더에 저장됩니다.

---

## 처음부터 학습하기

```bash
# 1단계: COCO → YOLO 형식 변환
python convert_coco_to_yolo.py

# 2단계: 학습 (기본 — CPU or GPU 자동 감지)
python train.py

# 더 큰 모델로 학습
python train.py --model yolo11m.pt --epochs 150 --batch 16 --device 0
```

**모델 크기 선택 가이드:**

| 모델 | 정확도 | 속도 | 권장 상황 |
|------|--------|------|----------|
| yolo11n | 낮음 | 빠름 | 테스트 / 엣지 디바이스 |
| yolo11s | 중간 | 빠름 | 기본 사용 |
| yolo11m | 높음 | 보통 | **시연 / 서비스 (권장)** |
| yolo11l/x | 최고 | 느림 | GPU 서버 환경 |

---

## 추론 결과 예시

```
[터미널 출력]
🔴 car_crack_01.jpg : 흠집 2개 탐지 (경미, 보통)
🟢 car_clean_01.jpg : 흠집 없음

[이미지 출력]
  ┌──────────────────────┐
  │  흠집 2개 탐지        │
  │  ┌──────────┐        │
  │  │ scratch  │        │  ← 노랑 (경미, 87%)
  │  └──────────┘        │
  │      ┌────────┐      │
  │      │scratch │      │  ← 주황 (보통, 72%)
  │      └────────┘      │
  └──────────────────────┘
```

---

## 데이터 추가 및 재학습

1. Roboflow 프로젝트에 새 이미지 업로드 후 라벨링
2. Export → COCO 형식 다운로드
3. `My First Project.coco/train/` 에 덮어쓰기
4. 재변환 및 재학습

```bash
python convert_coco_to_yolo.py
python train.py
```

---

## 요구사항

- Python 3.8+
- PyTorch 2.0+
- Ultralytics 8.3+
- CUDA (선택, GPU 학습 시)
