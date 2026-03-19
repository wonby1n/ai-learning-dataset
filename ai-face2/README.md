# DeepFace 얼굴 인증 API

웹캠 테스트용 로컬 스크립트 → FastAPI 서버로 전환하는 가이드

---

## 현재 구조 (로컬 테스트)

```
face_verify.py   ← OpenCV 웹캠으로 직접 캡처 & 비교
reference.jpg    ← 기준 사진
```

## 목표 구조 (프론트 + 백 분리)

```
[프론트엔드]                    [백엔드 FastAPI]
  브라우저 웹캠 (JS)    →  POST /verify   →  DeepFace 비교
  <video> + canvas            ↑                    ↓
  base64 or blob         이미지 수신          결과 JSON 반환
```

프론트가 카메라를 담당하고, 백엔드는 **이미지를 받아서 비교만** 합니다.

---

## FastAPI 서버 만들기

### 1. 패키지 설치

```bash
pip install fastapi uvicorn python-multipart deepface tf-keras
```

### 2. 폴더 구조

```
ai-face2/
├── main.py            ← FastAPI 서버
├── reference/         ← 사용자별 기준 사진 저장 폴더
│   └── user1.jpg
├── temp/              ← 임시 업로드 이미지
└── requirements.txt
```

### 3. main.py

```python
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from deepface import DeepFace
import shutil
import os
import uuid

app = FastAPI()

# 프론트 주소에 맞게 수정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

REFERENCE_DIR = "reference"
TEMP_DIR = "temp"
os.makedirs(REFERENCE_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

MODEL_NAME = "VGG-Face"
DETECTOR_BACKEND = "yunet"
DISTANCE_METRIC = "cosine"


@app.post("/verify")
async def verify_face(
    captured: UploadFile = File(...),   # 프론트에서 찍은 사진
    user_id: str = Form(...),           # 어떤 유저의 기준 사진과 비교할지
):
    reference_path = f"{REFERENCE_DIR}/{user_id}.jpg"
    if not os.path.exists(reference_path):
        raise HTTPException(status_code=404, detail="기준 사진이 없습니다. 먼저 등록하세요.")

    # 임시 파일로 저장
    temp_path = f"{TEMP_DIR}/{uuid.uuid4().hex}.jpg"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(captured.file, f)

    try:
        result = DeepFace.verify(
            img1_path=temp_path,
            img2_path=reference_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            distance_metric=DISTANCE_METRIC,
            enforce_detection=False,
        )
        return {
            "verified": result["verified"],
            "distance": round(result["distance"], 4),
            "threshold": round(result["threshold"], 4),
            "model": result["model"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/register")
async def register_face(
    image: UploadFile = File(...),
    user_id: str = Form(...),
):
    """기준 사진 등록 엔드포인트"""
    save_path = f"{REFERENCE_DIR}/{user_id}.jpg"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(image.file, f)
    return {"message": f"{user_id} 기준 사진 등록 완료"}
```

### 4. 서버 실행

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API 문서 자동 생성: http://localhost:8000/docs

---

## 프론트엔드 연동 방법

### 웹캠 캡처 후 서버로 전송 (JavaScript)

```javascript
// 1. video 태그로 웹캠 스트림
const stream = await navigator.mediaDevices.getUserMedia({ video: true })
videoEl.srcObject = stream

// 2. 's' 키 또는 버튼 클릭 시 캡처
function capture() {
  const canvas = document.createElement('canvas')
  canvas.width = videoEl.videoWidth
  canvas.height = videoEl.videoHeight
  canvas.getContext('2d').drawImage(videoEl, 0, 0)

  canvas.toBlob(async (blob) => {
    const formData = new FormData()
    formData.append('captured', blob, 'capture.jpg')
    formData.append('user_id', 'user1')  // 로그인한 유저 ID

    const res = await fetch('http://localhost:8000/verify', {
      method: 'POST',
      body: formData,
    })
    const result = await res.json()

    if (result.verified) {
      console.log('✅ 본인 확인됨')
      // 인증 성공 후 동작
    } else {
      console.log('❌ 본인 아님', result.distance)
    }
  }, 'image/jpeg')
}
```

---

## API 명세

### POST `/verify` — 얼굴 인증

| 파라미터 | 타입 | 설명 |
|----------|------|------|
| `captured` | File (image) | 웹캠에서 찍은 사진 |
| `user_id` | string (Form) | 비교할 기준 사진의 유저 ID |

**응답 예시**
```json
// 성공 (본인)
{ "verified": true,  "distance": 0.21, "threshold": 0.40, "model": "VGG-Face" }

// 실패 (타인)
{ "verified": false, "distance": 0.61, "threshold": 0.40, "model": "VGG-Face" }
```

### POST `/register` — 기준 사진 등록

| 파라미터 | 타입 | 설명 |
|----------|------|------|
| `image` | File (image) | 등록할 기준 사진 |
| `user_id` | string (Form) | 유저 ID |

---

## 모델 선택 가이드

| 모델 | 속도 | 정확도 | 추천 상황 |
|------|------|--------|-----------|
| `VGG-Face` | 보통 | 보통 | 기본값, 가볍게 테스트 |
| `Facenet` | 빠름 | 높음 | 속도 중요할 때 |
| `ArcFace` | 느림 | 가장 높음 | 정확도 중요할 때 |

## 얼굴 검출기 선택 가이드

| 검출기 | 특징 |
|--------|------|
| `yunet` | 빠르고 웹캠 환경에 강함 (권장) |
| `opencv` | 가장 가볍지만 정확도 낮음 |
| `ssd` | 작은 얼굴도 잘 잡음 |
| `skip` | 검출 없이 이미지 전체 비교 (최후 수단) |
