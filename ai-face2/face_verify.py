"""
웹캠 실시간 얼굴 인증 스크립트
- 's' 키: 현재 프레임을 캡처하여 기준 사진과 얼굴 비교
- 'q' 키: 종료
"""

import cv2
from deepface import DeepFace
import os
import sys

# ─────────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────────
REFERENCE_IMAGE_PATH = "reference.jpg"   # 비교할 기준 사진 경로
MODEL_NAME = "VGG-Face"                  # 모델: VGG-Face, Facenet, ArcFace 등
DETECTOR_BACKEND = "yunet"               # 얼굴 검출기: yunet, opencv, ssd, mtcnn, retinaface
DISTANCE_METRIC = "cosine"               # 거리 측정: cosine, euclidean, euclidean_l2
THRESHOLD = None                         # None이면 모델 기본값 사용
DEBUG_SAVE = True                        # True면 캡처 이미지를 debug_capture.jpg로 저장


def verify_face(frame, reference_path):
    """캡처된 프레임과 기준 사진을 DeepFace로 비교"""
    temp_path = "temp_capture.jpg"
    cv2.imwrite(temp_path, frame)

    if DEBUG_SAVE:
        cv2.imwrite("debug_capture.jpg", frame)
        print(f"  [디버그] 캡처 이미지 저장됨: debug_capture.jpg")

    # 1단계: 캡처 이미지에서 얼굴 감지 시도 (실패해도 계속 진행)
    try:
        faces = DeepFace.extract_faces(
            img_path=temp_path,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
        )
        print(f"  [얼굴 감지] {len(faces)}개 감지됨 (신뢰도: {faces[0]['confidence']:.2f})")
    except Exception as e:
        print(f"  [얼굴 감지 실패] {e}")
        print(f"  → enforce_detection=False 로 비교를 계속 시도합니다.")

    # 2단계: 실제 비교 (enforce_detection=False → 얼굴 못찾아도 이미지 전체로 비교)
    try:
        result = DeepFace.verify(
            img1_path=temp_path,
            img2_path=reference_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            distance_metric=DISTANCE_METRIC,
            threshold=THRESHOLD,
            enforce_detection=False,   # 얼굴 감지 실패해도 비교 강행
        )
        return result
    except Exception as e:
        import traceback
        return {"error": f"{e}\n{traceback.format_exc()}"}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def draw_result_overlay(frame, result):
    """결과를 화면에 오버레이로 표시"""
    h, w = frame.shape[:2]

    if "error" in result:
        color = (0, 165, 255)  # 주황
        lines = [
            "ERROR",
            result["error"][:60],
        ]
    elif result.get("verified"):
        color = (0, 200, 0)    # 초록
        lines = [
            "VERIFIED",
            f"Distance : {result['distance']:.4f}",
            f"Threshold: {result['threshold']:.4f}",
            f"Model    : {result['model']}",
        ]
    else:
        color = (0, 0, 220)    # 빨강
        lines = [
            "NOT VERIFIED",
            f"Distance : {result['distance']:.4f}",
            f"Threshold: {result['threshold']:.4f}",
            f"Model    : {result['model']}",
        ]

    # 반투명 배경 박스
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, h - 130), (400, h - 10), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (20, h - 110 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
        )

    return frame


def main():
    if not os.path.exists(REFERENCE_IMAGE_PATH):
        print(f"[오류] 기준 사진이 없습니다: {REFERENCE_IMAGE_PATH}")
        print("같은 폴더에 'reference.jpg' 파일을 놓고 다시 실행하세요.")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[오류] 웹캠을 열 수 없습니다.")
        sys.exit(1)

    print("=" * 50)
    print("  DeepFace 실시간 얼굴 인증")
    print("  's' → 캡처 후 인증   |   'q' → 종료")
    print("=" * 50)

    last_result = None

    # 창을 미리 생성해야 키 이벤트가 정상 동작함
    cv2.namedWindow("Face Verification", cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[오류] 프레임을 읽을 수 없습니다.")
                break

            # 좌우 반전 (거울 모드)
            frame = cv2.flip(frame, 1)

            # 안내 텍스트
            cv2.putText(frame, "Press 's' to verify | 'q' to quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            # 마지막 결과 오버레이
            if last_result is not None:
                frame = draw_result_overlay(frame, last_result)

            cv2.imshow("Face Verification", frame)

            key = cv2.waitKey(30)
            if key != -1:
                print(f"  [디버그] 키 입력 감지: {key} (& 0xFF = {key & 0xFF})")
            key = key & 0xFF

            # 창 X 버튼으로 닫았을 때 종료
            try:
                if cv2.getWindowProperty("Face Verification", cv2.WND_PROP_VISIBLE) < 1:
                    print("창이 닫혔습니다. 종료합니다.")
                    break
            except Exception:
                break

            # q 또는 ESC: 종료
            if key in (ord('q'), ord('Q'), 27):
                print("종료합니다.")
                break

            # s: 캡처 후 인증
            if key in (ord('s'), ord('S')):
                print("\n[캡처] 얼굴 인증 중...")
                result = verify_face(frame, REFERENCE_IMAGE_PATH)

                if "error" in result:
                    print(f"  [에러] {result['error']}")
                else:
                    status = "✅ 본인 확인됨" if result["verified"] else "❌ 본인 아님"
                    print(f"  결과   : {status}")
                    print(f"  거리   : {result['distance']:.4f}  (임계값: {result['threshold']:.4f})")
                    print(f"  모델   : {result['model']}")

                    # 인증 성공 시 원하는 동작 추가
                    if result["verified"]:
                        on_verified(result)

                last_result = result

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("카메라 및 창 리소스를 해제했습니다.")


def on_verified(result):
    """
    얼굴 인증 성공 시 실행할 동작을 여기에 작성하세요.
    예: API 호출, 파일 저장, UI 전환 등
    """
    print("  → 인증 완료! 이후 작업을 여기에 추가하세요.")


if __name__ == "__main__":
    main()
